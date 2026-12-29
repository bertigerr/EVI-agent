"""Dedicated offline workspace tools scoped outside EVI_HOME.

Provides safe bounded directory listing, UTF-8 reading, globbing, text search,
atomic file creation (no silent overwrite), precise conflict-checked editing,
and policy-gated workspace shell execution reusing EVI Core's `run_configured_bash`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evi.daemon import KernelRuntime
from evi.model import ToolSpec
from evi.sandbox import (
    MAX_OUTPUT_CHARS,
    SandboxViolationError,
    ensure_within_directory,
    probe_bwrap_namespaces,
    resolve_workbench_secrets_dir,
    run_configured_bash,
    sensitive_path,
)

from evi_agent.disclosure import DeferredTool

MAX_WORKSPACE_FILE_BYTES = 512 * 1024
MAX_SEARCH_FILE_BYTES = 256 * 1024
MAX_LIST_ENTRIES = 200
MAX_GLOB_RESULTS = 200
MAX_WALK_ENTRIES = 5_000
MAX_SEARCH_FILES = 500
MAX_SEARCH_MATCHES = 100
MAX_READ_LINES = 400
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EXTRA_SENSITIVE_NAMES = frozenset({
    ".evi", ".evi-work", ".codex", ".claude", ".pi", ".gemini",
    ".git-credentials",
    ".pgpass",
    ".htpasswd",
    ".docker",
})


def default_workspace_path() -> Path:
    """Resolve the operator default, independent of the node state directory."""
    return Path(os.environ.get("EVI_WORKSPACE", "").strip() or "~/evi").expanduser()


def resolve_workspace(
    workspace: Path | str | None,
    *,
    evi_home: Path,
    create: bool = False,
) -> Path:
    """Validate and resolve the agent workspace, rejecting symlinks and overlap with EVI_HOME."""
    home_res = Path(evi_home).expanduser().resolve()
    if workspace is None or not str(workspace).strip():
        raw = default_workspace_path()
    else:
        raw_str = str(workspace).strip()
        if "\x00" in raw_str:
            raise SandboxViolationError("Workspace path contains NUL byte")
        raw = Path(raw_str).expanduser()

    if raw.is_symlink():
        raise SandboxViolationError(f"Workspace path must not be a symlink: {raw}")
    if raw.exists() and not raw.is_dir():
        raise ValueError(f"Workspace path exists and is not a directory: {raw}")

    resolved = raw.resolve()
    if _is_sensitive_rel(resolved):
        raise SandboxViolationError("A protected directory cannot be the workspace")
    if resolved == Path("/"):
        raise ValueError("Workspace path cannot be the filesystem root")
    if resolved == home_res or resolved.is_relative_to(home_res) or home_res.is_relative_to(resolved):
        raise ValueError(
            f"Workspace ({resolved}) must not overlap EVI_HOME ({home_res}); choose a separate directory."
        )

    if create:
        if not raw.exists():
            raw.mkdir(parents=True, exist_ok=True, mode=0o700)
        if raw.is_symlink() or not raw.is_dir():
            raise SandboxViolationError("Workspace path became invalid during creation")
        resolved = raw.resolve()
        if resolved == home_res or resolved.is_relative_to(home_res) or home_res.is_relative_to(resolved):
            raise ValueError("Workspace must not overlap EVI_HOME")
    return resolved


def _is_sensitive_rel(rel: Path) -> bool:
    if sensitive_path(rel):
        return True
    return any(part in _EXTRA_SENSITIVE_NAMES for part in rel.parts)


def _validate_rel_parts(rel_path: str, *, allow_empty: bool) -> list[str]:
    if not isinstance(rel_path, str):
        raise TypeError("Path must be a string")
    if "\x00" in rel_path or "\\" in rel_path:
        raise SandboxViolationError("Invalid characters in workspace path")
    if rel_path in {"", "."}:
        if allow_empty:
            return []
        raise ValueError("A non-empty relative path is required")
    if rel_path.startswith("/"):
        raise SandboxViolationError("Absolute paths are forbidden in workspace tools")
    if not allow_empty and (not rel_path.strip() or rel_path.endswith("/")):
        raise ValueError("A relative file path is required")
    parts = [p for p in rel_path.split("/") if p]
    for part in parts:
        if part in {".", ".."} or "\x00" in part:
            raise SandboxViolationError("Path traversal is forbidden in workspace tools")
        if _is_sensitive_rel(Path(part)):
            raise SandboxViolationError(f"Access to protected path component {part!r} is forbidden")
    return parts


def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX-style glob pattern supporting `*`, `?`, `[...]`, and `**`."""
    pat = pattern.strip().removeprefix("./")
    if len(pat) > 256:
        raise ValueError("Glob pattern exceeds 256 characters")
    if not pat or "\x00" in pat or "\\" in pat or pat.startswith("/"):
        raise ValueError(f"Invalid glob pattern: {pattern!r}")
    if ".." in Path(pat).parts:
        raise SandboxViolationError("Glob pattern must not contain '..'")
    out: list[str] = ["^"]
    i, n = 0, len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in {"!", "^"}:
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(r"\[")
                i += 1
            else:
                body = pat[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body + "]")
                i = j + 1
        else:
            out.append(re.escape(ch))
            i += 1
    out.append("$")
    try:
        return re.compile("".join(out))
    except re.error as exc:
        raise ValueError(f"Invalid glob pattern: {exc}") from exc


@contextmanager
def _staged_file(parent_fd: int, raw: bytes, mode: int) -> Iterator[str]:
    """Publish only complete files, and never clean up the destination on failure."""
    name = f".evi-ws-{secrets.token_hex(16)}"
    fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=parent_fd)
    try:
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(raw)
            fh.flush()
            os.fchmod(fh.fileno(), mode)
            os.fsync(fh.fileno())
        yield name
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass  # The edit consumed the staged file via rename.


@dataclass(frozen=True, slots=True)
class WorkspaceScope:
    """Validated root directory for standalone offline agent workspace operations."""

    root: Path

    def _excluded_dirs(self, rt: KernelRuntime) -> tuple[Path, ...]:
        dirs: list[Path] = [rt.config.home.resolve()]
        for wb_path in rt.config.mounts.values():
            dirs.append(resolve_workbench_secrets_dir(wb_path))
        return tuple(dirs)

    def _ensure_root_ok(self, rt: KernelRuntime) -> Path:
        if self.root.is_symlink() or not self.root.is_dir():
            raise SandboxViolationError("Workspace root is missing or is a symlink")
        resolved = self.root.resolve()
        home_res = rt.config.home.resolve()
        if resolved != self.root:
            raise SandboxViolationError("Workspace parent changed to a symlink")
        if resolved == home_res or resolved.is_relative_to(home_res) or home_res.is_relative_to(resolved):
            raise SandboxViolationError("Workspace overlaps EVI_HOME")
        return resolved

    def _walk_target(
        self,
        rt: KernelRuntime,
        parts: Sequence[str],
        *,
        create_parents: bool = False,
    ) -> Path:
        root = self._ensure_root_ok(rt)
        excluded = self._excluded_dirs(rt)
        cur = root
        for idx, seg in enumerate(parts):
            if _is_sensitive_rel(Path(seg)):
                raise SandboxViolationError(f"Access to protected path {seg!r} is forbidden")
            nxt = cur / seg
            is_last = idx == len(parts) - 1
            if nxt.is_symlink():
                raise SandboxViolationError("Symlinks are forbidden in workspace access")
            if any(nxt == ex or nxt.is_relative_to(ex) for ex in excluded):
                raise SandboxViolationError("Access to protected directory is forbidden")
            if not is_last:
                if not nxt.exists():
                    if not create_parents:
                        raise FileNotFoundError(f"Directory not found: {'/'.join(parts[: idx + 1])}")
                    # Create missing directories only through pinned descriptors below.
                elif not nxt.is_dir():
                    raise ValueError(f"Path component is not a directory: {seg!r}")
            cur = nxt
        parent_res = cur.parent.resolve() if parts else root
        ensure_within_directory(parent_res, root)
        if parts and parent_res != cur.parent:
            raise SandboxViolationError("Workspace parent changed to a symlink")
        candidate = parent_res / cur.name if parts else root
        if candidate.is_symlink():
            raise SandboxViolationError("Symlinks are forbidden in workspace access")
        if parts:
            rel = candidate.relative_to(root)
            if _is_sensitive_rel(rel):
                raise SandboxViolationError("Access to protected path is forbidden")
        for ex in excluded:
            if candidate == ex or candidate.is_relative_to(ex):
                raise SandboxViolationError("Access to protected directory is forbidden")
        return candidate

    @contextmanager
    def _open_parent(self, target: Path, *, create_parents: bool = False) -> Iterator[int]:
        """Do not follow a parent swapped for a symlink after path validation."""
        flags = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self.root.anchor, flags)
        try:
            for index, name in enumerate(target.parent.parts[1:], start=1):
                try:
                    child = os.open(name, flags, dir_fd=fd)
                except FileNotFoundError:
                    if not create_parents or index < len(self.root.parts):
                        raise
                    os.mkdir(name, 0o700, dir_fd=fd)
                    child = os.open(name, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    def _check_parent(self, target: Path, parent_fd: int) -> None:
        try:
            with self._open_parent(target) as current_fd:
                if os.path.samestat(os.fstat(parent_fd), os.fstat(current_fd)):
                    return
        except (FileNotFoundError, NotADirectoryError):
            pass
        raise ValueError("Conflict: workspace directory changed before write")

    def _read_regular_utf8(self, parent_fd: int, name: str, *, max_bytes: int) -> tuple[bytes, str, int]:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(name, flags, dir_fd=parent_fd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise SandboxViolationError(f"Target is not a regular file: {name!r}")
            if st.st_nlink != 1:
                raise SandboxViolationError("Hard-linked files are forbidden in workspace access")
            if st.st_size > max_bytes:
                raise ValueError(f"File exceeds size limit ({max_bytes} bytes)")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, 65_536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"File exceeded size limit ({max_bytes} bytes) during read")
                chunks.append(chunk)
            raw = b"".join(chunks)
            current = os.fstat(fd)
            if not os.path.samestat(st, current) or current.st_ctime_ns != st.st_ctime_ns:
                raise ValueError("File changed during read")
            mode = stat.S_IMODE(st.st_mode) & 0o777
        finally:
            os.close(fd)
        if b"\x00" in raw:
            raise ValueError("Binary file cannot be read or edited as UTF-8 text")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("File is not valid UTF-8 text") from exc
        return raw, text, mode

    def list_dir(self, rt: KernelRuntime, rel_path: str = ".", *, max_entries: int = 100) -> dict[str, Any]:
        parts = _validate_rel_parts(rel_path, allow_empty=True)
        target = self._walk_target(rt, parts)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {rel_path!r}")
        if not target.is_dir():
            raise ValueError(f"Not a directory: {rel_path!r}")
        root = self._ensure_root_ok(rt)
        excluded = self._excluded_dirs(rt)
        limit = max(1, min(int(max_entries), MAX_LIST_ENTRIES))
        prefix = "/".join(parts)
        entries: list[dict[str, Any]] = []
        truncated = False
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.is_symlink() or _is_sensitive_rel(Path(item.name)):
                continue
            try:
                st = item.lstat()
                resolved = item.resolve()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not resolved.is_relative_to(root):
                continue
            if _is_sensitive_rel(resolved.relative_to(root)):
                continue
            if any(resolved == ex or resolved.is_relative_to(ex) for ex in excluded):
                continue
            item_rel = f"{prefix}/{item.name}" if prefix else item.name
            if stat.S_ISDIR(st.st_mode):
                entries.append({"name": item.name, "path": item_rel, "kind": "dir"})
            elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                entries.append({"name": item.name, "path": item_rel, "kind": "file", "size": int(st.st_size)})
            if len(entries) > limit:
                entries.pop()
                truncated = True
                break
        return {
            "path": prefix or ".",
            "entries": entries,
            "truncated": truncated,
        }

    def read_file(
        self,
        rt: KernelRuntime,
        rel_path: str,
        *,
        start_line: int = 1,
        max_lines: int = 200,
    ) -> dict[str, Any]:
        parts = _validate_rel_parts(rel_path, allow_empty=False)
        target = self._walk_target(rt, parts)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {rel_path!r}")
        with self._open_parent(target) as parent_fd:
            raw, text, _mode = self._read_regular_utf8(parent_fd, target.name, max_bytes=MAX_WORKSPACE_FILE_BYTES)
        sha256 = hashlib.sha256(raw).hexdigest()
        all_lines = text.splitlines()
        total_lines = len(all_lines)
        first = max(1, int(start_line))
        limit = max(1, min(int(max_lines), MAX_READ_LINES))
        selected = all_lines[first - 1 : first - 1 + limit]
        numbered: list[str] = []
        budget = MAX_OUTPUT_CHARS - 512
        truncated_chars = False
        for offset, line_text in enumerate(selected):
            row = f"{first + offset}: {rt.scrubber.scrub(line_text)}"
            if len(row) + 1 > budget:
                truncated_chars = True
                break
            numbered.append(row)
            budget -= len(row) + 1
        end_line = first + len(numbered) - 1 if numbered else first - 1
        eof = (not truncated_chars) and (end_line >= total_lines)
        return {
            "path": "/".join(parts),
            "size": len(raw),
            "sha256": sha256,
            "total_lines": total_lines,
            "start_line": first,
            "end_line": max(0, end_line),
            "eof": eof,
            "content": "\n".join(numbered),
        }

    def _iter_safe_files(
        self,
        rt: KernelRuntime,
        base_parts: Sequence[str],
    ) -> Iterable[tuple[Path, str] | None]:
        """Yield safe files, then a sentinel only if the traversal budget ran out."""
        root = self._ensure_root_ok(rt)
        excluded = self._excluded_dirs(rt)
        start_dir = self._walk_target(rt, base_parts)
        if not start_dir.exists():
            raise FileNotFoundError(f"Directory not found: {'/'.join(base_parts) or '.'}")
        if not start_dir.is_dir():
            raise ValueError(f"Not a directory: {'/'.join(base_parts) or '.'}")

        stack: list[Path] = [start_dir]
        visited = 0
        while stack:
            current = stack.pop()
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            dirs_to_push: list[Path] = []
            for item in children:
                visited += 1
                if visited > MAX_WALK_ENTRIES:
                    yield None
                    return
                if item.is_symlink() or _is_sensitive_rel(Path(item.name)):
                    continue
                try:
                    st = item.lstat()
                    resolved = item.resolve()
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode) or not resolved.is_relative_to(root):
                    continue
                rel = resolved.relative_to(root)
                if _is_sensitive_rel(rel):
                    continue
                if any(resolved == ex or resolved.is_relative_to(ex) for ex in excluded):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    dirs_to_push.append(item)
                elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                    yield item, rel.as_posix()
            stack.extend(reversed(dirs_to_push))

    def glob_files(
        self,
        rt: KernelRuntime,
        pattern: str = "**/*",
        *,
        rel_path: str = ".",
        max_results: int = 100,
    ) -> dict[str, Any]:
        parts = _validate_rel_parts(rel_path, allow_empty=True)
        matcher = _compile_glob(pattern)
        limit = max(1, min(int(max_results), MAX_GLOB_RESULTS))
        prefix = "/".join(parts)
        matches: list[str] = []
        truncated = False
        for item in self._iter_safe_files(rt, parts):
            if item is None:
                truncated = True
                break
            _, full_rel = item
            rel_from_base = full_rel[len(prefix) + 1 :] if prefix and full_rel.startswith(prefix + "/") else full_rel
            if matcher.match(rel_from_base) or matcher.match(full_rel):
                if len(matches) >= limit:
                    truncated = True
                    break
                matches.append(full_rel)
        return {
            "path": prefix or ".",
            "pattern": pattern,
            "matches": matches,
            "truncated": truncated,
        }

    def search_text(
        self,
        rt: KernelRuntime,
        query: str,
        *,
        rel_path: str = ".",
        file_glob: str = "**/*",
        use_regex: bool = False,
        case_sensitive: bool = False,
        max_matches: int = 50,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query:
            raise ValueError("workspace_search requires a non-empty 'query'")
        if len(query) > 256:
            raise ValueError("Search query exceeds 256 characters")
        parts = _validate_rel_parts(rel_path, allow_empty=True)
        glob_re = _compile_glob(file_glob or "**/*")
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(query if use_regex else re.escape(query), flags)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression: {exc}") from exc

        limit = max(1, min(int(max_matches), MAX_SEARCH_MATCHES))
        prefix = "/".join(parts)
        hits: list[dict[str, Any]] = []
        files_scanned = 0
        truncated = False
        for item in self._iter_safe_files(rt, parts):
            if item is None:
                truncated = True
                break
            file_path, full_rel = item
            rel_from_base = full_rel[len(prefix) + 1 :] if prefix and full_rel.startswith(prefix + "/") else full_rel
            if not (glob_re.match(rel_from_base) or glob_re.match(full_rel)):
                continue
            if files_scanned >= MAX_SEARCH_FILES:
                truncated = True
                break
            files_scanned += 1
            try:
                with self._open_parent(file_path) as parent_fd:
                    _raw, text, _mode = self._read_regular_utf8(parent_fd, file_path.name, max_bytes=MAX_SEARCH_FILE_BYTES)
            except (OSError, ValueError, SandboxViolationError):
                continue
            for line_no, line_text in enumerate(text.splitlines(), start=1):
                if pattern.search(line_text):
                    if len(hits) >= limit:
                        truncated = True
                        break
                    hits.append({
                        "path": full_rel,
                        "line": line_no,
                        "text": rt.scrubber.scrub(line_text)[:240],
                    })
            if truncated:
                break
        return {
            "path": prefix or ".",
            "query": rt.scrubber.scrub(query),
            "files_scanned": files_scanned,
            "matches": hits,
            "truncated": truncated,
        }

    def create_file(
        self,
        rt: KernelRuntime,
        rel_path: str,
        content: str,
        *,
        create_parents: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        raw = content.encode("utf-8")
        if b"\x00" in raw:
            raise ValueError("NUL bytes are not allowed in UTF-8 text files")
        if len(raw) > MAX_WORKSPACE_FILE_BYTES:
            raise ValueError(f"Content exceeds {MAX_WORKSPACE_FILE_BYTES} byte limit")

        parts = _validate_rel_parts(rel_path, allow_empty=False)
        target = self._walk_target(rt, parts, create_parents=create_parents)
        if target.exists():
            raise ValueError(f"File already exists: {'/'.join(parts)!r}; refusing silent overwrite (use workspace_edit).")
        with self._open_parent(target, create_parents=create_parents) as parent_fd:
            with _staged_file(parent_fd, raw, 0o600) as staged:
                self._check_parent(target, parent_fd)
                try:
                    os.link(staged, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
                except FileExistsError as exc:
                    raise ValueError(
                        f"File already exists: {'/'.join(parts)!r}; refusing silent overwrite (use workspace_edit)."
                    ) from exc
        return {
            "path": "/".join(parts),
            "created": True,
            "size": len(raw),
            "lines": len(content.splitlines()),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    def edit_file(
        self,
        rt: KernelRuntime,
        rel_path: str,
        *,
        old_text: str,
        new_text: str,
        expected_sha256: str = "",
        replace_all: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(old_text, str) or not old_text:
            raise ValueError("workspace_edit requires non-empty 'old_text'")
        if not isinstance(new_text, str):
            raise TypeError("workspace_edit requires string 'new_text'")
        if "\x00" in new_text:
            raise ValueError("NUL bytes are not allowed in UTF-8 text files")

        parts = _validate_rel_parts(rel_path, allow_empty=False)
        target = self._walk_target(rt, parts, create_parents=False)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {'/'.join(parts)!r}")

        if not isinstance(expected_sha256, str):
            raise TypeError("expected_sha256 must be a string")
        with self._open_parent(target) as parent_fd:
            raw_before, text_before, mode = self._read_regular_utf8(
                parent_fd, target.name, max_bytes=MAX_WORKSPACE_FILE_BYTES
            )
            parent_stat = os.fstat(parent_fd)
        sha_before = hashlib.sha256(raw_before).hexdigest()
        clean_expected = expected_sha256.strip().lower()
        if expected_sha256:
            if not _SHA256_RE.fullmatch(clean_expected):
                raise ValueError("expected_sha256 must be a 64-character hex SHA-256 digest")
            if clean_expected != sha_before:
                raise ValueError(
                    f"Conflict: file changed on disk (expected_sha256={clean_expected}, current_sha256={sha_before})"
                )

        first = text_before.find(old_text)
        if first < 0:
            raise ValueError("Match not found: 'old_text' does not appear in the target file")
        if not replace_all and text_before.find(old_text, first + 1) >= 0:
            raise ValueError(
                "Ambiguous match: 'old_text' appeared multiple times; "
                "provide more surrounding context or set replace_all=true"
            )

        count = text_before.count(old_text) if replace_all else 1
        growth = len(new_text.encode("utf-8")) - len(old_text.encode("utf-8"))
        if len(raw_before) + count * growth > MAX_WORKSPACE_FILE_BYTES:
            raise ValueError(f"Edited file exceeds {MAX_WORKSPACE_FILE_BYTES} byte limit")
        updated_text = text_before.replace(old_text, new_text, count)
        raw_after = updated_text.encode("utf-8")

        with self._open_parent(target) as parent_fd:
            if not os.path.samestat(parent_stat, os.fstat(parent_fd)):
                raise ValueError("Conflict: workspace directory changed before write")
            with _staged_file(parent_fd, raw_after, mode) as staged:
                recheck_raw, _, recheck_mode = self._read_regular_utf8(
                    parent_fd, target.name, max_bytes=MAX_WORKSPACE_FILE_BYTES
                )
                if recheck_raw != raw_before or recheck_mode != mode:
                    raise ValueError("Conflict: file changed concurrently before write")
                self._check_parent(target, parent_fd)
                os.replace(staged, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)

        return {
            "path": "/".join(parts),
            "edited": True,
            "replacements": count,
            "previous_sha256": sha_before,
            "sha256": hashlib.sha256(raw_after).hexdigest(),
            "size": len(raw_after),
            "lines": len(updated_text.splitlines()),
        }

    def run_shell(self, rt: KernelRuntime, cmd: str, *, timeout: int = 30) -> dict[str, Any]:
        mode = rt.config.security.bash_mode
        if mode != "bwrap":
            raise SandboxViolationError("Workspace shell requires Core bash_mode='bwrap'")
        root = self._ensure_root_ok(rt)
        scratch = rt.config.home / "runtime" / "scratch"
        hidden_secrets = [resolve_workbench_secrets_dir(p) for p in rt.config.mounts.values()]
        res = run_configured_bash(
            cmd,
            mode=mode,
            cwd=root,
            scratch_home=scratch,
            evi_home=rt.config.home,
            scrubber=rt.scrubber,
            hidden_secret_dirs=hidden_secrets,
            extra_forbidden_dirs={p.name for p in hidden_secrets},
            timeout_sec=int(timeout or 30),
        )
        return {
            "mode": mode,
            "exit_code": res.exit_code,
            "output": res.output,
        }


def build_workspace_tools(scope: WorkspaceScope) -> tuple[DeferredTool, ...]:
    """Create deferred Tool definitions bound to a single validated WorkspaceScope."""

    list_spec = ToolSpec(
        name="workspace_list",
        description=(
            "List one directory level inside the standalone agent workspace "
            "(hides symlinks, .git, .creds, and credential files)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative directory path inside workspace (default '.')."},
                "max_entries": {"type": "integer", "description": "Max entries to return (1..200, default 100)."},
            },
        },
    )

    read_spec = ToolSpec(
        name="workspace_read",
        description=(
            "Read a bounded UTF-8 text file inside the standalone agent workspace with line numbers "
            "and sha256 digest (for conflict-safe workspace_edit)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace."},
                "start_line": {"type": "integer", "description": "1-based first line to return (default 1)."},
                "max_lines": {"type": "integer", "description": "Maximum lines to return (1..400, default 200)."},
            },
            "required": ["path"],
        },
    )

    glob_spec = ToolSpec(
        name="workspace_glob",
        description="Find files by glob pattern inside the standalone agent workspace (skips symlinks, .git, secrets).",
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern such as '**/*.md' or '*.py' (default '**/*')."},
                "path": {"type": "string", "description": "Relative base directory inside workspace (default '.')."},
                "max_results": {"type": "integer", "description": "Maximum paths to return (1..200, default 100)."},
            },
        },
    )

    search_spec = ToolSpec(
        name="workspace_search",
        description="Search UTF-8 text files inside the standalone agent workspace (literal or regex, bounded).",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Literal text or regex pattern to search for."},
                "path": {"type": "string", "description": "Relative base directory inside workspace (default '.')."},
                "glob": {"type": "string", "description": "Optional filename/path glob filter (default '**/*')."},
                "regex": {"type": "boolean", "description": "Interpret query as a regular expression (default false)."},
                "case_sensitive": {"type": "boolean", "description": "Case-sensitive search (default false)."},
                "max_matches": {"type": "integer", "description": "Maximum matching lines (1..100, default 50)."},
            },
            "required": ["query"],
        },
    )

    create_spec = ToolSpec(
        name="workspace_create",
        description=(
            "Create a new UTF-8 text file inside the standalone agent workspace. "
            "Fails if the file already exists (no silent overwrite)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path for the new file inside workspace."},
                "content": {"type": "string", "description": "UTF-8 text content to write."},
                "create_parents": {"type": "boolean", "description": "Create missing parent directories (default true)."},
            },
            "required": ["path", "content"],
        },
    )

    edit_spec = ToolSpec(
        name="workspace_edit",
        description=(
            "Precisely edit an existing UTF-8 text file in the standalone agent workspace. "
            "Checks exact match uniqueness and optional expected_sha256 to prevent blind overwrites."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path to the existing file inside workspace."},
                "old_text": {"type": "string", "description": "Exact literal text to replace."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "expected_sha256": {
                    "type": "string",
                    "description": "Optional 64-char SHA-256 digest from workspace_read to guard against conflicts.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace all occurrences instead of requiring a unique match (default false).",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    )

    def _shell_permitted(rt: KernelRuntime) -> tuple[bool, str]:
        # Only Core's stock bash tool accounts for trusted host commands in its budget.
        if rt.config.security.bash_mode != "bwrap":
            return False, "Workspace commands require security.bash_mode='bwrap'; host commands use Core bash."
        ok, detail = probe_bwrap_namespaces()
        return ok, "" if ok else f"bwrap namespaces unavailable ({detail})"

    def _shell_spec(rt: KernelRuntime) -> ToolSpec:
        desc = "Run a command against a read-only filtered copy of the workspace inside offline Linux bwrap."
        return ToolSpec(
            name="workspace_shell",
            description=desc,
            input_schema={
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Shell or python3 command to execute."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (1..120, default 30)."},
                },
                "required": ["cmd"],
            },
        )

    def _str_arg(args: dict[str, Any], key: str, default: str = "") -> str:
        raw = args.get(key, default)
        if not isinstance(raw, str):
            raise TypeError(f"{key!r} must be a string")
        return raw

    def _int_arg(args: dict[str, Any], key: str, default: int) -> int:
        raw = args.get(key, default)
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"{key!r} must be an integer")
        return raw

    def _bool_arg(args: dict[str, Any], key: str, default: bool) -> bool:
        raw = args.get(key, default)
        if not isinstance(raw, bool):
            raise TypeError(f"{key!r} must be a boolean")
        return raw

    return (
        DeferredTool(
            name="workspace_list",
            category="workspace",
            summary="List directory entries inside the standalone workspace (bounded, hides secrets/.git).",
            keywords=("workspace", "list", "ls", "dir", "directory", "folder", "files", "tree"),
            spec_fn=lambda _rt: list_spec,
            handler=lambda rt, a: json.dumps(
                scope.list_dir(rt, _str_arg(a, "path", "."), max_entries=_int_arg(a, "max_entries", 100)),
                ensure_ascii=False,
            ),
        ),
        DeferredTool(
            name="workspace_read",
            category="workspace",
            summary="Read a UTF-8 text file in the standalone workspace with line numbers and sha256.",
            keywords=("workspace", "read", "file", "open", "view", "cat", "text", "utf8", "lines"),
            spec_fn=lambda _rt: read_spec,
            handler=lambda rt, a: json.dumps(
                scope.read_file(
                    rt,
                    _str_arg(a, "path"),
                    start_line=_int_arg(a, "start_line", 1),
                    max_lines=_int_arg(a, "max_lines", 200),
                ),
                ensure_ascii=False,
            ),
        ),
        DeferredTool(
            name="workspace_glob",
            category="workspace",
            summary="Find files in the standalone workspace matching a glob pattern.",
            keywords=("workspace", "glob", "find", "match", "files", "paths", "pattern"),
            spec_fn=lambda _rt: glob_spec,
            handler=lambda rt, a: json.dumps(
                scope.glob_files(
                    rt,
                    _str_arg(a, "pattern", "**/*"),
                    rel_path=_str_arg(a, "path", "."),
                    max_results=_int_arg(a, "max_results", 100),
                ),
                ensure_ascii=False,
            ),
        ),
        DeferredTool(
            name="workspace_search",
            category="workspace",
            summary="Search text or regex inside UTF-8 files in the standalone workspace.",
            keywords=("workspace", "search", "grep", "rg", "find", "text", "regex", "content"),
            spec_fn=lambda _rt: search_spec,
            handler=lambda rt, a: json.dumps(
                scope.search_text(
                    rt,
                    _str_arg(a, "query"),
                    rel_path=_str_arg(a, "path", "."),
                    file_glob=_str_arg(a, "glob", "**/*"),
                    use_regex=_bool_arg(a, "regex", False),
                    case_sensitive=_bool_arg(a, "case_sensitive", False),
                    max_matches=_int_arg(a, "max_matches", 50),
                ),
                ensure_ascii=False,
            ),
        ),
        DeferredTool(
            name="workspace_create",
            category="workspace",
            summary="Create a new UTF-8 text file in the standalone workspace without overwriting existing files.",
            keywords=("workspace", "create", "write", "new", "file", "save", "draft"),
            spec_fn=lambda _rt: create_spec,
            handler=lambda rt, a: json.dumps(
                scope.create_file(
                    rt,
                    _str_arg(a, "path"),
                    a["content"],
                    create_parents=_bool_arg(a, "create_parents", True),
                ),
                ensure_ascii=False,
            ),
        ),
        DeferredTool(
            name="workspace_edit",
            category="workspace",
            summary="Edit an existing UTF-8 file in the standalone workspace with match and sha256 conflict checks.",
            keywords=("workspace", "edit", "modify", "update", "patch", "replace", "file"),
            spec_fn=lambda _rt: edit_spec,
            handler=lambda rt, a: json.dumps(
                scope.edit_file(
                    rt,
                    _str_arg(a, "path"),
                    old_text=a["old_text"],
                    new_text=a["new_text"],
                    expected_sha256=_str_arg(a, "expected_sha256"),
                    replace_all=_bool_arg(a, "replace_all", False),
                ),
                ensure_ascii=False,
            ),
        ),
        DeferredTool(
            name="workspace_shell",
            category="workspace",
            summary="Run a command in the workspace using Core's security.bash_mode policy (disabled by default).",
            keywords=("workspace", "shell", "bash", "python", "command", "exec", "run"),
            spec_fn=_shell_spec,
            permitted_fn=_shell_permitted,
            handler=lambda rt, a: json.dumps(
                scope.run_shell(rt, _str_arg(a, "cmd"), timeout=_int_arg(a, "timeout", 30)),
                ensure_ascii=False,
            ),
        ),
    )
