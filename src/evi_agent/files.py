"""Offline attachment inspection and text artifact creation over EVI Core's `evi.skill_io`."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from evi import skill_io
from evi.daemon import KernelRuntime
from evi.model import ToolSpec
from evi.sandbox import MAX_OUTPUT_CHARS, SandboxViolationError

from evi_agent.disclosure import DeferredTool

MAX_INLINE_TEXT_ATTACHMENT_BYTES = 256 * 1024
MAX_TEXT_ARTIFACT_BYTES = 512 * 1024
MAX_READ_LINES = 400
_EXTRA_TEXT_EXTENSIONS = frozenset({
    ".py", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".log", ".sql", ".sh",
})


def _is_plain_text_record(rec: skill_io.SkillFileRecord) -> bool:
    ext = Path(rec.name).suffix.lower()
    if ext in skill_io.TEXT_CHECK_EXTENSIONS or ext in _EXTRA_TEXT_EXTENSIONS:
        return True
    mime = rec.mime.lower()
    return mime.startswith("text/") or mime in {"application/json", "application/xml"}


def _read_verified_text_file(path: Path, expected_size: int, expected_sha256: str) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SandboxViolationError("Stored file is not a regular file")
        if st.st_size > MAX_INLINE_TEXT_ATTACHMENT_BYTES:
            raise ValueError(
                f"Stored file exceeds inline plain-text limit ({MAX_INLINE_TEXT_ATTACHMENT_BYTES} bytes)"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_INLINE_TEXT_ATTACHMENT_BYTES:
                raise ValueError("Stored file exceeded inline plain-text size limit during read")
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)

    if len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise SandboxViolationError("Stored file integrity check failed")
    if b"\x00" in raw:
        raise ValueError("File contains NUL bytes and cannot be read as plain UTF-8 text")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("File is not valid UTF-8 plain text") from exc


def _list_files_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
    kind = str(args.get("kind") or "all").strip().lower()
    if kind not in {"all", "attachment", "artifact"}:
        raise ValueError("kind must be 'all', 'attachment', or 'artifact'")
    raw_limit = args.get("limit", 20)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
        raise TypeError("limit must be an integer")
    limit = max(1, min(raw_limit, 100))

    kinds = ("attachment", "artifact") if kind == "all" else (kind,)
    items: list[dict[str, Any]] = []
    for k in kinds:
        for rec in skill_io.list_files(rt.db, kind=k, limit=limit):
            items.append(rec.to_dict())
    items.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return json.dumps({"kind": kind, "files": items[:limit]}, ensure_ascii=False)


def _read_attachment_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
    file_id = str(args.get("file_id") or "").strip()
    if not file_id:
        raise ValueError("attachment_read requires a non-empty 'file_id' (att_... or art_...)")
    raw_start = args.get("start_line", 1)
    raw_max = args.get("max_lines", 200)
    if isinstance(raw_start, bool) or not isinstance(raw_start, int):
        raise TypeError("start_line must be an integer")
    if isinstance(raw_max, bool) or not isinstance(raw_max, int):
        raise TypeError("max_lines must be an integer")

    rec, path = skill_io.get_file(rt.config.home, rt.db, file_id)
    if not _is_plain_text_record(rec):
        raise ValueError(
            f"File {rec.id} ({rec.name}, mime={rec.mime}) is not a plain-text attachment; "
            "process binary attachments through an approved skill via skill_run."
        )
    text = _read_verified_text_file(path, rec.size, rec.sha256)
    lines = text.splitlines()
    first = max(1, raw_start)
    limit = max(1, min(raw_max, MAX_READ_LINES))
    selected = lines[first - 1 : first - 1 + limit]
    numbered: list[str] = []
    budget = MAX_OUTPUT_CHARS - 512
    truncated_chars = False
    for offset, line in enumerate(selected):
        row = f"{first + offset}: {rt.scrubber.scrub(line)}"
        if len(row) + 1 > budget:
            truncated_chars = True
            break
        numbered.append(row)
        budget -= len(row) + 1
    end_line = first + len(numbered) - 1 if numbered else first - 1
    return json.dumps(
        {
            "id": rec.id,
            "kind": rec.kind,
            "name": rec.name,
            "mime": rec.mime,
            "size": rec.size,
            "sha256": rec.sha256,
            "total_lines": len(lines),
            "start_line": first,
            "end_line": max(0, end_line),
            "eof": (not truncated_chars) and (end_line >= len(lines)),
            "content": "\n".join(numbered),
        },
        ensure_ascii=False,
    )


def _create_artifact_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
    raw_name = args.get("filename")
    content = args.get("content")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("artifact_create requires a non-empty 'filename'")
    if not isinstance(content, str) or not content:
        raise ValueError("artifact_create requires non-empty UTF-8 'content'")
    safe_name = skill_io.sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in skill_io.TEXT_CHECK_EXTENSIONS:
        allowed = ", ".join(sorted(skill_io.TEXT_CHECK_EXTENSIONS))
        raise ValueError(f"artifact_create only accepts text extensions ({allowed}); got {ext or '(none)'!r}")
    raw = content.encode("utf-8")
    if b"\x00" in raw:
        raise ValueError("Text artifact cannot contain NUL bytes")
    if len(raw) > MAX_TEXT_ARTIFACT_BYTES:
        raise ValueError(f"Text artifact exceeds {MAX_TEXT_ARTIFACT_BYTES} byte limit")

    runtime_dir = rt.config.home / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="evi-agent-art-", dir=runtime_dir) as tmp_dir:
        outbox = Path(tmp_dir) / "outbox"
        outbox.mkdir(mode=0o700)
        staged = outbox / safe_name
        fd = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            with os.fdopen(fd, "wb", closefd=True) as fh:
                fd = -1
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if fd >= 0:
                os.close(fd)
        saved = skill_io.collect_outbox(
            rt.config.home,
            rt.db,
            outbox,
            source="agent:artifact_create",
            scrubber=rt.scrubber,
            max_files=1,
        )
    if not saved:
        raise RuntimeError("Artifact was not persisted")
    return json.dumps({"created": True, "artifact": saved[0].to_dict()}, ensure_ascii=False)


def build_file_tools() -> tuple[DeferredTool, ...]:
    """Build deferred tools for stored attachments and validated text artifacts."""
    list_spec = ToolSpec(
        name="attachment_list",
        description="List stored user attachments (att_...) and generated artifacts (art_...) metadata for this node.",
        input_schema={
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "description": "Filter by 'all' (default), 'attachment', or 'artifact'.",
                },
                "limit": {"type": "integer", "description": "Maximum entries to list (1..100, default 20)."},
            },
        },
    )
    read_spec = ToolSpec(
        name="attachment_read",
        description=(
            "Read a bounded plain UTF-8 text attachment (att_...) or text artifact (art_...) by ID, "
            "verifying SHA-256 integrity and scrubbing known secrets."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Stored file ID (att_... or art_...)."},
                "start_line": {"type": "integer", "description": "1-based first line to return (default 1)."},
                "max_lines": {"type": "integer", "description": "Maximum lines to return (1..400, default 200)."},
            },
            "required": ["file_id"],
        },
    )
    create_spec = ToolSpec(
        name="artifact_create",
        description=(
            "Create a validated, secret-scanned plain UTF-8 text artifact (art_...) stored through "
            "Core's outbox pipeline (.md, .txt, .csv, .tsv, .json, .jsonl, .xml, .html, .svg)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Single-segment filename with text extension (e.g. report.md)."},
                "content": {"type": "string", "description": "UTF-8 text content without secrets."},
            },
            "required": ["filename", "content"],
        },
    )
    return (
        DeferredTool(
            name="attachment_list",
            category="files",
            summary="List stored attachments (att_...) and artifacts (art_...) metadata.",
            keywords=("attachment", "attachments", "artifact", "artifacts", "inbox", "files", "list", "id"),
            spec_fn=lambda _rt: list_spec,
            handler=_list_files_handler,
        ),
        DeferredTool(
            name="attachment_read",
            category="files",
            summary="Read an attached plain UTF-8 text file or text artifact by att_/art_ ID.",
            keywords=("attachment", "attachments", "read", "att", "art", "artifact", "inbox", "text", "id"),
            spec_fn=lambda _rt: read_spec,
            handler=_read_attachment_handler,
        ),
        DeferredTool(
            name="artifact_create",
            category="files",
            summary="Create a validated, secret-scanned UTF-8 text artifact stored via Core's outbox.",
            keywords=("artifact", "artifacts", "create", "export", "report", "outbox", "deliverable", "text"),
            spec_fn=lambda _rt: create_spec,
            handler=_create_artifact_handler,
        ),
    )
