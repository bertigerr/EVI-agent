"""Per-runtime progressive tool disclosure over EVI Core's ToolExtension contract.

Design invariants:
- Exactly one always-on `tool_search(query)` extension exposes a compact metadata registry.
- Deferred native extensions stay hidden (`spec_fn` returns `None`) until `tool_search`
  matches and reveals them for the active `rt.mmu.input_event`.
- Revealed tools union across multiple searches within the same `input_event` and expire
  automatically as soon as `rt.mmu.input_event` advances to the next message.
- Empty, generic, or unmatched queries reveal nothing.
- Permissions are checked before revealing AND re-checked at invocation time.
- Same-batch bypasses are prevented both by Core's `step_allowed` snapshot and by
  disclosure/permission checks inside every wrapped handler.
- Approved mounted workbench skills (`policy == "allow"`) are searchable and point to
  Core's existing `skill_run` syscall, which enforces policy and sandboxing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evi.daemon import KernelRuntime, ToolExtension
from evi.model import ToolSpec
from evi.sandbox import SandboxViolationError, probe_bwrap_namespaces
from evi_adapters.capabilities import list_installed_skills

_TOKEN_RE = re.compile(r"[^\W_][\w-]*")
_STOPWORDS = frozenset({
    "a", "an", "and", "any", "all", "by", "can", "do", "everything", "for", "from",
    "get", "help", "how", "i", "in", "into", "is", "it", "me", "my", "of",
    "on", "or", "please", "show", "that", "the", "this", "to", "tool", "tools",
    "use", "using", "what", "with",
})

TOOL_SEARCH_SPEC = ToolSpec(
    name="tool_search",
    description=(
        "Search deferred capabilities (workspace file tools, attachments, artifacts, "
        "host-trusted native CLI sessions, read-only advisor/cross_check, "
        "and approved mounted skills) by concise English keywords. "
        "Matching permitted native tools remain available for all remaining steps of this turn "
        "(until the next user message; no need to re-search already revealed tools). "
        "Provide specific keywords; broad/empty queries return nothing."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Specific capability keywords (e.g. 'workspace read', 'edit file', "
                    "'attachment', 'artifact', 'native cli omp', "
                    "'/advisor', '/cross-check', or a skill name)."
                ),
            },
            "limit": {
                "type": "integer",
                "description": "Maximum matches to return (1..12, default 6).",
            },
        },
        "required": ["query"],
    },
)


def tokenize_query(raw: str) -> tuple[str, ...]:
    """Extract meaningful lowercase search tokens, rejecting empty/generic catch-all queries."""
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.findall(raw.lower()):
        subparts = [match]
        if "_" in match or "-" in match:
            subparts.extend(p for p in re.split(r"[_-]+", match) if p)
        for tok in subparts:
            if len(tok) < 2 or tok in _STOPWORDS or tok in seen:
                continue
            seen.add(tok)
            tokens.append(tok)
    return tuple(tokens)


def _score_candidate(
    query_norm: str,
    tokens: tuple[str, ...],
    *,
    name: str,
    category: str,
    summary: str,
    keywords: tuple[str, ...],
) -> tuple[bool, int, int]:
    """Return `(is_exact_match, matched_token_count, score)` for a query against one candidate."""
    if not tokens:
        return False, 0, 0
    exact = False
    hits = 0
    score = 0
    name_low = name.lower()
    name_dash = name_low.replace("_", "-")
    name_parts = set(re.split(r"[/_-]+", name_low))
    cat_low = category.lower()
    kw_set = {k.lower() for k in keywords if k.strip()}
    slash_kw_bare = {k[1:] for k in kw_set if k.startswith("/") and len(k) > 1}
    summary_tokens = set(_TOKEN_RE.findall(summary.lower()))

    if query_norm == name_low or query_norm.replace(" ", "_") == name_low or query_norm == name_dash:
        exact = True
        score += 12

    for tok in tokens:
        delta = 0
        if tok == name_low or tok == name_dash or tok.replace("-", "_") == name_low:
            exact = True
            delta = 10
        elif tok in slash_kw_bare:
            exact = True
            delta = 9
        elif tok in name_parts:
            delta = 6
        elif tok in kw_set:
            if "_" in tok or "-" in tok:
                exact = True
            delta = 5
        elif tok == cat_low:
            delta = 4
        elif len(tok) >= 3 and any(k.startswith(tok) or tok.startswith(k) for k in kw_set if len(k) >= 3) or len(tok) >= 3 and any(p.startswith(tok) for p in name_parts if len(p) >= 3):
            delta = 3
        elif tok in summary_tokens:
            delta = 2
        if delta:
            hits += 1
            score += delta
    return exact, hits, score


def filter_scored_candidates(
    scored: list[tuple[bool, int, int, str, Any]],
    *,
    token_count: int,
) -> list[tuple[bool, int, int, str, Any]]:
    """Keep high-precision multi-token matches while never dropping explicitly named exact tool/alias matches."""
    if not scored:
        return []
    non_exact_hits = [item[1] for item in scored if not item[0]]
    max_non_exact = max(non_exact_hits) if non_exact_hits else 0
    max_hits = max(item[1] for item in scored)
    min_hits = 2 if (token_count >= 2 and max(max_non_exact, max_hits) >= 2) else 1
    filtered = [item for item in scored if item[0] or item[1] >= min_hits]
    filtered.sort(key=lambda item: (not item[0], -item[1], -item[2], item[3]))
    return filtered


@dataclass(frozen=True, slots=True)
class DeferredTool:
    """Metadata and lazy binding for one progressively disclosed native tool."""

    name: str
    category: str
    summary: str
    keywords: tuple[str, ...]
    spec_fn: Callable[[KernelRuntime], ToolSpec | None]
    handler: Callable[[KernelRuntime, dict[str, Any]], str]
    permitted_fn: Callable[[KernelRuntime], tuple[bool, str]] = lambda _rt: (True, "")
    dynamic_keywords_fn: Callable[[KernelRuntime], tuple[str, ...]] | None = None
    recipient: str = "local"
    egress: bool = False
    max_output_chars: int = 16_000


class DisclosureRegistry:
    """Per-runtime registry holding deferred tools and per-event disclosure state."""

    def __init__(self, tools: tuple[DeferredTool, ...]) -> None:
        names: set[str] = set()
        for tool in tools:
            if not tool.name or tool.name == "tool_search" or tool.name in names:
                raise ValueError(f"Invalid or duplicate deferred tool name: {tool.name!r}")
            names.add(tool.name)
        self._tools: tuple[DeferredTool, ...] = tools
        self._active_event_id: int | None = None
        self._revealed: set[str] = set()
        self._bwrap_ok_cache: bool | None = None

    @property
    def deferred_tools(self) -> tuple[DeferredTool, ...]:
        return self._tools

    def _bwrap_ok(self) -> bool:
        if self._bwrap_ok_cache is None:
            ok, _ = probe_bwrap_namespaces()
            self._bwrap_ok_cache = ok
        return self._bwrap_ok_cache

    def revealed_for(self, event_id: int | None) -> frozenset[str]:
        if event_id is None or self._active_event_id != event_id:
            return frozenset()
        return frozenset(self._revealed)

    def is_revealed(self, rt: KernelRuntime, tool_name: str) -> bool:
        event_id = rt.mmu.input_event
        return event_id is not None and self._active_event_id == event_id and tool_name in self._revealed

    def _reveal(self, event_id: int, names: list[str]) -> None:
        if self._active_event_id != event_id:
            self._active_event_id = event_id
            self._revealed = set()
        self._revealed.update(names)

    def _all_keywords(self, tool: DeferredTool, rt: KernelRuntime) -> tuple[str, ...]:
        if tool.dynamic_keywords_fn is None:
            return tool.keywords
        extra = tool.dynamic_keywords_fn(rt)
        return (*tool.keywords, *extra) if extra else tool.keywords

    def _search_skills(
        self,
        rt: KernelRuntime,
        query_norm: str,
        tokens: tuple[str, ...],
        limit: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Search mounted workbench skills without exposing denied or approval-only skills as runnable."""
        if not rt.config.mounts or not tokens:
            return [], []
        installed = list_installed_skills(rt.config, bwrap_ok=self._bwrap_ok())
        runnable_scored: list[tuple[bool, int, int, str, dict[str, Any]]] = []
        blocked: list[dict[str, Any]] = []
        for sk in installed:
            ref = str(sk["ref"])
            wb = str(sk["workbench"])
            sk_name = str(sk["name"])
            summary = str(sk.get("summary") or sk.get("title") or "")
            kws = (
                "skill", "skills", "skill_run", wb, sk_name, ref,
                str(sk.get("kind") or ""), str(sk.get("mode") or ""),
                *(str(a.get("name") or "") for a in sk.get("args", ()) if isinstance(a, dict)),
            )
            exact, hits, score = _score_candidate(
                query_norm,
                tokens,
                name=ref,
                category="skill",
                summary=summary,
                keywords=kws,
            )
            if score <= 0:
                continue
            policy = str(sk.get("policy") or "allow")
            if policy == "allow" and sk.get("status") != "available":
                blocked.append({"ref": ref, "kind": "skill", "reason": "execution unavailable"})
                continue
            if policy == "allow":
                runnable_scored.append((
                    exact,
                    hits,
                    score,
                    ref,
                    {
                        "ref": ref,
                        "workbench": wb,
                        "skill": sk_name,
                        "summary": summary,
                        "broker": bool(sk.get("broker")),
                        "status": str(sk.get("status") or "available"),
                        "invoke_via": "skill_run",
                    },
                ))
            else:
                reason = (
                    "denied by security.skill_policies"
                    if policy == "deny"
                    else "requires explicit Pilot approval (cannot be invoked directly by ROOT)"
                )
                blocked.append({"ref": ref, "kind": "skill", "reason": reason})
        filtered = filter_scored_candidates(runnable_scored, token_count=len(tokens))
        return [item[4] for item in filtered[:limit]], blocked[:limit]

    def search(self, rt: KernelRuntime, query: str, *, limit: int = 6) -> dict[str, Any]:
        """Search deferred tools and approved mounted skills; reveal only matching permitted native tools."""
        event_id = rt.mmu.input_event
        clean_query = query.strip()
        bounded_limit = max(1, min(int(limit), 12))
        tokens = tokenize_query(clean_query)
        if not tokens:
            return {
                "query": clean_query,
                "revealed": [],
                "matches": [],
                "skills": [],
                "unavailable": [],
                "note": (
                    "Provide specific capability keywords (for example: 'workspace read', "
                    "'workspace edit', 'glob search', 'attachment', 'artifact', 'native cli', "
                    "'/advisor', '/cross-check', or a skill name)."
                ),
            }

        query_norm = " ".join(clean_query.lower().split())
        scored: list[tuple[bool, int, int, str, DeferredTool]] = []
        for tool in self._tools:
            exact, hits, score = _score_candidate(
                query_norm,
                tokens,
                name=tool.name,
                category=tool.category,
                summary=tool.summary,
                keywords=self._all_keywords(tool, rt),
            )
            if score > 0:
                scored.append((exact, hits, score, tool.name, tool))
        ranked = filter_scored_candidates(scored, token_count=len(tokens))

        active_before = self.revealed_for(event_id)
        matches: list[dict[str, Any]] = []
        unavailable: list[dict[str, Any]] = []
        matched_names: list[str] = []

        for _exact, _hits, _score, _name, tool in ranked:
            if len(matches) >= bounded_limit:
                break
            permitted, reason = tool.permitted_fn(rt)
            if not permitted:
                if len(unavailable) < bounded_limit:
                    unavailable.append({
                        "name": tool.name,
                        "category": tool.category,
                        "reason": reason or "Not permitted by current policy",
                    })
                continue
            matched_names.append(tool.name)
            matches.append({
                "name": tool.name,
                "category": tool.category,
                "summary": tool.summary,
            })

        added_now = [n for n in matched_names if n not in active_before]
        if event_id is not None and matched_names:
            self._reveal(event_id, matched_names)

        skill_matches, skill_blocked = self._search_skills(rt, query_norm, tokens, bounded_limit)
        for item in skill_blocked:
            if len(unavailable) < bounded_limit:
                unavailable.append(item)

        payload: dict[str, Any] = {
            "query": clean_query,
            "revealed": matched_names if event_id is not None else [],
            "active_revealed": sorted(self.revealed_for(event_id)),
            "matches": matches,
            "skills": skill_matches,
            "unavailable": unavailable,
        }
        if matched_names and not added_now and event_id is not None:
            payload["next_step"] = (
                "All matched native tools are already revealed for this turn; "
                "call them directly without searching again until the next user message."
            )
        elif matched_names:
            payload["next_step"] = (
                "Revealed native tools remain available for all remaining steps of this turn "
                "(no need to re-search them until the next user message); "
                "do not call newly revealed tools in the same batch as tool_search."
            )
        elif skill_matches:
            payload["next_step"] = "Invoke approved mounted skills via Core's skill_run(workbench, skill, args?)."
        return payload

    def build_extensions(self) -> tuple[ToolExtension, ...]:
        """Build EVI Core ToolExtension tuples: always-on `tool_search` + lazy deferred tools."""

        def _search_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
            query = args.get("query")
            if not isinstance(query, str):
                raise TypeError("tool_search requires string 'query'")
            raw_limit = args.get("limit", 6)
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                raise TypeError("tool_search 'limit' must be an integer")
            result = self.search(rt, query, limit=raw_limit)
            return json.dumps(result, ensure_ascii=False)

        extensions: list[ToolExtension] = [
            ToolExtension(
                name="tool_search",
                spec_fn=lambda _rt: TOOL_SEARCH_SPEC,
                handler=_search_handler,
                recipient="local",
                egress=False,
                max_output_chars=8_000,
            )
        ]

        for tool in self._tools:
            extensions.append(self._wrap_deferred(tool))

        return tuple(extensions)

    def _wrap_deferred(self, tool: DeferredTool) -> ToolExtension:
        def _gated_spec(rt: KernelRuntime, _tool: DeferredTool = tool) -> ToolSpec | None:
            if not self.is_revealed(rt, _tool.name):
                return None
            permitted, _reason = _tool.permitted_fn(rt)
            if not permitted:
                return None
            return _tool.spec_fn(rt)

        def _gated_handler(rt: KernelRuntime, args: dict[str, Any], _tool: DeferredTool = tool) -> str:
            if not self.is_revealed(rt, _tool.name):
                raise SandboxViolationError(
                    f"Tool {_tool.name!r} is not revealed for the current turn; call tool_search first."
                )
            permitted, reason = _tool.permitted_fn(rt)
            if not permitted:
                raise SandboxViolationError(reason or f"Tool {_tool.name!r} is not permitted.")
            return _tool.handler(rt, args)

        return ToolExtension(
            name=tool.name,
            spec_fn=_gated_spec,
            handler=_gated_handler,
            recipient=tool.recipient,
            egress=tool.egress,
            max_output_chars=tool.max_output_chars,
        )
