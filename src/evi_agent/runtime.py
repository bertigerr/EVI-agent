"""Runtime composition over EVI Core using `dataclasses.replace` and `KernelRuntime.open`."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

from evi.config import KernelConfig, resolve_evi_home
from evi.daemon import KernelExtensions, KernelRuntime
from evi.decision import DecisionBackend
from evi.model import LLMClient
from evi.sandbox import probe_bwrap_namespaces
from evi_adapters.capabilities import list_installed_skills
from evi_adapters.runtime import default_extensions

from evi_agent.advisory import build_advisory_tools
from evi_agent.disclosure import DisclosureRegistry, tokenize_query
from evi_agent.files import build_file_tools
from evi_agent.harnesses import (
    AUTH_UNVERIFIED_NOTE,
    build_harness_tools,
    discover_harnesses,
)
from evi_agent.native_cli import (
    HOST_RISK_NOTE,
    NativeSessionManager,
    build_native_cli_tools,
)
from evi_agent.workspace import WorkspaceScope, build_workspace_tools, resolve_workspace


@dataclass(slots=True)
class AgentRuntimeBundle:
    """Single-agent runtime bundle pairing Core's KernelRuntime with per-runtime registry and workspace."""

    runtime: KernelRuntime
    workspace: WorkspaceScope
    registry: DisclosureRegistry
    native_sessions: NativeSessionManager

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.native_sessions.shutdown()
        finally:
            self.runtime.close()


def build_agent_extensions(
    workspace_scope: WorkspaceScope,
    *,
    decision_backend: DecisionBackend | None = None,
    native_sessions: NativeSessionManager | None = None,
) -> tuple[KernelExtensions, DisclosureRegistry]:
    """Extend Core's `default_extensions()` via `dataclasses.replace` with a fresh per-runtime registry."""
    manager = native_sessions if native_sessions is not None else NativeSessionManager(workspace_scope)
    deferred = (
        *build_workspace_tools(workspace_scope),
        *build_file_tools(),
        *build_harness_tools(),
        *build_native_cli_tools(manager),
        *build_advisory_tools(manager, workspace_scope),
    )
    registry = DisclosureRegistry(deferred)
    base = default_extensions(decision_backend=decision_backend)
    merged = replace(base, tools=(*base.tools, *registry.build_extensions()))
    return merged, registry


def open_agent_runtime(
    home: Path | str | None = None,
    *,
    workspace: Path | str | None = None,
    llm: LLMClient | None = None,
    owner: str = "agent",
    verbose: bool = False,
    decision_backend: DecisionBackend | None = None,
    create_workspace: bool = True,
    profile: str | None = None,
) -> AgentRuntimeBundle:
    """Open a KernelRuntime wired with Core's stock extensions plus EVI-agent progressive disclosure."""
    resolved_home = resolve_evi_home(home, profile=profile if home is None else None)
    ws_root = resolve_workspace(workspace, evi_home=resolved_home, create=create_workspace)
    scope = WorkspaceScope(ws_root)
    native_sessions = NativeSessionManager(scope)
    extensions, registry = build_agent_extensions(
        scope,
        decision_backend=decision_backend,
        native_sessions=native_sessions,
    )
    rt = KernelRuntime.open(
        resolved_home,
        llm=llm,
        owner=owner,
        verbose=verbose,
        extensions=extensions,
    )
    return AgentRuntimeBundle(
        runtime=rt,
        workspace=scope,
        registry=registry,
        native_sessions=native_sessions,
    )


def offline_tool_catalog(
    home: Path | str | None = None,
    *,
    workspace: Path | str | None = None,
    query: str = "",
    owner: str = "service",
    profile: str | None = None,
) -> dict[str, Any]:
    """Inspect always-on tools, deferred native tools, mounted skills, harnesses, and native CLI profiles offline."""
    resolved_home = resolve_evi_home(home, profile=profile if home is None else None)
    ws_root = resolve_workspace(workspace, evi_home=resolved_home, create=False)
    scope = WorkspaceScope(ws_root)
    native_sessions = NativeSessionManager(scope)
    _, registry = build_agent_extensions(scope, native_sessions=native_sessions)

    cfg_path = resolved_home / "kernel.toml"
    initialized = cfg_path.is_file()
    cfg = KernelConfig.load(resolved_home) if initialized else None
    bwrap_ok, bwrap_detail = probe_bwrap_namespaces()

    fake_rt: Any = SimpleNamespace(config=cfg, owner=owner, mmu=SimpleNamespace(input_event=None)) if cfg is not None else None
    deferred_rows: list[dict[str, Any]] = []
    for tool in registry.deferred_tools:
        if fake_rt is None:
            permitted, reason = False, "EVI_HOME is not initialized (run `evi-agent init`)."
        else:
            permitted, reason = tool.permitted_fn(fake_rt)
        extra_kw = (
            tool.dynamic_keywords_fn(fake_rt)
            if (fake_rt is not None and tool.dynamic_keywords_fn is not None)
            else ()
        )
        deferred_rows.append({
            "name": tool.name,
            "category": tool.category,
            "summary": tool.summary,
            "permitted": permitted,
            "reason": reason,
            "egress": tool.egress,
            "keywords": [*tool.keywords, *extra_kw],
        })

    skills_rows: list[dict[str, Any]] = []
    if cfg is not None and cfg.mounts:
        for sk in list_installed_skills(cfg, bwrap_ok=bwrap_ok):
            skills_rows.append({
                "ref": sk["ref"],
                "workbench": sk["workbench"],
                "skill": sk["name"],
                "summary": sk.get("summary") or sk.get("title") or "",
                "broker": bool(sk.get("broker")),
                "policy": sk.get("policy", "allow"),
                "status": sk.get("status", "available"),
                "discoverable_as_runnable": sk.get("policy") == "allow" and sk.get("status") == "available",
                "invoke_via": "skill_run",
            })

    harnesses_rows = [h.to_dict() for h in discover_harnesses(cfg)] if cfg is not None else []
    native_cli_status = (
        native_sessions.inspect_status(cfg, owner=owner)
        if cfg is not None
        else {
            "config_path": str(resolved_home / "agent.toml"),
            "configured": (resolved_home / "agent.toml").exists(),
            "enabled": False,
            "config_error": "",
            "can_run_sync": False,
            "can_run_async": False,
            "host_risk_note": HOST_RISK_NOTE,
            "auth_note": AUTH_UNVERIFIED_NOTE,
            "profiles": [],
            "runnable_profiles": [],
            "jobs": [],
            "sessions": [],
            "workspace": str(ws_root),
        }
    )

    catalog: dict[str, Any] = {
        "home": str(resolved_home),
        "initialized": initialized,
        "workspace": str(ws_root),
        "workspace_exists": ws_root.is_dir(),
        "owner_mode": owner,
        "bwrap": {"available": bwrap_ok, "detail": bwrap_detail},
        "always_on": ["tool_search"],
        "deferred_tools": deferred_rows,
        "skills": skills_rows,
        "harnesses": harnesses_rows,
        "harness_auth_note": AUTH_UNVERIFIED_NOTE,
        "native_cli": native_cli_status,
    }

    clean_query = query.strip()
    if clean_query:
        # Reuse the runtime search policy. An offline preview has no active input_event.
        preview = registry.search(fake_rt, clean_query) if fake_rt is not None else {}
        matches = preview.get("matches", [])
        catalog["query_preview"] = {
            "query": clean_query,
            "tokens": list(tokenize_query(clean_query)),
            "would_reveal": [m["name"] for m in matches],
            "matched_tools": matches,
            "matched_skills": preview.get("skills", []),
            "unavailable": preview.get("unavailable", []),
        }

    return catalog
