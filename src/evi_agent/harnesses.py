"""Opt-in CLI harness discovery and scoped session launch routed through EVI Core's ProcessManager.

Security and operational invariants:
- Harnesses are strictly opt-in from `kernel.toml` (`[harnesses.<name>]` with `enabled = true`)
  and must reference an explicit `[profiles.<name>]` plus a mounted target workbench.
- Discovery NEVER claims a runtime is authenticated merely because a binary exists on host.
- `harness_run` routes exclusively through Core's `rt.procmgr.spawn(...)`, preserving Core's
  `bwrap` isolation, `trusted_local_workers` opt-in enforcement, verifier policy, secret
  scrubbing, broker socket isolation, and failure state transitions.
- Returned handles are controlled via Core's stock `proc_ctl(pid, action, payload?)` syscall.
- Marked `egress=True` so Core's `EgressGate` inspects briefs when `[decision].mode != "off"`.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evi.config import KernelConfig, WorkbenchManifest
from evi.daemon import KernelRuntime
from evi.model import ToolSpec
from evi.sandbox import SandboxViolationError

from evi_agent.disclosure import DeferredTool

AUTH_UNVERIFIED_STATUS = "unverified"
AUTH_UNVERIFIED_NOTE = (
    "Binary presence does not confirm provider authentication, API credentials, or account login."
)


@dataclass(frozen=True, slots=True)
class HarnessStatus:
    """Read-only status for one configured CLI harness in kernel.toml."""

    name: str
    command_name: str
    enabled: bool
    installed: bool
    bwrap_status: str
    profiles: tuple[str, ...]
    auth_status: str = AUTH_UNVERIFIED_STATUS

    @property
    def runnable(self) -> bool:
        return self.enabled and self.installed and bool(self.profiles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command_name,
            "enabled": self.enabled,
            "installed": self.installed,
            "bwrap_status": self.bwrap_status,
            "profiles": list(self.profiles),
            "runnable": self.runnable,
            "auth_status": self.auth_status,
            "auth_note": AUTH_UNVERIFIED_NOTE,
        }


def is_command_installed(cmd0: str) -> bool:
    """Return True if a harness command binary exists and is executable on this host."""
    if not cmd0:
        return False
    if cmd0 == "evi-ctl":
        return True
    if "/" in cmd0:
        p = Path(cmd0)
        return p.is_file() and os.access(p, os.X_OK)
    return shutil.which(cmd0) is not None


def discover_harnesses(cfg: KernelConfig, *, enabled_only: bool = False) -> list[HarnessStatus]:
    """Inspect configured CLI harnesses and their opt-in profiles without invoking them."""
    profiles_by_harness: dict[str, list[str]] = {}
    for prof_name, prof in sorted(cfg.profiles.items()):
        if prof.harness == "native_lite":
            continue
        profiles_by_harness.setdefault(prof.harness, []).append(prof_name)

    statuses: list[HarnessStatus] = []
    for name, harness in sorted(cfg.harnesses.items()):
        if enabled_only and not harness.enabled:
            continue
        cmd0 = harness.cmd[0] if harness.cmd else ""
        installed = is_command_installed(cmd0)
        bwrap_status = "unverified" if installed else "missing command"
        command_name = Path(cmd0).name if cmd0 else ""
        statuses.append(
            HarnessStatus(
                name=name,
                command_name=command_name,
                enabled=harness.enabled,
                installed=installed,
                bwrap_status=bwrap_status,
                profiles=tuple(profiles_by_harness.get(name, ())),
            )
        )
    return statuses


def runnable_harnesses(cfg: KernelConfig) -> list[HarnessStatus]:
    return [h for h in discover_harnesses(cfg, enabled_only=True) if h.runnable]


def _harness_run_permitted(rt: KernelRuntime) -> tuple[bool, str]:
    if rt.owner == "cli:chat":
        return (
            False,
            "Harness sessions require a long-lived runtime (evi-agent up or interactive chat).",
        )
    if not rt.config.mounts:
        return False, "No mounted workbenches configured in kernel.toml; mount a target workbench first."
    ready = runnable_harnesses(rt.config)
    if not ready:
        return (
            False,
            "No installed CLI harness with an enabled profile in kernel.toml.",
        )
    return True, ""


def _harness_dynamic_keywords(rt: KernelRuntime) -> tuple[str, ...]:
    """Expose enabled+installed harness and profile names as search keywords only when ready."""
    if rt.owner == "cli:chat" or not rt.config.mounts:
        return ()
    words: list[str] = []
    for item in runnable_harnesses(rt.config):
        words.append(item.name)
        if item.command_name:
            words.append(item.command_name)
        words.extend(item.profiles)
    return tuple(words)


def _harness_list_handler(rt: KernelRuntime, _args: dict[str, Any]) -> str:
    statuses = discover_harnesses(rt.config)
    workbenches: list[dict[str, Any]] = []
    for wb_id, wb_root in sorted(rt.config.mounts.items()):
        try:
            mf = WorkbenchManifest.load_optional(wb_id, wb_root)
            workbenches.append({
                "id": wb_id,
                "sandbox": mf.sandbox,
                "trusted_local": wb_id in rt.config.security.trusted_local_workers,
                "default_profile": mf.default_profile,
                "has_verifier": bool(mf.verifier_cmd),
            })
        except (OSError, ValueError):
            workbenches.append({"id": wb_id, "sandbox": "invalid", "trusted_local": False})
    can_spawn, reason = _harness_run_permitted(rt)
    return json.dumps(
        {
            "can_start_sessions": can_spawn,
            "reason": reason,
            "harnesses": [h.to_dict() for h in statuses],
            "workbenches": workbenches,
            "control_tool": "proc_ctl",
            "auth_note": AUTH_UNVERIFIED_NOTE,
        },
        ensure_ascii=False,
    )


def _harness_run_spec(rt: KernelRuntime) -> ToolSpec:
    ready = runnable_harnesses(rt.config)
    profile_list = ", ".join(
        f"{p} (harness={h.name})" for h in ready for p in h.profiles
    )
    wb_list = ", ".join(sorted(rt.config.mounts))
    return ToolSpec(
        name="harness_run",
        description=(
            "Start an isolated, scoped CLI harness session via EVI Core's ProcessManager for an explicit "
            "mounted workbench, opt-in profile, and brief. Returns a task handle (pid) to inspect, steer, "
            "resume (questions only), fetch results, or kill via Core's `proc_ctl`. "
            f"Enabled+installed profiles (auth unverified): {profile_list}. "
            f"Mounted workbenches: {wb_list}."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "workbench": {"type": "string", "description": "Mounted target workbench ID."},
                "profile": {"type": "string", "description": "Explicit opt-in profile name from kernel.toml."},
                "brief": {"type": "string", "description": "Self-contained goal/instructions for the CLI harness session."},
            },
            "required": ["workbench", "profile", "brief"],
        },
    )


def _harness_run_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
    permitted, reason = _harness_run_permitted(rt)
    if not permitted:
        raise SandboxViolationError(reason)
    if "verifier_cmd" in args:
        raise ValueError("Only a workbench manifest may configure verifier_cmd")

    wb_id = str(args.get("workbench") or "").strip()
    profile_name = str(args.get("profile") or "").strip()
    if not wb_id or not profile_name:
        raise ValueError("harness_run requires explicit 'workbench' and 'profile'")
    if wb_id not in rt.config.mounts:
        raise ValueError(f"Unknown workbench {wb_id!r}; mounted: {sorted(rt.config.mounts)}")

    prof = rt.config.profiles.get(profile_name)
    if prof is None:
        raise ValueError(f"Unknown profile {profile_name!r}; available: {sorted(rt.config.profiles)}")
    if prof.harness == "native_lite":
        raise ValueError(
            f"Profile {profile_name!r} uses native_lite, not a CLI harness; use Core proc_spawn for native_lite."
        )
    harness = rt.config.harnesses.get(prof.harness)
    if harness is None or not harness.enabled or not harness.cmd:
        raise SandboxViolationError(f"CLI harness {prof.harness!r} is disabled or missing in kernel.toml")
    if not is_command_installed(harness.cmd[0]):
        raise SandboxViolationError(
            f"CLI harness {prof.harness!r} command {Path(harness.cmd[0]).name!r} is not installed on this host"
        )

    wb_root = rt.config.mounts[wb_id].resolve()
    manifest = WorkbenchManifest.load_optional(wb_id, wb_root)
    # The egress gate sees the tool arguments, not files read after authorization.
    brief = args.get("brief")
    if not isinstance(brief, str) or not brief.strip() or "brief_path" in args:
        raise ValueError("harness_run requires an explicit non-empty brief, not a file reference")

    pid = rt.procmgr.spawn(
        workbench_id=wb_id,
        brief_text=brief,
        parent_epoch=rt.mmu.epoch_id,
        profile_name=prof.name,
        target="cli",
        parent_run=rt.run_id,
    )
    return json.dumps(
        {
            "pid": pid,
            "state": "RUNNING",
            "workbench": manifest.id,
            "profile": prof.name,
            "harness": harness.name,
            "sandbox": manifest.sandbox,
            "auth_status": AUTH_UNVERIFIED_STATUS,
            "control": "Use proc_ctl(pid, action, payload?) with status, result, steer, resume, or kill.",
        },
        ensure_ascii=False,
    )


def build_harness_tools() -> tuple[DeferredTool, ...]:
    """Create progressive-disclosure tools for opt-in CLI harness discovery and session launch."""
    list_spec = ToolSpec(
        name="harness_list",
        description=(
            "Inspect configured CLI harnesses (e.g. codex, claude_code, pi, agy, or custom opt-in harnesses), "
            "whether each is enabled and installed, available profiles, and mounted workbenches. "
            "Never assumes a binary is authenticated."
        ),
        input_schema={"type": "object", "properties": {}},
    )
    return (
        DeferredTool(
            name="harness_list",
            category="harness",
            summary="List configured CLI harnesses, opt-in profiles, bwrap readiness, and mounted workbenches.",
            keywords=(
                "harness", "harnesses", "worker", "workers", "cli", "profile", "profiles",
                "codex", "claude", "claude_code", "pi", "agy", "session", "status",
            ),
            spec_fn=lambda _rt: list_spec,
            handler=_harness_list_handler,
        ),
        DeferredTool(
            name="harness_run",
            category="harness",
            summary=(
                "Start a scoped CLI harness session for an explicit workbench, brief, and opt-in profile "
                "(controlled via proc_ctl)."
            ),
            keywords=("harness", "session", "cli", "delegate", "worker", "run", "spawn", "coding"),
            dynamic_keywords_fn=_harness_dynamic_keywords,
            spec_fn=_harness_run_spec,
            permitted_fn=_harness_run_permitted,
            handler=_harness_run_handler,
            recipient="cli_harness",
            egress=True,
            max_output_chars=8_000,
        ),
    )
