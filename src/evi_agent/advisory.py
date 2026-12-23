"""Deferred `advisor` and `cross_check` tools over the shared native CLI backend.

Design invariants:
- Both tools are progressively disclosed via `tool_search` (searchable as advisor/adviser,
  /advisor, /adviser, cross_check, /cross-check, second opinion, compare).
- Both reuse `NativeSessionManager.execute_ephemeral(...)`: request read-only, independent calls,
  no editor tools, no shared dialogue between models, and zero SQLite access from worker threads.
- No implicit paid calls: callers must explicitly choose approved profile name(s) from
  `$EVI_HOME/agent.toml`. `cross_check` requires >= 2 distinct approved profiles.
- Both tools are marked `egress=True` and reject `brief_path` / file indirection so Core's
  `EgressGate` inspects every outbound brief before execution.
- Returns labeled per-profile responses and failures so EVI remains the sole decision-maker
  and synthesizer.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from evi.daemon import KernelRuntime
from evi.model import ToolSpec

from evi_agent.disclosure import DeferredTool
from evi_agent.harnesses import AUTH_UNVERIFIED_STATUS
from evi_agent.native_cli import (
    AGENT_CONFIG_FILENAME,
    TOOL_RESULT_LIMIT,
    NativeCLIConfig,
    NativeProfileConfig,
    NativeRunOutcome,
    NativeSessionManager,
    _reject_hidden_file_refs,
    _validate_prompt_text,
    bounded_result,
)
from evi_agent.workspace import WorkspaceScope

MAX_CROSS_CHECK_PROFILES = 4

_ADVISOR_PROMPT_PREFIX = (
    "Read-only advisory second opinion request. Do not modify files or execute state-changing commands. "
    "Provide a concise, critical, self-contained analysis of the brief below.\n\n"
    "Brief:\n"
)

_CROSS_CHECK_PROMPT_PREFIX = (
    "Independent read-only cross-check request. Do not modify files or execute state-changing commands. "
    "Evaluate the brief independently and concisely, noting risks, flaws, or trade-offs.\n\n"
    "Brief:\n"
)


def _format_profile_result(
    prof: NativeProfileConfig,
    *,
    target: str,
    outcome: NativeRunOutcome,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "profile": prof.name,
        "cli": prof.cli,
        "provider": prof.provider,
        "model": prof.model,
        "reasoning_effort": prof.reasoning_effort,
        "target": target,
        "mode": "read_only",
        "status": outcome.status,
        "exit_code": outcome.exit_code,
        "response": outcome.output,
        "error": outcome.error,
        "elapsed_ms": outcome.elapsed_ms,
        "truncated": outcome.truncated,
        "auth_status": AUTH_UNVERIFIED_STATUS,
    }
    if outcome.warnings:
        payload["warnings"] = outcome.warnings
    return payload


def build_advisory_tools(
    manager: NativeSessionManager,
    workspace_scope: WorkspaceScope,
) -> tuple[DeferredTool, ...]:
    """Build deferred `advisor` and `cross_check` tools backed by `NativeSessionManager`."""

    def _advisor_permitted(rt: KernelRuntime) -> tuple[bool, str]:
        ncfg, ready = manager.runnable_profiles(rt.config, advisor_only=True)
        if ncfg.config_error:
            return False, ncfg.config_error
        if not ncfg.enabled:
            return (
                False,
                f"Advisor requires opt-in [native_cli] enabled = true in {AGENT_CONFIG_FILENAME}.",
            )
        if not ready:
            return (
                False,
                f"Advisor requires at least 1 enabled, installed advisor-approved profile in {AGENT_CONFIG_FILENAME}.",
            )
        return True, ""

    def _cross_check_permitted(rt: KernelRuntime) -> tuple[bool, str]:
        ncfg, ready = manager.runnable_profiles(rt.config, advisor_only=True)
        if ncfg.config_error:
            return False, ncfg.config_error
        if not ncfg.enabled:
            return (
                False,
                f"cross_check requires opt-in [native_cli] enabled = true in {AGENT_CONFIG_FILENAME}.",
            )
        if len({(p.cli, p.provider, p.model) for p in ready}) < 2:
            return (
                False,
                f"cross_check requires two distinct approved model configurations in {AGENT_CONFIG_FILENAME}.",
            )
        return True, ""

    def _dynamic_keywords(rt: KernelRuntime) -> tuple[str, ...]:
        _ncfg, ready = manager.runnable_profiles(rt.config, advisor_only=True)
        words: list[str] = []
        for prof in ready:
            words.append(prof.name)
            words.append(prof.cli)
            if prof.model:
                words.extend(part for part in re.split(r"[/._:-]+", prof.model) if len(part) >= 2)
        return tuple(words)

    def _advisor_spec(rt: KernelRuntime) -> ToolSpec:
        _ncfg, ready = manager.runnable_profiles(rt.config, advisor_only=True)
        prof_desc = ", ".join(
            f"{p.name} (cli={p.cli}, model={p.model or 'default'}, effort={p.reasoning_effort or 'default'})"
            for p in ready
        )
        return ToolSpec(
            name="advisor",
            description=(
                "Request a bounded, ephemeral, read-only second opinion from one explicitly chosen "
                "approved model profile in $EVI_HOME/agent.toml on a supplied brief. Never makes "
                "implicit calls and NEVER silently substitutes another profile if the Pilot asked for "
                "a profile name not in the approved list (report the missing profile first). "
                f"EVI synthesizes the final decision. Approved profiles: {prof_desc}."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "profile": {
                        "type": "string",
                        "description": "Explicitly chosen approved model profile name from agent.toml.",
                    },
                    "brief": {
                        "type": "string",
                        "description": "Self-contained brief/question for the read-only second opinion.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Permitted target name (default 'workspace').",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (clamped to agent.toml max_timeout_sec).",
                    },
                },
                "required": ["profile", "brief"],
            },
        )

    def _advisor_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
        _reject_hidden_file_refs(args, "advisor")
        profile_name = str(args.get("profile") or "").strip()
        if not profile_name:
            raise ValueError("advisor requires an explicit approved 'profile' (no implicit paid calls)")
        brief = _validate_prompt_text(args.get("brief"), field_name="brief")
        target_name = str(args.get("target") or "workspace").strip()

        ncfg, prof, target_dir, eff_timeout = manager.validate_invocation(
            rt,
            profile_name=profile_name,
            target_name=target_name,
            access="read_only",
            timeout_sec=args.get("timeout_sec"),
            advisor_only=True,
        )
        outcome = manager.execute_ephemeral(
            ncfg=ncfg,
            prof=prof,
            target_dir=target_dir,
            prompt=_ADVISOR_PROMPT_PREFIX + brief,
            timeout_sec=eff_timeout,
            evi_home=rt.config.home,
            workspace_root=workspace_scope.root.resolve(),
            kernel_config=rt.config,
            scrubber_fn=rt.scrubber.scrub,
        )
        payload = _format_profile_result(prof, target=target_name, outcome=outcome)
        payload["tool"] = "advisor"
        payload["synthesis_note"] = "Read-only advisory opinion only; EVI remains the sole owner of decisions."
        return bounded_result(payload)

    def _cross_check_spec(rt: KernelRuntime) -> ToolSpec:
        _ncfg, ready = manager.runnable_profiles(rt.config, advisor_only=True)
        prof_desc = ", ".join(
            f"{p.name} (cli={p.cli}, model={p.model or 'default'}, effort={p.reasoning_effort or 'default'})"
            for p in ready
        )
        return ToolSpec(
            name="cross_check",
            description=(
                "Run an independent, bounded, read-only comparison across >=2 explicitly chosen distinct "
                "approved model profiles on the same supplied brief with no shared dialogue between models. "
                "NEVER silently substitute a missing profile requested by the Pilot (report it first). "
                "Returns labeled results and any partial failures so EVI can synthesize. "
                f"Approved profiles: {prof_desc}."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "profiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": MAX_CROSS_CHECK_PROFILES,
                        "description": "At least 2 distinct explicitly chosen approved profile names.",
                    },
                    "brief": {
                        "type": "string",
                        "description": "Self-contained brief sent independently to each chosen profile.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Permitted target name shared by the chosen profiles (default 'workspace').",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Optional per-profile timeout in seconds (clamped to max_timeout_sec).",
                    },
                },
                "required": ["profiles", "brief"],
            },
        )

    def _cross_check_handler(rt: KernelRuntime, args: dict[str, Any]) -> str:
        _reject_hidden_file_refs(args, "cross_check")
        raw_profiles = args.get("profiles")
        if not isinstance(raw_profiles, list):
            raise TypeError("cross_check requires 'profiles' as a list of >=2 distinct approved profile names")
        chosen: list[str] = []
        seen: set[str] = set()
        for item in raw_profiles:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Each entry in cross_check 'profiles' must be a non-empty profile name")
            clean = item.strip()
            if clean in seen:
                raise ValueError(f"Duplicate profile {clean!r} in cross_check; profiles must be distinct")
            seen.add(clean)
            chosen.append(clean)
        if len(chosen) < 2:
            raise ValueError("cross_check requires at least 2 distinct explicitly chosen approved profiles")
        if len(chosen) > MAX_CROSS_CHECK_PROFILES:
            raise ValueError(f"cross_check allows at most {MAX_CROSS_CHECK_PROFILES} profiles per call")

        brief = _validate_prompt_text(args.get("brief"), field_name="brief")
        target_name = str(args.get("target") or "workspace").strip()

        # Validate ALL chosen profiles upfront before spending any model call.
        validated: list[tuple[NativeCLIConfig, NativeProfileConfig, Any, int]] = []
        for p_name in chosen:
            validated.append(
                manager.validate_invocation(
                    rt,
                    profile_name=p_name,
                    target_name=target_name,
                    access="read_only",
                    timeout_sec=args.get("timeout_sec"),
                    advisor_only=True,
                )
            )

        if len({(p.cli, p.provider, p.model) for _, p, _, _ in validated}) < 2:
            raise ValueError("cross_check requires at least two distinct model configurations")

        # Snapshot immutable inputs before dispatching worker threads (ZERO SQLite access from threads).
        evi_home = rt.config.home
        ws_root = workspace_scope.root.resolve()
        kcfg = rt.config
        scrubber_fn = rt.scrubber.scrub
        prompt_text = _CROSS_CHECK_PROMPT_PREFIX + brief

        def _run_one(item: tuple[NativeCLIConfig, NativeProfileConfig, Any, int]) -> dict[str, Any]:
            ncfg, prof, target_dir, eff_timeout = item
            outcome = manager.execute_ephemeral(
                ncfg=ncfg,
                prof=prof,
                target_dir=target_dir,
                prompt=prompt_text,
                timeout_sec=eff_timeout,
                evi_home=evi_home,
                workspace_root=ws_root,
                kernel_config=kcfg,
                scrubber_fn=scrubber_fn,
            )
            return _format_profile_result(prof, target=target_name, outcome=outcome)

        with ThreadPoolExecutor(max_workers=min(len(validated), validated[0][0].max_concurrent_jobs), thread_name_prefix="evi-xcheck") as pool:
            results = list(pool.map(_run_one, validated))

        succeeded = sum(1 for r in results if r["status"] == "completed")
        failed = sum(1 for r in results if r["status"] == "failed")
        timed_out = sum(1 for r in results if r["status"] == "timed_out")
        partial_failure = 0 < succeeded < len(results)

        return bounded_result(
            {
                "tool": "cross_check",
                "mode": "read_only",
                "independent_runs": True,
                "shared_dialogue": False,
                "target": target_name,
                "profiles": chosen,
                "summary": {
                    "requested": len(results),
                    "succeeded": succeeded,
                    "failed": failed,
                    "timed_out": timed_out,
                    "partial_failure": partial_failure,
                },
                "results": results,
                "auth_status": AUTH_UNVERIFIED_STATUS,
                "synthesis_note": (
                    "Independent read-only responses with no shared dialogue between models; "
                    "EVI synthesizes agreements, disagreements, and any failures."
                ),
            },
        )

    return (
        DeferredTool(
            name="advisor",
            category="advisory",
            summary="Bounded read-only second opinion from one explicitly chosen approved model profile.",
            keywords=(
                "advisor", "adviser", "/advisor", "/adviser", "second", "opinion",
                "consult", "critique", "review", "model",
            ),
            dynamic_keywords_fn=_dynamic_keywords,
            spec_fn=_advisor_spec,
            permitted_fn=_advisor_permitted,
            handler=_advisor_handler,
            recipient="native_cli",
            egress=True,
            max_output_chars=TOOL_RESULT_LIMIT,
        ),
        DeferredTool(
            name="cross_check",
            category="advisory",
            summary="Independent read-only comparison from >=2 distinct approved model profiles on a supplied brief.",
            keywords=(
                "cross_check", "cross-check", "/cross-check", "crosscheck", "cross", "check",
                "compare", "comparison", "consensus", "panel", "second", "opinion", "verify", "models",
            ),
            dynamic_keywords_fn=_dynamic_keywords,
            spec_fn=_cross_check_spec,
            permitted_fn=_cross_check_permitted,
            handler=_cross_check_handler,
            recipient="native_cli",
            egress=True,
            max_output_chars=TOOL_RESULT_LIMIT,
        ),
    )
