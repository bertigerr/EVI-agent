"""Independent CLI launcher for EVI-agent (`evi-agent` / `python -m evi_agent`)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TextIO

from evi.config import (
    KernelConfig,
    TelegramConfig,
    init_evi_home,
    node_profile_home,
    resolve_evi_home,
    resolve_secret_ref,
)
from evi.daemon import RuntimeBusyError
from evi.db import utc_now_iso
from evi.model import LLMClient, LLMError
from evi_adapters import operator
from evi_adapters.telegram import TelegramError, TelegramPoller
from evi_adapters.ui_http import DEFAULT_UI_PORT, serve_ui

from evi_agent import __version__
from evi_agent.agents_md import seed_identity_agents_md
from evi_agent.runtime import offline_tool_catalog, open_agent_runtime
from evi_agent.workspace import resolve_workspace


def _add_node_flags(p: argparse.ArgumentParser, *, top_level: bool = False) -> None:
    default = None if top_level else argparse.SUPPRESS
    grp = p.add_mutually_exclusive_group()
    grp.add_argument(
        "--personal",
        dest="node_profile",
        action="store_const",
        const="personal",
        default=default,
        help="Target the Personal node (~/.evi).",
    )
    grp.add_argument(
        "--work",
        dest="node_profile",
        action="store_const",
        const="work",
        default=default,
        help="Target the Work node (~/.evi-work).",
    )


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--home", default=None, help="Explicit EVI_HOME directory (defaults to Core's resolution).")
    _add_node_flags(p)
    p.add_argument(
        "--workspace",
        default=None,
        help="Dedicated standalone workspace directory (defaults to EVI_WORKSPACE or ~/evi; must not overlap EVI_HOME).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evi-agent",
        description=(
            "Single persistent EVI agent with progressive tool disclosure, scoped workspace, "
            "opt-in CLI harnesses, host-trusted native CLI sessions, and advisory tools."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    _add_node_flags(parser, top_level=True)
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize an EVI_HOME node and separate agent workspace.")
    _add_common_flags(p_init)
    p_init.add_argument("--profile", choices=("personal", "work"), default=None, help="Optional Core node profile.")
    p_init.add_argument("--name", default=None, help="Optional human-readable node name.")

    p_tools = sub.add_parser(
        "tools",
        help="Inspect always-on, deferred, skill, harness, and native CLI tools offline (no LLM).",
    )
    _add_common_flags(p_tools)
    p_tools.add_argument("--query", default="", help="Optional search query to preview what tool_search would reveal.")
    p_tools.add_argument(
        "--owner",
        choices=("service", "cli:chat"),
        default="service",
        help="Evaluate permissions as a long-lived runtime ('service', default) or one-shot 'cli:chat'.",
    )
    p_tools.add_argument("--json", dest="as_json", action="store_true", help="Print machine-readable JSON.")

    p_chat = sub.add_parser("chat", help="Run a single-turn chat or interactive REPL over EVI Core.")
    _add_common_flags(p_chat)
    p_chat.add_argument("prompt", nargs="*", help="Optional single-turn prompt (combines with piped stdin).")
    p_chat.add_argument("--verbose", action="store_true", help="Write verbose ROOT trace to logs/verbose.jsonl.")

    p_up = sub.add_parser(
        "up",
        help="Run a long-lived single-owner agent supervisor (supports Telegram, CLI IPC, harnesses, and optional EVI UI API).",
    )
    _add_common_flags(p_up)
    p_up.add_argument(
        "--ui",
        action="store_true",
        help="Serve Core's hardened loopback HTTP+SSE UI API alongside this runtime.",
    )
    p_up.add_argument(
        "--ui-port",
        type=int,
        default=None,
        help=f"Loopback TCP port for --ui (0 for ephemeral; defaults to node.listen port or {DEFAULT_UI_PORT}).",
    )
    p_up.add_argument(
        "--ui-origin",
        action="append",
        default=[],
        help="Additional allowed browser Origin header for --ui (repeatable).",
    )
    p_up.add_argument("--verbose", action="store_true", help="Write verbose ROOT trace to logs/verbose.jsonl.")

    p_env = sub.add_parser(
        "launcher-env",
        help="Print shell exports for EVI_BIN/EVI_PYTHON (or --unset to roll back) so plain `evi-app` runs EVI-agent.",
    )
    p_env.add_argument("--workspace", default=None, help="Optional EVI_WORKSPACE directory to export.")
    p_env.add_argument("--bin-path", default=None, help="Explicit path to evi-app-agent launcher shim.")
    p_env.add_argument("--python-path", default=None, help="Explicit path to Python 3.12+ interpreter.")
    p_env.add_argument(
        "--unset",
        action="store_true",
        help="Print unset statements to roll back plain `evi-app` to stock EVI Core.",
    )

    return parser


def _format_catalog_text(cat: dict[str, Any]) -> str:
    lines: list[str] = [
        f"EVI-agent {__version__}",
        f"EVI_HOME:   {cat['home']} ({'initialized' if cat['initialized'] else 'not initialized'})",
        f"Workspace:  {cat['workspace']} ({'exists' if cat['workspace_exists'] else 'will be created on run'})",
        f"Owner mode: {cat['owner_mode']}",
        f"bwrap:      {'available' if cat['bwrap']['available'] else 'unavailable'} ({cat['bwrap']['detail']})",
        "",
        "AGENTS.md instructions (loaded into Zone A on epoch boot/rotate):",
    ]
    agents_info = cat.get("agents_md") or {}
    for label, key in (("node", "node"), ("workspace", "workspace")):
        layer = agents_info.get(key) or {}
        st = layer.get("status", "missing")
        path_str = layer.get("path", "")
        meta = f"{layer.get('bytes', 0)} B"
        if layer.get("truncated"):
            meta += ", truncated"
        if layer.get("error"):
            meta += f", error={layer['error']}"
        lines.append(f"  - {label}: {st} ({path_str}; {meta})")
    lines.extend([
        "",
        "Always-on agent extension:",
        "  - tool_search(query, limit?) -> progressively reveals matching permitted tools for the current turn",
        "",
        "Deferred native tools (hidden until matched by tool_search):",
    ])
    for row in cat["deferred_tools"]:
        status = "permitted" if row["permitted"] else f"denied: {row['reason']}"
        egress = " [egress-guarded]" if row["egress"] else ""
        lines.append(f"  - {row['name']} [{row['category']}]{egress}: {row['summary']} ({status})")

    lines.append("")
    lines.append("Mounted workbench skills (discoverable via tool_search -> invoked via Core skill_run):")
    if cat["skills"]:
        for sk in cat["skills"]:
            mode = "broker" if sk["broker"] else "offline"
            lines.append(
                f"  - {sk['ref']} ({mode}, policy={sk['policy']}, status={sk['status']}): {sk['summary']}"
            )
    else:
        lines.append("  - None mounted.")

    lines.append("")
    lines.append(f"Configured CLI harnesses ({cat['harness_auth_note']}):")
    if cat["harnesses"]:
        for h in cat["harnesses"]:
            profs = ", ".join(h["profiles"]) if h["profiles"] else "none"
            lines.append(
                f"  - {h['name']} (cmd={h['command'] or '?'}, enabled={h['enabled']}, "
                f"installed={h['installed']}, bwrap={h['bwrap_status']}, "
                f"profiles=[{profs}], auth={h['auth_status']})"
            )
    else:
        lines.append("  - None configured.")

    nc = cat.get("native_cli") or {}
    lines.append("")
    lines.append(
        f"Opt-in host-trusted native CLI sessions ({nc.get('config_path', 'agent.toml')}, "
        f"enabled={nc.get('enabled', False)}):"
    )
    if nc.get("config_error"):
        lines.append(f"  - Config error (fail-closed): {nc['config_error']}")
    elif nc.get("profiles"):
        for p in nc["profiles"]:
            lines.append(
                f"  - {p['name']} (cli={p['cli']}, model={p['model'] or 'default'}, "
                f"effort={p['reasoning_effort'] or 'default'}, access={p['access']}, "
                f"trusted_account={p['trusted_account']}, installed={p['installed']}, "
                f"runnable={p['runnable']}, auth={p['auth_status']})"
            )
    else:
        lines.append("  - None configured (disabled by default).")
    if nc.get("host_risk_note"):
        lines.append(f"  Note: {nc['host_risk_note']}")

    if "query_preview" in cat:
        qp = cat["query_preview"]
        lines.extend([
            "",
            f"Query preview for {qp['query']!r}:",
            f"  would_reveal: {qp['would_reveal']}",
            f"  matched_skills: {[s['ref'] for s in qp['matched_skills']]}",
            f"  unavailable: {qp['unavailable']}",
        ])
    return "\n".join(lines) + "\n"


def _locate_launcher_bin(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_file() and os.access(p, os.X_OK) else None
    # Resolving the interpreter symlink would leave the virtual environment.
    sibling = Path(sys.executable).absolute().parent / "evi-app-agent"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return sibling
    found = shutil.which("evi-app-agent")
    return Path(found).resolve() if found else None


def run_launcher_env_cli(
    *,
    workspace: str | None = None,
    bin_path: str | None = None,
    python_path: str | None = None,
    unset: bool = False,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Print POSIX shell exports for plain `evi-app` opt-in via EVI_BIN / EVI_PYTHON / EVI_WORKSPACE."""
    if unset:
        stdout.write("unset EVI_BIN EVI_PYTHON EVI_WORKSPACE\n")
        return 0
    resolved_bin = _locate_launcher_bin(bin_path)
    if resolved_bin is None:
        stderr.write(
            "Error: executable `evi-app-agent` not found. Install evi-agent into your EVI Python environment "
            "(e.g. `pip install --no-index --no-build-isolation --no-deps -e ../EVI-core -e .`) "
            "or pass --bin-path.\n"
        )
        return 1
    py_target = Path(python_path or sys.executable).expanduser().absolute()
    if not (py_target.is_file() and os.access(py_target, os.X_OK)):
        stderr.write(f"Error: Python interpreter not executable: {py_target}\n")
        return 1
    stdout.write(f"export EVI_BIN={shlex.quote(str(resolved_bin))}\n")
    stdout.write(f"export EVI_PYTHON={shlex.quote(str(py_target))}\n")
    ws_val = workspace if workspace is not None else os.environ.get("EVI_WORKSPACE", "").strip()
    if ws_val:
        stdout.write(f"export EVI_WORKSPACE={shlex.quote(str(Path(ws_val).expanduser()))}\n")
    return 0


def run_init_cli(
    *,
    home: str | None,
    workspace: str | None,
    profile: str | None = None,
    name: str | None = None,
    stdout: TextIO = sys.stdout,
) -> int:
    resolved_home = resolve_evi_home(home, profile=profile if home is None else None)
    # Validate non-overlap before touching disk.
    ws_preview = resolve_workspace(workspace, evi_home=resolved_home, create=False)
    report = init_evi_home(resolved_home, profile=profile, node_name=name)
    agents_path, agents_created = seed_identity_agents_md(report.home)
    ws_root = resolve_workspace(ws_preview, evi_home=report.home, create=True)
    stdout.write(f"Initialized EVI_HOME:  {report.home}\n")
    stdout.write(f"Initialized workspace: {ws_root}\n")
    if agents_created:
        stdout.write(f"Initialized AGENTS.md: {agents_path}\n")
    if report.created_files:
        stdout.write(f"Created {len(report.created_files)} file(s).\n")
    return 0


def run_tools_cli(
    *,
    home: str | None,
    workspace: str | None,
    query: str = "",
    owner: str = "service",
    as_json: bool = False,
    profile: str | None = None,
    stdout: TextIO = sys.stdout,
) -> int:
    cat = offline_tool_catalog(home, workspace=workspace, query=query, owner=owner, profile=profile)
    if as_json:
        stdout.write(json.dumps(cat, indent=2, ensure_ascii=False) + "\n")
    else:
        stdout.write(_format_catalog_text(cat))
    return 0


def run_chat_cli(
    *,
    home: str | None,
    workspace: str | None,
    prompt_parts: Sequence[str] = (),
    verbose: bool = False,
    profile: str | None = None,
    llm: LLMClient | None = None,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    resolved_home = resolve_evi_home(home, profile=profile if home is None else None)
    prompt_arg = " ".join(p for p in prompt_parts if p).strip()
    is_interactive = input_fn is not None or stdin.isatty()
    piped_text = "" if (is_interactive or input_fn is not None) else stdin.read().strip()
    combined = "\n\n".join(p for p in (prompt_arg, piped_text) if p).strip()
    single_turn = bool(prompt_arg or piped_text or not is_interactive)

    owner = "cli:chat" if single_turn else "agent:repl"
    try:
        bundle_ctx = open_agent_runtime(
            resolved_home,
            workspace=workspace,
            llm=llm,
            owner=owner,
            verbose=verbose,
        )
    except RuntimeBusyError:
        cfg = KernelConfig.load(resolved_home)
        if not operator.service_owner(cfg):
            stderr.write("Error: EVI_HOME is already locked by another active runtime.\n")
            return 1
        if workspace is not None:
            stderr.write("Error: cannot override a running service's workspace. Omit --workspace to use its workspace.\n")
            return 1
        if single_turn:
            if not combined:
                stderr.write("Error: empty chat input.\n")
                return 1
            return operator.request(cfg, "message", {"text": combined}, stdout)
        reader = input_fn or input
        stdout.write("Attached to running EVI service — /status, /rotate [note], /allow-once <hash>, /quit\n")
        while True:
            try:
                line = reader("agent> ").strip()
            except (EOFError, KeyboardInterrupt):
                stdout.write("\n")
                return 0
            if not line:
                continue
            if line in {"/quit", "/exit"}:
                return 0
            if line == "/status":
                operator.request(cfg, "status", {}, stdout)
            elif line == "/rotate" or line.startswith("/rotate "):
                operator.request(cfg, "hot_rotate", {"note": line.removeprefix("/rotate").strip()}, stdout)
            elif line.startswith("/allow-once "):
                h = line.split(None, 1)[1].strip().lower()
                operator.request(cfg, "egress_grant", {"approval_hash": h}, stdout)
            else:
                operator.request(cfg, "message", {"text": line}, stdout)

    with bundle_ctx as bundle:
        rt = bundle.runtime
        if single_turn:
            if not combined:
                stderr.write("Error: empty chat input.\n")
                return 1
            try:
                turn = rt.handle_user_message(combined, channel="cli")
            except (LLMError, ValueError) as exc:
                stderr.write(f"Error: {exc}\n")
                return 1
            stdout.write(f"{turn.reply_text}\n")
            stderr.write(f"{rt.mmu.format_telemetry_footer()}\n")
            return int(turn.status == "stopped")

        reader = input_fn or input
        stdout.write(
            f"EVI-agent {__version__} · model={rt.config.root.provider}/{rt.config.root.model} · "
            f"workspace={bundle.workspace.root}\n"
            "Commands: /tools [query], /status, /rotate [note], /allow-once <hash>, /quit\n"
        )
        while True:
            try:
                line = reader("agent> ").strip()
            except (EOFError, KeyboardInterrupt):
                stdout.write("\n")
                return 0
            if not line:
                continue
            if line in {"/quit", "/exit"}:
                return 0
            if line == "/status":
                stdout.write(f"{rt.mmu.format_telemetry_footer()}\n")
                continue
            if line == "/tools" or line.startswith("/tools "):
                q = line.removeprefix("/tools").strip()
                cat = offline_tool_catalog(
                    rt.config.home,
                    workspace=bundle.workspace.root,
                    query=q,
                    owner="service",
                )
                stdout.write(_format_catalog_text(cat))
                continue
            if line == "/rotate" or line.startswith("/rotate "):
                note = rt.scrubber.scrub(line.removeprefix("/rotate").strip() or "manual agent hot-rotate")
                rt.db.enqueue_inbox(
                    priority=0,
                    source="cli",
                    event_type="hot_rotate",
                    payload=json.dumps({"note": note}, ensure_ascii=False),
                )
                stdout.writelines(f"{notice}\n" for notice in rt.process_p0_interrupts())
                continue
            if line.startswith("/allow-once "):
                h = line.split(None, 1)[1].strip().lower()
                if not h or len(h) < 12 or len(h) > 64 or any(c not in "0123456789abcdef" for c in h):
                    stderr.write("Error: Invalid approval_hash (expected 12..64 hex chars).\n")
                else:
                    rt.egress_gate.grant_once(h)
                    stdout.write(f"One-shot egress grant recorded for {h[:12]} (valid 300s).\n")
                continue
            try:
                turn = rt.handle_user_message(line, channel="cli")
            except KeyboardInterrupt:
                rt.mmu.heal_dangling_tool_calls()
                stdout.write("\n[Interrupted]\n")
                continue
            except (LLMError, ValueError) as exc:
                stderr.write(f"Error: {exc}\n")
                continue
            stdout.write(f"\n{turn.reply_text}\n{rt.mmu.format_telemetry_footer()}\n\n")


def _default_ui_port(cfg: KernelConfig) -> int:
    return cfg.node.listen_port()


def run_up_service(
    *,
    home: str | None,
    workspace: str | None,
    enable_ui: bool = False,
    ui_port: int | None = None,
    ui_origins: Sequence[str] = (),
    verbose: bool = False,
    profile: str | None = None,
    llm: LLMClient | None = None,
    stop_event: threading.Event | None = None,
    on_ready: Callable[[dict[str, Any]], None] | None = None,
    telegram_poller_factory: Callable[[TelegramConfig], Any] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Run a long-lived EVI-agent owner loop (owner='service') with Telegram, CLI IPC, and optional Core UI API."""
    resolved_home = resolve_evi_home(home, profile=profile if home is None else None)
    if enable_ui and not (resolved_home / "kernel.toml").is_file():
        inferred_profile = profile
        if inferred_profile is None and resolved_home == node_profile_home("work"):
            inferred_profile = "work"
        init_evi_home(resolved_home, profile=inferred_profile)

    stop = stop_event or threading.Event()
    install_signals = threading.current_thread() is threading.main_thread() and stop_event is None
    configure_logs = stop_event is None

    try:
        if configure_logs:
            operator.configure_service_logging(verbose=verbose, home=resolved_home)
        with (
            open_agent_runtime(
                resolved_home,
                workspace=workspace,
                llm=llm,
                owner="service",
                verbose=verbose,
            ) as bundle,
            ExitStack() as stack,
        ):
            rt = bundle.runtime
            if configure_logs:
                operator.configure_service_logging(verbose=verbose, home=rt.config.home, scrubber=rt.scrubber)

            # Reuse Core's stock Telegram poller and owner validation when enabled in kernel.toml.
            tg_cfg = rt.config.telegram
            poller: Any = None
            if tg_cfg.enabled:
                if rt.db.get_meta("telegram_owner") not in {None, str(tg_cfg.allowed_user_id)}:
                    raise ValueError("Telegram owner changed. Use a separate home.")
                resolve_secret_ref(tg_cfg.bot_token_ref)
                factory = telegram_poller_factory or TelegramPoller
                poller = factory(tg_cfg)

            tick: Callable[[], None] | None = None
            ready_info: dict[str, Any] = {
                "home": str(rt.config.home),
                "workspace": str(bundle.workspace.root),
                "epoch_id": rt.mmu.epoch_id,
                "telegram_enabled": tg_cfg.enabled,
                "ui_port": None,
                "ui_token_path": None,
            }
            if enable_ui:
                target_port = _default_ui_port(rt.config) if ui_port is None else ui_port
                # Keep stock UI safety: never enable interactive host terminal or external browser CDP here.
                bound_port, token_path, tick = stack.enter_context(
                    serve_ui(
                        rt,
                        port=target_port,
                        allowed_origins=tuple(ui_origins),
                    )
                )
                ready_info["ui_port"] = bound_port
                ready_info["ui_token_path"] = str(token_path)
                stdout.write(
                    f"EVI-agent UI API listening on http://127.0.0.1:{bound_port} "
                    f"(token file: {token_path})\n"
                )

            stdout.write(
                f"EVI-agent up (version={__version__}, epoch={rt.mmu.epoch_id}, "
                f"telegram={tg_cfg.enabled}, home={rt.config.home}, workspace={bundle.workspace.root})\n"
            )
            stdout.flush()
            if on_ready is not None:
                on_ready(ready_info)

            prev_term = None
            prev_hup = None
            if install_signals:
                prev_term = signal.signal(signal.SIGTERM, lambda *_: stop.set())
                if hasattr(signal, "SIGHUP"):
                    prev_hup = signal.signal(signal.SIGHUP, lambda *_: stop.set())
            retry_after = 0.0
            try:
                while not stop.is_set():
                    if tick is not None:
                        tick()
                    try:
                        if poller is not None and time.monotonic() >= retry_after:
                            poller.poll_once(rt)
                        else:
                            rt.pump()
                    except (LLMError, TelegramError) as exc:
                        stderr.write(f"Warning: {rt.scrubber.scrub(str(exc))}\n")
                        stderr.flush()
                        retry_after = time.monotonic() + 3.0
                        stop.wait(1.0)
                        continue
                    rows = rt.db.conn.execute(
                        "SELECT d.event_id, d.body FROM deliveries d "
                        "JOIN inbox_queue q ON q.id = d.event_id "
                        "WHERE d.target = 'cli' AND d.delivered_at IS NULL AND q.source != 'operator' "
                        "ORDER BY d.event_id LIMIT 32"
                    ).fetchall()
                    for row in rows:
                        stdout.write(f"{row['body']}\n")
                        stdout.flush()
                        with rt.db.conn:
                            rt.db.conn.execute(
                                "UPDATE deliveries SET delivered_at = ? WHERE event_id = ?",
                                (utc_now_iso(), row["event_id"]),
                            )
                    stop.wait(0.15)
            except KeyboardInterrupt:
                return 0
            finally:
                if install_signals and prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
                if install_signals and prev_hup is not None and hasattr(signal, "SIGHUP"):
                    signal.signal(signal.SIGHUP, prev_hup)
    finally:
        if configure_logs:
            operator.close_service_log_handlers()
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    node_profile: str | None = getattr(args, "node_profile", None)
    if getattr(args, "home", None) and node_profile:
        parser.error("Cannot combine --home with --personal/--work")
    try:
        if args.command == "launcher-env":
            return run_launcher_env_cli(
                workspace=args.workspace,
                bin_path=args.bin_path,
                python_path=args.python_path,
                unset=args.unset,
                stdout=out,
                stderr=err,
            )
        if args.command == "init":
            if args.profile and node_profile and args.profile != node_profile:
                parser.error("Cannot combine conflicting --profile with --personal/--work")
            return run_init_cli(
                home=args.home,
                workspace=args.workspace,
                profile=args.profile or node_profile,
                name=args.name,
                stdout=out,
            )
        if args.command == "tools":
            return run_tools_cli(
                home=args.home,
                workspace=args.workspace,
                query=args.query,
                owner=args.owner,
                as_json=args.as_json,
                profile=node_profile,
                stdout=out,
            )
        if args.command == "chat":
            return run_chat_cli(
                home=args.home,
                workspace=args.workspace,
                prompt_parts=args.prompt,
                verbose=args.verbose,
                profile=node_profile,
                stdout=out,
                stderr=err,
            )
        if args.command == "up":
            return run_up_service(
                home=args.home,
                workspace=args.workspace,
                enable_ui=args.ui,
                ui_port=args.ui_port,
                ui_origins=args.ui_origin,
                verbose=args.verbose,
                profile=node_profile,
                stdout=out,
                stderr=err,
            )
        parser.error(f"Unknown command: {args.command}")
    except (ValueError, FileNotFoundError, PermissionError, RuntimeBusyError, OSError) as exc:
        err.write(f"Error: {exc}\n")
        return 1
    except KeyboardInterrupt:
        return 130
