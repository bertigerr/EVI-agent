"""Independent CLI launcher for EVI-agent (`evi-agent` / `python -m evi_agent`)."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from typing import Any, TextIO

from evi.config import KernelConfig, init_evi_home, resolve_evi_home
from evi.daemon import RuntimeBusyError
from evi.db import utc_now_iso
from evi.model import LLMClient, LLMError
from evi_adapters import operator
from evi_adapters.ui_http import DEFAULT_UI_PORT, serve_ui

from evi_agent import __version__
from evi_agent.runtime import offline_tool_catalog, open_agent_runtime
from evi_agent.workspace import resolve_workspace


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--home", default=None, help="Explicit EVI_HOME directory (defaults to Core's resolution).")
    p.add_argument(
        "--workspace",
        default=None,
        help="Dedicated standalone workspace directory (defaults to EVI_WORKSPACE or ~/evi; must not overlap EVI_HOME).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evi-agent",
        description="Single persistent EVI agent with progressive tool disclosure, scoped workspace, and opt-in CLI harnesses.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize an EVI_HOME node and separate agent workspace.")
    _add_common_flags(p_init)
    p_init.add_argument("--profile", choices=("personal", "work"), default=None, help="Optional Core node profile.")
    p_init.add_argument("--name", default=None, help="Optional human-readable node name.")

    p_tools = sub.add_parser("tools", help="Inspect always-on, deferred, skill, and harness tools offline (no LLM).")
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
        help="Run a long-lived single-owner agent supervisor (supports harness sessions and optional EVI UI API).",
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

    return parser


def _format_catalog_text(cat: dict[str, Any]) -> str:
    lines: list[str] = [
        f"EVI-agent {__version__}",
        f"EVI_HOME:   {cat['home']} ({'initialized' if cat['initialized'] else 'not initialized'})",
        f"Workspace:  {cat['workspace']} ({'exists' if cat['workspace_exists'] else 'will be created on run'})",
        f"Owner mode: {cat['owner_mode']}",
        f"bwrap:      {'available' if cat['bwrap']['available'] else 'unavailable'} ({cat['bwrap']['detail']})",
        "",
        "Always-on agent extension:",
        "  - tool_search(query, limit?) -> progressively reveals matching permitted tools for the current turn",
        "",
        "Deferred native tools (hidden until matched by tool_search):",
    ]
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
    ws_root = resolve_workspace(ws_preview, evi_home=report.home, create=True)
    stdout.write(f"Initialized EVI_HOME:  {report.home}\n")
    stdout.write(f"Initialized workspace: {ws_root}\n")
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
    stdout: TextIO = sys.stdout,
) -> int:
    cat = offline_tool_catalog(home, workspace=workspace, query=query, owner=owner)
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
    llm: LLMClient | None = None,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    prompt_arg = " ".join(p for p in prompt_parts if p).strip()
    is_interactive = input_fn is not None or stdin.isatty()
    piped_text = "" if (is_interactive or input_fn is not None) else stdin.read().strip()
    combined = "\n\n".join(p for p in (prompt_arg, piped_text) if p).strip()
    single_turn = bool(prompt_arg or piped_text or not is_interactive)

    owner = "cli:chat" if single_turn else "agent:repl"
    try:
        bundle_ctx = open_agent_runtime(
            home,
            workspace=workspace,
            llm=llm,
            owner=owner,
            verbose=verbose,
        )
    except RuntimeBusyError:
        cfg = KernelConfig.load(home)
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
    listen = cfg.node.listen.strip()
    if ":" in listen:
        raw_port = listen.rsplit(":", 1)[1]
        if raw_port.isdigit():
            port = int(raw_port)
            if 0 <= port <= 65535:
                return port
    return DEFAULT_UI_PORT


def run_up_service(
    *,
    home: str | None,
    workspace: str | None,
    enable_ui: bool = False,
    ui_port: int | None = None,
    ui_origins: Sequence[str] = (),
    verbose: bool = False,
    llm: LLMClient | None = None,
    stop_event: threading.Event | None = None,
    on_ready: Callable[[dict[str, Any]], None] | None = None,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    """Run a long-lived EVI-agent owner loop (owner='service') with optional Core UI API."""
    stop = stop_event or threading.Event()
    install_signals = threading.current_thread() is threading.main_thread() and stop_event is None

    with (
        open_agent_runtime(
            home,
            workspace=workspace,
            llm=llm,
            owner="service",
            verbose=verbose,
        ) as bundle,
        ExitStack() as stack,
    ):
        rt = bundle.runtime
        tick: Callable[[], None] | None = None
        ready_info: dict[str, Any] = {
            "home": str(rt.config.home),
            "workspace": str(bundle.workspace.root),
            "epoch_id": rt.mmu.epoch_id,
            "ui_port": None,
            "ui_token_path": None,
        }
        if enable_ui:
            target_port = _default_ui_port(rt.config) if ui_port is None else ui_port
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
            f"home={rt.config.home}, workspace={bundle.workspace.root})\n"
        )
        stdout.flush()
        if on_ready is not None:
            on_ready(ready_info)

        prev_term = None
        if install_signals:
            prev_term = signal.signal(signal.SIGTERM, lambda *_: stop.set())
        try:
            while not stop.is_set():
                if tick is not None:
                    tick()
                try:
                    rt.pump()
                except LLMError as exc:
                    stderr.write(f"Warning: {rt.scrubber.scrub(str(exc))}\n")
                    stderr.flush()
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
    try:
        if args.command == "init":
            return run_init_cli(
                home=args.home,
                workspace=args.workspace,
                profile=args.profile,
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
                stdout=out,
            )
        if args.command == "chat":
            return run_chat_cli(
                home=args.home,
                workspace=args.workspace,
                prompt_parts=args.prompt,
                verbose=args.verbose,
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
                stdout=out,
                stderr=err,
            )
        parser.error(f"Unknown command: {args.command}")
    except (ValueError, FileNotFoundError, PermissionError, RuntimeBusyError, OSError) as exc:
        err.write(f"Error: {exc}\n")
        return 1
    except KeyboardInterrupt:
        return 130
