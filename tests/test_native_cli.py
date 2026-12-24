"""Offline tests for Step 2: opt-in host-trusted native CLI sessions, security guards, continuation, and cleanup."""

from __future__ import annotations

import json
import os
import stat
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from evi.decision import EgressDenied
from evi.model import LLMResponse, ToolCall
from evi.sandbox import SandboxViolationError

from evi_agent.harnesses import AUTH_UNVERIFIED_STATUS
from evi_agent.native_cli import (
    NativeProfileConfig,
    build_native_argv,
    build_native_env,
    load_native_config,
)
from evi_agent.runtime import open_agent_runtime
from tests.helpers import (
    ScriptedLLM,
    append_kernel_toml,
    create_workbench,
    init_temp_env,
    make_tempdir,
    make_usage,
)


def _tool_names(req) -> set[str]:
    return {t.name for t in req.tools}


def _write_agent_toml(home: Path, text: str, *, mode: int = 0o600) -> Path:
    p = home / "agent.toml"
    p.write_text(text.strip() + "\n", encoding="utf-8")
    os.chmod(p, mode)
    return p


def _create_fake_native_cli(
    path: Path,
    *,
    mode: str = "echo",
    emit_sid: str = "",
    stderr_text: str = "",
    sleep_sec: float = 0.0,
    exit_code: int = 0,
    record_file: Path | None = None,
) -> Path:
    """Create a local executable Python fixture simulating codex/claude/pi/omp/agy."""
    rec_expr = repr(str(record_file)) if record_file is not None else "None"
    body = (
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        f"sleep_sec = {sleep_sec!r}\n"
        "if sleep_sec:\n"
        "    time.sleep(sleep_sec)\n"
        "stdin_data = '' if sys.stdin.isatty() else sys.stdin.read()\n"
        f"rec_path = {rec_expr}\n"
        "if rec_path:\n"
        "    with open(rec_path, 'a', encoding='utf-8') as fh:\n"
        "        fh.write(json.dumps({\n"
        "            'argv': sys.argv[1:],\n"
        "            'cwd': os.getcwd(),\n"
        "            'stdin': stdin_data,\n"
        "            'env_keys': sorted(os.environ.keys()),\n"
        "            'home': os.environ.get('HOME', ''),\n"
        "        }) + '\\n')\n"
        f"stderr_text = {stderr_text!r}\n"
        "if stderr_text:\n"
        "    sys.stderr.write(stderr_text + '\\n')\n"
        "    sys.stderr.flush()\n"
        f"exit_code = {exit_code!r}\n"
        "if exit_code != 0:\n"
        "    sys.exit(exit_code)\n"
        f"mode = {mode!r}\n"
        f"emit_sid = {emit_sid!r}\n"
        "prompt = stdin_data if stdin_data else (sys.argv[-1] if len(sys.argv) > 1 else '')\n"
        "if mode == 'jsonl':\n"
        "    if emit_sid:\n"
        "        print(json.dumps({'type': 'thread.started', 'thread_id': emit_sid}), flush=True)\n"
        "    print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': f'JSONL_OK: {prompt[:120]}'}}), flush=True)\n"
        "elif mode == 'plain':\n"
        "    print(f'PLAIN_OK: {prompt[:120]}', flush=True)\n"
        "else:\n"
        "    payload = {'result': f'NATIVE_OK: {prompt[:120]}'}\n"
        "    if emit_sid:\n"
        "        payload['session_id'] = emit_sid\n"
        "    print(json.dumps(payload), flush=True)\n"
    )
    path.write_text(body, encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)
    return path


class NativeCLITests(unittest.TestCase):
    def test_example_config_parses_safely_and_includes_omp_neon_high(self) -> None:
        example = Path(__file__).resolve().parent.parent / "examples" / "agent.example.toml"
        with make_tempdir() as tmp:
            home = Path(tmp) / "home"
            home.mkdir(mode=0o700)
            target = home / "agent.toml"
            target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
            os.chmod(target, 0o600)

            cfg = load_native_config(home, strict=True)
            self.assertFalse(cfg.enabled)
            self.assertFalse(any(prof.enabled for prof in cfg.profiles.values()))
            self.assertIn("omp_neon_high", cfg.profiles)
            neon = cfg.profiles["omp_neon_high"]
            self.assertEqual(neon.cli, "omp")
            self.assertEqual(neon.model, "google-ai-ultra/gemini-4-neon")
            self.assertEqual(neon.reasoning_effort, "high")
            self.assertEqual(neon.access, "read_only")
            self.assertTrue(neon.trusted_account)

            argv, stdin_text = build_native_argv(
                neon,
                prompt="Review the module",
                target_dir=home.parent,
                access="read_only",
                timeout_sec=120,
                ephemeral=True,
            )
            self.assertIsNone(stdin_text)
            self.assertIn("--model", argv)
            self.assertEqual(argv[argv.index("--model") + 1], "google-ai-ultra/gemini-4-neon")
            self.assertIn("--thinking", argv)
            self.assertEqual(argv[argv.index("--thinking") + 1], "high")
            self.assertIn("--no-tools", argv)
            self.assertEqual(argv[argv.index("--tools") + 1], "read,grep,glob")

    def test_disabled_by_default_and_config_security_rejections(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)

            # Without agent.toml, native_cli_run is disabled and never revealed.
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "native cli omp"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("st", "native_cli_status", {}),
                        ToolCall("blocked", "native_cli_run", {"profile": "omp_neon_high", "prompt": "hi"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Native CLI is disabled.", tool_calls=(), usage=make_usage()),
            ])
            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                bundle.runtime.handle_user_message("Check native CLI")
                for req in llm.requests:
                    self.assertNotIn("native_cli_run", _tool_names(req))
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                status = json.loads(by_id["st"].output)
                self.assertFalse(status["enabled"])
                self.assertFalse(status["can_run_sync"])
                self.assertIn("NOT a sandbox", status["host_risk_note"])
                self.assertTrue(by_id["blocked"].is_error)
                self.assertEqual(by_id["blocked"].error_kind, "UnauthorizedTool")

            # World-writable agent.toml must be rejected.
            cfg_path = _write_agent_toml(home, "[native_cli]\nenabled = true\n", mode=0o666)
            with self.assertRaises(ValueError) as ctx:
                load_native_config(home, strict=True)
            self.assertIn("writable", str(ctx.exception))
            cfg_path.unlink()

            # Symlinked agent.toml must be rejected.
            real_toml = base / "other.toml"
            real_toml.write_text("[native_cli]\nenabled = true\n", encoding="utf-8")
            (home / "agent.toml").symlink_to(real_toml)
            with self.assertRaises(ValueError) as ctx_sym:
                load_native_config(home, strict=True)
            self.assertIn("symlink", str(ctx_sym.exception).lower())
            (home / "agent.toml").unlink()

            # Invalid pi provider without model rejected.
            _write_agent_toml(
                home,
                '[native_cli]\nenabled = true\n[native_cli.profiles.bad_pi]\ncli = "pi"\nenabled = true\nprovider = "openai"\n',
            )
            with self.assertRaises(ValueError):
                load_native_config(home, strict=True)

    def test_argv_construction_and_injection_prevention_for_all_five_clis(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            sdir = base / "sdir"
            sdir.mkdir()
            cases = [
                ("codex", "codex", "", "gpt-5.4", "high", True),
                ("claude_code", "claude", "", "opus", "high", False),
                ("pi", "pi", "openai", "gpt-5.4", "high", False),
                ("omp", "omp", "", "google-ai-ultra/gemini-4-neon", "high", False),
                ("agy", "agy", "", "gemini-2.5-pro", "high", False),
            ]
            for cli, exe, provider, model, effort, uses_stdin in cases:
                prof_ro = NativeProfileConfig(
                    name=f"{cli}_ro",
                    cli=cli,
                    enabled=True,
                    executable=exe,
                    provider=provider,
                    model=model,
                    reasoning_effort=effort,
                    access="read_only",
                )
                # Prompt starting with @file AND option -x must be neutralized!
                for tricky_prompt in ("@/etc/passwd read this", "  @.env leak", "--dangerously-skip-permissions hi"):
                    argv, stdin_text = build_native_argv(
                        prof_ro,
                        prompt=tricky_prompt,
                        target_dir=base,
                        access="read_only",
                        timeout_sec=30,
                        ephemeral=True,
                    )
                    if uses_stdin:
                        self.assertEqual(argv[-1], "-")
                        self.assertEqual(stdin_text, tricky_prompt)
                    else:
                        self.assertIsNone(stdin_text)
                        sep = argv.index("--print" if cli == "agy" else "--")
                        self.assertEqual(sep, len(argv) - 2)
                        self.assertFalse(argv[-1].lstrip().startswith(("@", "-")))
                        self.assertIn(tricky_prompt, argv[-1])

                # Read-only profile must reject edit mode.
                with self.assertRaises(SandboxViolationError):
                    build_native_argv(
                        prof_ro,
                        prompt="edit file",
                        target_dir=base,
                        access="edit",
                        timeout_sec=30,
                        ephemeral=False,
                        native_session_id="11111111-2222-4333-8444-555555555555",
                        session_dir=sdir,
                    )

                # Explicit edit profile allows scoped edit without bypass flags.
                prof_edit = NativeProfileConfig(
                    name=f"{cli}_edit",
                    cli=cli,
                    enabled=True,
                    executable=exe,
                    provider=provider,
                    model=model,
                    reasoning_effort=effort,
                    access="edit",
                )
                argv_edit, _ = build_native_argv(
                    prof_edit,
                    prompt="refactor module",
                    target_dir=base,
                    access="edit",
                    timeout_sec=30,
                    ephemeral=False,
                    native_session_id="11111111-2222-4333-8444-555555555555",
                    session_dir=sdir,
                )
                for forbidden in (
                    "--dangerously-skip-permissions",
                    "--dangerously-bypass-approvals-and-sandbox",
                    "--auto-approve",
                    "--continue",
                    "--last",
                    "bypassPermissions",
                    "danger-full-access",
                ):
                    self.assertNotIn(forbidden, argv_edit)

    def test_core_mount_protections_and_target_trust_boundaries(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            wb_bwrap = create_workbench(base, wb_id="boxed", sandbox="bwrap", mount_in_home=home)
            wb_local_untrusted = create_workbench(base, wb_id="loc_no", sandbox="local", mount_in_home=home)
            wb_local_trusted = create_workbench(base, wb_id="loc_yes", sandbox="local", mount_in_home=home)
            symlink_target = base / "sym_target"
            symlink_target.symlink_to(ws)

            # Opt ONLY loc_yes into Core's security.trusted_local_workers.
            cfg_path = home / "kernel.toml"
            cfg_path.write_text(
                cfg_path.read_text(encoding="utf-8").replace(
                    'bash_mode = "disabled"',
                    'bash_mode = "disabled"\ntrusted_local_workers = ["loc_yes"]',
                ),
                encoding="utf-8",
            )
            fake_omp = _create_fake_native_cli(base / "fake_omp.py")
            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true
allow_workspace = true

[native_cli.targets]
boxed_t = "{wb_bwrap}"
loc_no_t = "{wb_local_untrusted}"
loc_yes_t = "{wb_local_trusted}"
sym_t = "{symlink_target}"
home_t = "{home}"

[native_cli.profiles.omp_test]
cli = "omp"
enabled = true
executable = "{fake_omp}"
model = "google-ai-ultra/gemini-4-neon"
reasoning_effort = "high"
access = "read_only"
targets = ["workspace", "boxed_t", "loc_no_t", "loc_yes_t", "sym_t", "home_t"]
""",
            )

            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle:
                rt = bundle.runtime
                mgr = bundle.native_sessions
                status = mgr.inspect_status(rt.config, owner=rt.owner)
                prof_row = status["profiles"][0]
                self.assertEqual(prof_row["auth_status"], AUTH_UNVERIFIED_STATUS)
                self.assertIn("workspace", prof_row["valid_targets"])
                self.assertIn("loc_yes_t", prof_row["valid_targets"])
                # Core bwrap mount MUST NEVER gain host trust!
                self.assertNotIn("boxed_t", prof_row["valid_targets"])
                self.assertIn("bwrap", prof_row["rejected_targets"]["boxed_t"])
                # Untrusted local mount MUST be rejected!
                self.assertNotIn("loc_no_t", prof_row["valid_targets"])
                self.assertIn("trusted_local_workers", prof_row["rejected_targets"]["loc_no_t"])
                # Symlink and EVI_HOME overlap MUST be rejected!
                self.assertIn("sym_t", prof_row["rejected_targets"])
                self.assertIn("home_t", prof_row["rejected_targets"])

                # Arbitrary model path MUST be rejected.
                with self.assertRaises(SandboxViolationError):
                    mgr.run_session(rt, profile_name="omp_test", prompt="hi", target_name=str(base))

                # Explicitly trusted local mount succeeds.
                res = mgr.run_session(rt, profile_name="omp_test", prompt="inspect", target_name="loc_yes_t")
                self.assertEqual(res["status"], "completed")
                self.assertIn("NATIVE_OK", res["output"])
                (wb_local_trusted / ".creds").mkdir(mode=0o700)
                with self.assertRaises(SandboxViolationError):
                    mgr.run_session(rt, profile_name="omp_test", prompt="inspect", target_name="loc_yes_t")

    def test_minimal_env_strips_secrets_and_gates_provider_home(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            fake_user_home = base / "provider_home"
            fake_user_home.mkdir(mode=0o700)
            scratch = base / "scratch"
            scratch.mkdir(mode=0o700)
            record = base / "env_record.jsonl"
            fake_omp = _create_fake_native_cli(base / "fake_omp.py", record_file=record)

            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.untrusted_acct]
cli = "omp"
enabled = true
executable = "{fake_omp}"
trusted_account = false
targets = ["workspace"]

[native_cli.profiles.trusted_acct]
cli = "omp"
enabled = true
executable = "{fake_omp}"
trusted_account = true
provider_home = "{fake_user_home}"
targets = ["workspace"]
""",
            )
            dirty_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "LANG": "C.UTF-8",
                "OPENAI_API_KEY": "sk-secret-openai-999999999",
                "ANTHROPIC_API_KEY": "sk-ant-secret-999999999",
                "EVI_ROOT_API_KEY": "evi-secret-key-999999999",
                "GITHUB_TOKEN": "ghp_secret_token_999999999",
                "MY_CUSTOM_AUTH_COOKIE": "cookie-secret-999",
            }
            with (
                patch.dict(os.environ, dirty_env, clear=True),
                open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle,
            ):
                kcfg = bundle.runtime.config
                ncfg = load_native_config(home, strict=True)

                env_scratch = build_native_env(
                    ncfg.profiles["untrusted_acct"],
                    scratch_home=scratch,
                    evi_home=home,
                    workspace_root=ws,
                    kernel_config=kcfg,
                    environ=dirty_env,
                )
                self.assertEqual(env_scratch["HOME"], str(scratch))
                for leaked in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "EVI_ROOT_API_KEY", "GITHUB_TOKEN", "MY_CUSTOM_AUTH_COOKIE"):
                    self.assertNotIn(leaked, env_scratch)

                env_trusted = build_native_env(
                    ncfg.profiles["trusted_acct"],
                    scratch_home=scratch,
                    evi_home=home,
                    workspace_root=ws,
                    kernel_config=kcfg,
                    environ=dirty_env,
                )
                self.assertEqual(env_trusted["HOME"], str(fake_user_home.resolve()))
                for leaked in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "EVI_ROOT_API_KEY", "GITHUB_TOKEN", "MY_CUSTOM_AUTH_COOKIE"):
                    self.assertNotIn(leaked, env_trusted)

                # End-to-end execution confirms child process sees zero secret env vars.
                r1 = bundle.native_sessions.run_session(bundle.runtime, profile_name="trusted_acct", prompt="hello")
                self.assertEqual(r1["status"], "completed")
                rec = json.loads(record.read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual(rec["home"], str(fake_user_home.resolve()))
                for leaked in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "EVI_ROOT_API_KEY", "GITHUB_TOKEN", "MY_CUSTOM_AUTH_COOKIE"):
                    self.assertNotIn(leaked, rec["env_keys"])

    def test_sync_continuation_binding_and_honest_limitations(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            rec_omp = base / "rec_omp.jsonl"
            rec_codex = base / "rec_codex.jsonl"
            rec_agy = base / "rec_agy.jsonl"
            fake_omp = _create_fake_native_cli(base / "fake_omp.py", mode="echo", record_file=rec_omp)
            fake_codex = _create_fake_native_cli(base / "fake_codex.py", mode="jsonl", emit_sid="thread_abc12345", record_file=rec_codex)
            fake_agy_nosid = _create_fake_native_cli(base / "fake_agy.py", mode="plain", emit_sid="", record_file=rec_agy)

            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.omp_neon_high]
cli = "omp"
enabled = true
executable = "{fake_omp}"
model = "google-ai-ultra/gemini-4-neon"
reasoning_effort = "high"
access = "read_only"
targets = ["workspace"]

[native_cli.profiles.codex_ro]
cli = "codex"
enabled = true
executable = "{fake_codex}"
model = "gpt-5.4"
reasoning_effort = "high"
access = "read_only"
targets = ["workspace"]

[native_cli.profiles.agy_ro]
cli = "agy"
enabled = true
executable = "{fake_agy_nosid}"
model = "gemini-2.5-pro"
reasoning_effort = "high"
access = "read_only"
targets = ["workspace"]
""",
            )
            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle:
                mgr = bundle.native_sessions
                rt = bundle.runtime

                # 1. OMP Neon high creates EVI-owned session dir + UUID and continues reliably.
                r1 = mgr.run_session(rt, profile_name="omp_neon_high", prompt="First question")
                self.assertEqual(r1["status"], "completed")
                self.assertTrue(r1["resumable"])
                h_omp = r1["session_handle"]

                r2 = mgr.continue_session(rt, session_handle=h_omp, prompt="Follow-up question")
                self.assertEqual(r2["status"], "completed")
                self.assertTrue(r2["continued"])
                self.assertEqual(r2["turns"], 2)

                omp_calls = [json.loads(line) for line in rec_omp.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(omp_calls), 2)
                # Both turns used the exact same EVI-owned --session-id and --session-dir.
                sid1 = omp_calls[0]["argv"][omp_calls[0]["argv"].index("--session-id") + 1]
                sid2 = omp_calls[1]["argv"][omp_calls[1]["argv"].index("--session-id") + 1]
                self.assertEqual(sid1, sid2)
                self.assertIn("--model", omp_calls[0]["argv"])
                self.assertEqual(omp_calls[0]["argv"][omp_calls[0]["argv"].index("--model") + 1], "google-ai-ultra/gemini-4-neon")
                self.assertEqual(omp_calls[0]["argv"][omp_calls[0]["argv"].index("--thinking") + 1], "high")
                # Follow-up did NOT replay old prompt text!
                self.assertNotIn("First question", omp_calls[1]["argv"][-1])

                # Handle bound strictly to profile + target: mismatch MUST fail!
                with self.assertRaises(SandboxViolationError):
                    mgr.continue_session(rt, session_handle=h_omp, prompt="wrong profile", profile_name="codex_ro")
                with self.assertRaises(ValueError):
                    mgr.continue_session(rt, session_handle="latest", prompt="nope")
                with self.assertRaises(ValueError):
                    mgr.continue_session(rt, session_handle="nsess_doesnotexist", prompt="nope")

                # 2. Codex captures thread_id from JSONL and resumes via `codex exec resume <id> -` (no --last!).
                c1 = mgr.run_session(rt, profile_name="codex_ro", prompt="Audit file")
                self.assertTrue(c1["resumable"])
                c2 = mgr.continue_session(rt, session_handle=c1["session_handle"], prompt="Check edge case")
                self.assertEqual(c2["status"], "completed")
                codex_calls = [json.loads(line) for line in rec_codex.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(codex_calls[1]["argv"][:2], ["exec", "resume"])
                self.assertIn("thread_abc12345", codex_calls[1]["argv"])
                self.assertEqual(codex_calls[0]["home"], codex_calls[1]["home"])
                self.assertIn("sandbox_mode=read-only", codex_calls[1]["argv"])
                self.assertNotIn("--last", codex_calls[1]["argv"])
                self.assertNotIn("--sandbox", codex_calls[1]["argv"])

                # 3. agy without emitted conversation_id reports limitation honestly and refuses continuation!
                a1 = mgr.run_session(rt, profile_name="agy_ro", prompt="Initial check")
                self.assertEqual(a1["status"], "completed")
                self.assertFalse(a1["resumable"])
                self.assertIn("continuation is unavailable", a1["continuation_note"])
                with self.assertRaises(ValueError) as ctx:
                    mgr.continue_session(rt, session_handle=a1["session_handle"], prompt="Continue anyway")
                self.assertIn("not resumable", str(ctx.exception))

    def test_async_bounded_jobs_cancel_timeout_close_cleanup_and_oneshot_rejection(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            fake_slow = _create_fake_native_cli(base / "fake_slow.py", sleep_sec=15.0)
            fake_err = _create_fake_native_cli(
                base / "fake_err.py",
                exit_code=2,
                stderr_text="crash with ghp_SecretLeakTokenValue1234567890",
            )
            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true
max_concurrent_jobs = 1
default_timeout_sec = 10
max_timeout_sec = 30

[native_cli.profiles.slow_omp]
cli = "omp"
enabled = true
executable = "{fake_slow}"
targets = ["workspace"]

[native_cli.profiles.err_omp]
cli = "omp"
enabled = true
executable = "{fake_err}"
targets = ["workspace"]
""",
            )

            # 1. One-shot cli:chat rejects async_run=True!
            with (
                open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="cli:chat") as oneshot,
                self.assertRaises(SandboxViolationError),
            ):
                oneshot.native_sessions.run_session(
                    oneshot.runtime, profile_name="slow_omp", prompt="bg", async_run=True
                )

            # 2. Long-lived runtime: bounded concurrency, cancel, timeout, secret error scrubbing, and close cleanup!
            with patch.dict(os.environ, {"FAKE_SECRET_KEY": "ghp_SecretLeakTokenValue1234567890"}):
                with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle:
                    mgr = bundle.native_sessions
                    rt = bundle.runtime

                    # Error output must be scrubbed!
                    err_res = mgr.run_session(rt, profile_name="err_omp", prompt="trigger error")
                    self.assertEqual(err_res["status"], "failed")
                    self.assertNotIn("ghp_SecretLeakTokenValue1234567890", err_res["error"])
                    self.assertIn("***REDACTED***", err_res["error"])

                    # Sync timeout terminates process group cleanly.
                    t0 = time.monotonic()
                    to_res = mgr.run_session(rt, profile_name="slow_omp", prompt="hang", timeout_sec=1)
                    self.assertEqual(to_res["status"], "timed_out")
                    self.assertLess(time.monotonic() - t0, 6.0)

                    # Async bounded job + concurrency cap + cancel.
                    j1 = mgr.run_session(rt, profile_name="slow_omp", prompt="job1", async_run=True)
                    self.assertEqual(j1["state"], "RUNNING")
                    with self.assertRaises(ValueError) as cap_ctx:
                        mgr.run_session(rt, profile_name="slow_omp", prompt="job2", async_run=True)
                    self.assertIn("Maximum concurrent", str(cap_ctx.exception))

                    st = mgr.control_job("status", job_id=j1["job_id"])
                    self.assertEqual(st["state"], "RUNNING")
                    cancelled = mgr.control_job("cancel", job_id=j1["job_id"])
                    self.assertEqual(cancelled["state"], "CANCELLED")
                    self.assertTrue(mgr.wait_job(j1["job_id"], timeout=5.0))

                    # Start another slow job and verify bundle.close() terminates it and cleans scratch dirs.
                    j3 = mgr.run_session(rt, profile_name="slow_omp", prompt="job3", async_run=True)
                    self.assertEqual(j3["state"], "RUNNING")
                # Exiting `with` called bundle.close() -> shutdown().
                self.assertEqual(list((home / "runtime").glob("native-home-*")), [])

    def test_egress_guard_and_brief_path_rejection_on_native_cli_tools(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            marker = base / "should_not_run.txt"
            fake_omp = _create_fake_native_cli(base / "fake_omp.py", record_file=marker)
            append_kernel_toml(home, '[decision]\nmode = "b0"\nrecipient_tier = "public_cloud"\n')
            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.omp_neon_high]
cli = "omp"
enabled = true
executable = "{fake_omp}"
model = "google-ai-ultra/gemini-4-neon"
reasoning_effort = "high"
targets = ["workspace"]
""",
            )
            fake_ghp = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "native_cli_run omp"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "bad_ref",
                            "native_cli_run",
                            {"profile": "omp_neon_high", "prompt": "hi", "brief_path": "secret.txt"},
                        ),
                        ToolCall(
                            "leak",
                            "native_cli_run",
                            {"profile": "omp_neon_high", "prompt": f"Use {fake_ghp}"},
                        ),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Blocked.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                with self.assertRaises(EgressDenied):
                    bundle.runtime.handle_user_message("Run native cli")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertTrue(by_id["bad_ref"].is_error)
                self.assertIn("brief_path", by_id["bad_ref"].output)
                self.assertTrue(by_id["leak"].is_error)
                self.assertEqual(by_id["leak"].error_kind, "EgressDenied")
                self.assertFalse(marker.exists())

    def test_end_to_end_tool_search_async_ctl_and_continue_for_claude_and_pi(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            rec_claude = base / "rec_claude.jsonl"
            rec_pi = base / "rec_pi.jsonl"
            fake_claude = _create_fake_native_cli(base / "fake_claude.py", record_file=rec_claude)
            fake_pi = _create_fake_native_cli(base / "fake_pi.py", record_file=rec_pi)

            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.claude_ro]
cli = "claude_code"
enabled = true
executable = "{fake_claude}"
model = "opus"
reasoning_effort = "high"
access = "read_only"
targets = ["workspace"]

[native_cli.profiles.pi_ro]
cli = "pi"
enabled = true
executable = "{fake_pi}"
provider = "openai"
model = "gpt-5.4"
reasoning_effort = "high"
access = "read_only"
targets = ["workspace"]
""",
            )

            holder: dict[str, str] = {}
            bundle_box: list = []

            def _step_ctl(req) -> LLMResponse:
                for msg in reversed(req.messages):
                    if msg.role == "tool":
                        for tr in msg.tool_results:
                            if tr.call_id == "run_claude_async" and not tr.is_error:
                                data = json.loads(tr.output)
                                holder["job_id"] = data["job_id"]
                                holder["claude_handle"] = data["session_handle"]
                            if tr.call_id == "run_pi_sync" and not tr.is_error:
                                holder["pi_handle"] = json.loads(tr.output)["session_handle"]
                self.assertTrue(bundle_box[0].native_sessions.wait_job(holder["job_id"], timeout=5.0))
                return LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("ctl_res", "native_cli_ctl", {"action": "result", "job_id": holder["job_id"]}),
                        ToolCall(
                            "cont_claude",
                            "native_cli_continue",
                            {"session_handle": holder["claude_handle"], "prompt": "Claude follow-up"},
                        ),
                        ToolCall(
                            "cont_pi",
                            "native_cli_continue",
                            {"session_handle": holder["pi_handle"], "prompt": "Pi follow-up"},
                        ),
                    ),
                    usage=make_usage(),
                )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("s1", "tool_search", {"query": "native_cli_run native_cli_continue native_cli_ctl"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "run_claude_async",
                            "native_cli_run",
                            {"profile": "claude_ro", "prompt": "Review architecture", "async_run": True},
                        ),
                        ToolCall(
                            "run_pi_sync",
                            "native_cli_run",
                            {"profile": "pi_ro", "prompt": "Check tests", "async_run": False},
                        ),
                    ),
                    usage=make_usage(),
                ),
                _step_ctl,
                LLMResponse(text="Both sessions continued cleanly.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                bundle_box.append(bundle)
                turn = bundle.runtime.handle_user_message("Run and continue claude and pi")
                self.assertEqual(turn.reply_text, "Both sessions continued cleanly.")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                ctl_data = json.loads(by_id["ctl_res"].output)
                self.assertEqual(ctl_data["state"], "DONE")
                self.assertTrue(ctl_data["resumable"])
                self.assertIn("NATIVE_OK", ctl_data["output"])

                self.assertFalse(by_id["cont_claude"].is_error)
                self.assertFalse(by_id["cont_pi"].is_error)

                # Verify claude used --session-id then --resume with the same EVI UUID.
                c_calls = [json.loads(line) for line in rec_claude.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(c_calls), 2)
                c_uuid = c_calls[0]["argv"][c_calls[0]["argv"].index("--session-id") + 1]
                self.assertEqual(c_calls[1]["argv"][c_calls[1]["argv"].index("--resume") + 1], c_uuid)

                # Verify pi used identical EVI-owned --session-dir and --session-id across turns.
                p_calls = [json.loads(line) for line in rec_pi.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(p_calls), 2)
                self.assertEqual(
                    p_calls[0]["argv"][p_calls[0]["argv"].index("--session-id") + 1],
                    p_calls[1]["argv"][p_calls[1]["argv"].index("--session-id") + 1],
                )
                self.assertEqual(
                    p_calls[0]["argv"][p_calls[0]["argv"].index("--session-dir") + 1],
                    p_calls[1]["argv"][p_calls[1]["argv"].index("--session-dir") + 1],
                )

    def test_agy_plan_mode_omits_disable_slash_commands_and_clean_stderr_goes_to_warnings(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            prof_agy = NativeProfileConfig(
                name="agy_ro",
                cli="agy",
                enabled=True,
                executable="agy",
                model="gemini-4-carbon-medium",
                access="read_only",
            )
            argv, stdin_text = build_native_argv(
                prof_agy,
                prompt="/help inspect file",
                target_dir=ws,
                access="read_only",
                timeout_sec=30,
                ephemeral=True,
            )
            self.assertIsNone(stdin_text)
            self.assertNotIn("--disable-slash-commands", argv)
            self.assertIn("--mode", argv)
            self.assertEqual(argv[argv.index("--mode") + 1], "plan")
            prompt_arg = argv[argv.index("--print") + 1]
            self.assertFalse(prompt_arg.lstrip().startswith(("/", "@", "-")))
            self.assertIn("built-in file read/search tools only", prompt_arg)

            # Clean exit_code=0 with progress stderr must keep error="" and scrub into warnings.
            fake_ok_stderr = _create_fake_native_cli(
                base / "fake_ok_stderr.py",
                mode="echo",
                stderr_text="Working... token ghp_ShouldBeScrubbedFromWarnings1234",
            )
            fake_agy_denied = base / "fake_agy_denied.py"
            fake_agy_denied.write_text(
                f"#!{sys.executable}\n"
                "import json\n"
                "print(json.dumps({'conversation_id':'conv_1234','status':'SUCCESS','response':'',"
                "'denied_actions':[{'action':'command','display_name':'Bash'}]}))\n",
                encoding="utf-8",
            )
            os.chmod(fake_agy_denied, stat.S_IRWXU)
            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.omp_warn]
cli = "omp"
enabled = true
executable = "{fake_ok_stderr}"
access = "read_only"

[native_cli.profiles.agy_denied]
cli = "agy"
enabled = true
executable = "{fake_agy_denied}"
access = "read_only"
""",
            )
            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle:
                res_ok = bundle.native_sessions.run_session(bundle.runtime, profile_name="omp_warn", prompt="hi")
                self.assertEqual(res_ok["status"], "completed")
                self.assertEqual(res_ok["error"], "")
                self.assertIn("Working...", res_ok["warnings"])
                self.assertNotIn("ghp_ShouldBeScrubbedFromWarnings1234", res_ok["warnings"])
                self.assertIn("***REDACTED***", res_ok["warnings"])

                res_denied = bundle.native_sessions.run_session(bundle.runtime, profile_name="agy_denied", prompt="hi")
                self.assertEqual(res_denied["status"], "failed")
                self.assertIn("Bash", res_denied["error"])

    def test_ui_security_hooks_toggle_and_reset_agent_toml(self) -> None:
        import urllib.error
        import urllib.request

        from evi_adapters.ui_http import serve_ui

        def _req(port: int, tok: str, method: str, path: str, body: dict[str, object] | None = None) -> tuple[int, dict[str, object]]:
            raw = json.dumps(body).encode("utf-8") if body is not None else None
            headers = {"Authorization": f"Bearer {tok}"}
            if raw is not None:
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=raw, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return int(resp.status), json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return int(exc.code), json.loads(exc.read().decode("utf-8"))

        with make_tempdir() as td:
            home, ws = init_temp_env(Path(td))
            with (
                open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle,
                serve_ui(bundle.runtime, port=0) as (port, tok_path, _tick),
            ):
                tok = tok_path.read_text(encoding="utf-8").strip()

                code, sec = _req(port, tok, "GET", "/api/v1/security")
                self.assertEqual(code, 200)
                self.assertIsInstance(sec["agent"], dict)
                self.assertFalse(sec["agent"]["native_cli"]["configured"])

                # Initialize agent.toml from template (disabled by default, no confirm needed)
                code, sec = _req(port, tok, "POST", "/api/v1/security", {"agent": {"init_example": True}})
                self.assertEqual(code, 200)
                self.assertTrue(sec["agent"]["native_cli"]["configured"])
                self.assertFalse(sec["agent"]["native_cli"]["enabled"])

                # Enabling native_cli + edit access without confirm_relax -> 400
                code, err = _req(
                    port,
                    tok,
                    "POST",
                    "/api/v1/security",
                    {
                        "agent": {
                            "native_cli_enabled": True,
                            "profiles": {"omp_neon_high": {"enabled": True, "access": "edit"}},
                        }
                    },
                )
                self.assertEqual(code, 400)
                self.assertEqual(err["error"], "confirmation_required")

                # With confirm_relax=true -> 200, edit access active and counted as high-risk guard
                code, sec = _req(
                    port,
                    tok,
                    "POST",
                    "/api/v1/security",
                    {
                        "confirm_relax": True,
                        "agent": {
                            "native_cli_enabled": True,
                            "profiles": {"omp_neon_high": {"enabled": True, "access": "edit"}},
                        },
                    },
                )
                self.assertEqual(code, 200)
                self.assertTrue(sec["agent"]["native_cli"]["enabled"])
                omp = next(p for p in sec["agent"]["native_cli"]["profiles"] if p["name"] == "omp_neon_high")
                self.assertTrue(omp["enabled"])
                self.assertEqual(omp["access"], "edit")
                self.assertGreaterEqual(sec["high_risk_guards_count"], 1)

                # Reset to safe defaults disables native_cli and restores read_only
                code, reset_res = _req(port, tok, "POST", "/api/v1/security/reset", {})
                self.assertEqual(code, 200)
                self.assertFalse(reset_res["agent"]["native_cli"]["enabled"])
                omp2 = next(p for p in reset_res["agent"]["native_cli"]["profiles"] if p["name"] == "omp_neon_high")
                self.assertFalse(omp2["enabled"])
                self.assertEqual(omp2["access"], "read_only")


if __name__ == "__main__":
    unittest.main()
