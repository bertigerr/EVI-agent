"""CLI launcher tests: init, offline tools catalog, chat, and long-lived up --ui over Core backend."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

from evi.model import LLMResponse, ToolCall

from evi_agent.cli import main, run_chat_cli, run_up_service
from evi_agent.native_cli import AUTH_UNVERIFIED_NOTE
from tests.helpers import ScriptedLLM, init_temp_env, make_tempdir, make_usage


class CLITests(unittest.TestCase):
    def test_workspace_setting_and_no_host_shell_alias(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            cfg = home / "kernel.toml"
            cfg.write_text(cfg.read_text().replace('bash_mode = "disabled"', 'bash_mode = "host_unsandboxed"'))
            out = io.StringIO()
            with patch.dict(os.environ, EVI_WORKSPACE=str(ws)):
                rc = main(["tools", "--home", str(home), "--query", "workspace_shell", "--json"], stdout=out)
            self.assertEqual(rc, 0)
            catalog = json.loads(out.getvalue())
            self.assertEqual(catalog["workspace"], str(ws))
            self.assertNotIn("workspace_shell", catalog["query_preview"]["would_reveal"])

    def test_init_and_offline_tools_listing(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home = base / "home"
            ws = base / "ws"

            out = io.StringIO()
            err = io.StringIO()
            rc = main(["init", "--home", str(home), "--workspace", str(ws)], stdout=out, stderr=err)
            self.assertEqual(rc, 0, err.getvalue())
            self.assertTrue((home / "kernel.toml").is_file())
            self.assertTrue(ws.is_dir())

            # Overlapping workspace must fail cleanly.
            err_overlap = io.StringIO()
            rc_bad = main(["init", "--home", str(home), "--workspace", str(home / "inside")], stdout=io.StringIO(), stderr=err_overlap)
            self.assertEqual(rc_bad, 1)
            self.assertIn("overlap", err_overlap.getvalue().lower())

            # Offline JSON tools catalog with query preview (no LLM, no lock).
            out_json = io.StringIO()
            rc_tools = main(
                ["tools", "--home", str(home), "--workspace", str(ws), "--query", "workspace edit", "--json"],
                stdout=out_json,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_tools, 0)
            cat = json.loads(out_json.getvalue())
            self.assertTrue(cat["initialized"])
            self.assertEqual(cat["always_on"], ["tool_search"])
            self.assertIn("workspace_edit", cat["query_preview"]["would_reveal"])
            self.assertNotIn("harnesses", cat)
            self.assertFalse(cat["native_cli"]["enabled"])
            self.assertEqual(cat["native_cli"]["auth_note"], AUTH_UNVERIFIED_NOTE)

            # Verify `python -m evi_agent` CLI entrypoint directly.
            env = {
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": f"{Path.cwd() / 'src'}:{Path.cwd().parent / 'EVI-core' / 'src'}",
            }
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "evi_agent", "tools", "--home", str(home), "--workspace", str(ws), "--json"],
                capture_output=True,
                text=True,
                env=env,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            sub_cat = json.loads(proc.stdout)
            self.assertEqual(sub_cat["always_on"], ["tool_search"])

    def test_chat_cli_single_turn_and_repl_with_scripted_llm(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "workspace create"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("c1", "workspace_create", {"path": "hello.txt", "content": "hi from cli\n"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="Created hello.txt.", tool_calls=(), usage=make_usage()),
            ])

            stdout = io.StringIO()
            stderr = io.StringIO()
            rc = run_chat_cli(
                home=str(home),
                workspace=str(ws),
                prompt_parts=["Create hello.txt"],
                llm=llm,
                stdin=io.StringIO(""),
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(rc, 0, stderr.getvalue())
            self.assertIn("Created hello.txt.", stdout.getvalue())
            self.assertEqual((ws / "hello.txt").read_text(encoding="utf-8"), "hi from cli\n")

            # Interactive REPL commands (/tools, /status, /quit) without calling LLM.
            repl_inputs = iter(["/tools workspace", "/status", "/quit"])
            repl_out = io.StringIO()
            rc_repl = run_chat_cli(
                home=str(home),
                workspace=str(ws),
                llm=ScriptedLLM([]),
                stdin=io.StringIO(""),
                stdout=repl_out,
                stderr=io.StringIO(),
                input_fn=lambda _prompt: next(repl_inputs),
            )
            self.assertEqual(rc_repl, 0)
            self.assertIn("tool_search", repl_out.getvalue())
            self.assertIn("epoch=", repl_out.getvalue())

    def test_up_service_with_optional_core_ui_loopback_api(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "workspace create"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("c1", "workspace_create", {"path": "from_ui.txt", "content": "ui turn\n"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="UI turn done.", tool_calls=(), usage=make_usage()),
            ])

            stop_ev = threading.Event()
            ready_ev = threading.Event()
            info: dict[str, Any] = {}
            out = io.StringIO()
            err = io.StringIO()

            def _on_ready(payload: dict[str, Any]) -> None:
                info.update(payload)
                ready_ev.set()

            thread = threading.Thread(
                target=run_up_service,
                kwargs={
                    "home": str(home),
                    "workspace": str(ws),
                    "enable_ui": True,
                    "ui_port": 0,
                    "llm": llm,
                    "stop_event": stop_ev,
                    "on_ready": _on_ready,
                    "stdout": out,
                    "stderr": err,
                },
                daemon=True,
            )
            thread.start()
            try:
                self.assertTrue(ready_ev.wait(timeout=10.0), f"Service failed to start: {err.getvalue()}")
                port = int(info["ui_port"])
                token_path = Path(str(info["ui_token_path"]))
                self.assertGreater(port, 0)
                self.assertTrue(token_path.is_file())
                token = token_path.read_text(encoding="utf-8").strip()

                # Unauthenticated GET must fail closed with 401.
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/state", timeout=5.0)
                self.assertEqual(ctx.exception.code, 401)

                # Authenticated GET /api/v1/state succeeds.
                req_state = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/v1/state",
                    headers={"Authorization": f"Bearer {token}"},
                )
                with urllib.request.urlopen(req_state, timeout=5.0) as resp:
                    self.assertEqual(resp.status, 200)
                    state = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(state["epoch_id"], 1)

                # Authenticated POST /api/v1/chat queues a turn processed by the live EVI-agent runtime.
                req_chat = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/v1/chat",
                    data=json.dumps({"text": "Create from_ui.txt"}).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req_chat, timeout=5.0) as resp:
                    self.assertEqual(resp.status, 202)

                # Poll until the workspace file is created by the queued turn.
                deadline = time.monotonic() + 10.0
                target = ws / "from_ui.txt"
                while time.monotonic() < deadline and not target.exists():
                    time.sleep(0.05)
                self.assertTrue(target.is_file(), "Queued UI chat turn did not execute workspace_create")
                self.assertEqual(target.read_text(encoding="utf-8"), "ui turn\n")
            finally:
                stop_ev.set()
                thread.join(timeout=10.0)
                self.assertFalse(thread.is_alive())
                if info.get("ui_token_path"):
                    self.assertFalse(Path(str(info["ui_token_path"])).exists())


if __name__ == "__main__":
    unittest.main()
