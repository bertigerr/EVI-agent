"""Tests for Step 1: standard evi-app launcher integration, Telegram polling/owner checks, CLI IPC, and UI safety."""

from __future__ import annotations

import io
import json
import os
import stat
import threading
import time
import tomllib
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

from evi.config import KernelConfig
from evi.db import KernelDB
from evi.model import LLMResponse
from evi_adapters import operator

from evi_agent.cli import build_parser, main, run_chat_cli, run_up_service
from tests.helpers import ScriptedLLM, init_temp_env, make_tempdir, make_usage


def _launcher_is_evi_cmd(parts: list[str]) -> bool:
    """Mirror the stock launcher process matcher to verify process recognition."""
    joined = " ".join(parts)
    if "evi-app" in joined or "evi_adapters" in joined:
        return True
    if parts and "evi-core" in parts[0]:
        return True
    if any(Path(p).name in {"evi", "evi-app"} for p in parts[:2]):
        return True
    return "serve.py" in joined and ("evi" in joined or "EVI-ui" in joined)


class _FakeTelegramPoller:
    """Offline stand-in for Core's TelegramPoller verifying poll_once is invoked by run_up_service."""

    def __init__(self, cfg: Any) -> None:
        self.cfg = cfg
        self.calls = 0

    def poll_once(self, rt: Any) -> None:
        self.calls += 1
        rt.pump()


class LauncherIntegrationTests(unittest.TestCase):
    def test_pyproject_entrypoint_and_launcher_process_recognition(self) -> None:
        pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = pyproject["project"]["scripts"]
        self.assertEqual(scripts["evi-agent"], "evi_agent.cli:main")
        self.assertEqual(scripts["evi-app-agent"], "evi_agent.cli:main")

        # Verify the launcher's process matcher recognizes evi-app-agent invocations.
        self.assertTrue(_launcher_is_evi_cmd(["/tmp/venv/bin/python", "/tmp/venv/bin/evi-app-agent", "up", "--ui"]))
        self.assertTrue(_launcher_is_evi_cmd(["/tmp/venv/bin/evi-app-agent", "--work", "up", "--ui", "--ui-port", "7701"]))

    def test_parser_accepts_personal_work_preceding_up_and_rejects_home_conflict(self) -> None:
        parser = build_parser()

        a1 = parser.parse_args(["--personal", "up", "--ui", "--ui-port", "7700", "--verbose"])
        self.assertEqual(a1.command, "up")
        self.assertEqual(a1.node_profile, "personal")
        self.assertTrue(a1.ui)
        self.assertEqual(a1.ui_port, 7700)
        self.assertTrue(a1.verbose)

        a2 = parser.parse_args(["--work", "up", "--ui", "--ui-port", "7701"])
        self.assertEqual(a2.command, "up")
        self.assertEqual(a2.node_profile, "work")
        self.assertEqual(a2.ui_port, 7701)

        a3 = parser.parse_args(["up", "--ui", "--ui-port", "7710", "--home", "/tmp/custom-home", "--verbose"])
        self.assertEqual(a3.command, "up")
        self.assertIsNone(a3.node_profile)
        self.assertEqual(a3.home, "/tmp/custom-home")
        self.assertEqual(a3.ui_port, 7710)

        # Combining --personal/--work with --home must fail cleanly like Core `evi`.
        err = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, patch("sys.stderr", err):
            main(["--work", "up", "--home", "/tmp/custom-home"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("Cannot combine --home", err.getvalue())

    def test_launcher_env_activation_and_rollback(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            fake_bin = base / "evi-app-agent"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_bin, stat.S_IRWXU)
            ws = base / "ws"

            out = io.StringIO()
            rc = main(
                ["launcher-env", "--bin-path", str(fake_bin), "--workspace", str(ws)],
                stdout=out,
                stderr=io.StringIO(),
            )
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertIn(f"export EVI_BIN={fake_bin.resolve()!s}", text)
            self.assertIn("export EVI_PYTHON=", text)
            self.assertIn(f"export EVI_WORKSPACE={ws!s}", text)

            # Rollback exports cleanly unset hooks.
            out_unset = io.StringIO()
            rc_unset = main(["launcher-env", "--unset"], stdout=out_unset, stderr=io.StringIO())
            self.assertEqual(rc_unset, 0)
            self.assertEqual(out_unset.getvalue().strip(), "unset EVI_BIN EVI_PYTHON EVI_WORKSPACE")

            # Missing binary fails closed with clear instructions.
            err_missing = io.StringIO()
            rc_bad = main(["launcher-env", "--bin-path", str(base / "nonexistent")], stdout=io.StringIO(), stderr=err_missing)
            self.assertEqual(rc_bad, 1)
            self.assertIn("evi-app-agent", err_missing.getvalue())

    def test_up_service_preserves_telegram_polling_owner_validation_cli_ipc_and_ui_safety(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            cfg_file = home / "kernel.toml"
            raw_cfg = cfg_file.read_text(encoding="utf-8")
            raw_cfg = raw_cfg.replace(
                '[channels.telegram]\nenabled = false\nbot_token_ref = "env://EVI_TG_TOKEN"\nallowed_user_id = 0',
                '[channels.telegram]\nenabled = true\nbot_token_ref = "env://TEST_EVI_TG_TOKEN"\nallowed_user_id = 123456',
            )
            cfg_file.write_text(raw_cfg, encoding="utf-8")

            # 1. Missing Telegram secret ref must fail closed.
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TEST_EVI_TG_TOKEN", None)
                with self.assertRaises(ValueError):
                    run_up_service(
                        home=str(home),
                        workspace=str(ws),
                        stop_event=threading.Event(),
                        llm=ScriptedLLM([]),
                        telegram_poller_factory=_FakeTelegramPoller,
                    )

            # 2. Mismatched telegram_owner stored in SQLite must fail closed!
            with KernelDB(home / "runtime/kernel.sqlite", initialize=False) as db:
                db.set_meta("telegram_owner", "999999")
            with patch.dict(os.environ, {"TEST_EVI_TG_TOKEN": "123456:TEST_FAKE_BOT_TOKEN_VALUE"}):
                with self.assertRaises(ValueError) as ctx:
                    run_up_service(
                        home=str(home),
                        workspace=str(ws),
                        stop_event=threading.Event(),
                        llm=ScriptedLLM([]),
                        telegram_poller_factory=_FakeTelegramPoller,
                    )
                self.assertIn("Telegram owner changed", str(ctx.exception))

            # Restore matching owner so service starts cleanly.
            with KernelDB(home / "runtime/kernel.sqlite", initialize=False) as db:
                db.set_meta("telegram_owner", "123456")

            pollers: list[_FakeTelegramPoller] = []

            def _make_poller(tg_cfg: Any) -> _FakeTelegramPoller:
                p = _FakeTelegramPoller(tg_cfg)
                pollers.append(p)
                return p

            llm = ScriptedLLM([
                LLMResponse(text="IPC reply from live service.", tool_calls=(), usage=make_usage()),
            ])
            stop_ev = threading.Event()
            ready_ev = threading.Event()
            info: dict[str, Any] = {}

            def _on_ready(payload: dict[str, Any]) -> None:
                info.update(payload)
                ready_ev.set()

            with patch.dict(
                os.environ,
                {"TEST_EVI_TG_TOKEN": "123456:TEST_FAKE_BOT_TOKEN_VALUE", "EVI_WORKSPACE": str(ws)},
            ):
                thread = threading.Thread(
                    target=run_up_service,
                    kwargs={
                        "home": str(home),
                        "workspace": None,  # Verify EVI_WORKSPACE env hook works!
                        "enable_ui": True,
                        "ui_port": 0,
                        "llm": llm,
                        "stop_event": stop_ev,
                        "on_ready": _on_ready,
                        "telegram_poller_factory": _make_poller,
                        "stdout": io.StringIO(),
                        "stderr": io.StringIO(),
                    },
                    daemon=True,
                )
                thread.start()
                try:
                    self.assertTrue(ready_ev.wait(timeout=10.0))
                    self.assertTrue(info["telegram_enabled"])
                    self.assertEqual(info["workspace"], str(ws.resolve()))

                    # Wait briefly for at least one Telegram poll_once tick.
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and (not pollers or pollers[0].calls < 1):
                        time.sleep(0.05)
                    self.assertGreaterEqual(pollers[0].calls, 1)

                    # Verify normal CLI IPC: evi-agent chat attaches to running service without duplicating it!
                    cfg = KernelConfig.load(home)
                    self.assertTrue(operator.service_owner(cfg))
                    ipc_out = io.StringIO()
                    rc_chat = run_chat_cli(
                        home=str(home),
                        workspace=None,
                        prompt_parts=["Ping via IPC"],
                        stdin=io.StringIO(""),
                        stdout=ipc_out,
                        stderr=io.StringIO(),
                    )
                    self.assertEqual(rc_chat, 0)
                    self.assertIn("IPC reply from live service.", ipc_out.getvalue())

                    # Verify UI keeps unsafe terminal and browser relays disabled.
                    port = int(info["ui_port"])
                    token = Path(str(info["ui_token_path"])).read_text(encoding="utf-8").strip()
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/v1/state",
                        headers={"Authorization": f"Bearer {token}"},
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        state = json.loads(resp.read().decode("utf-8"))
                    # Check terminal/browser capabilities are NOT enabled.
                    caps = state.get("capabilities") or {}
                    self.assertFalse(caps.get("terminal", False))
                    self.assertFalse(caps.get("browser", False))
                finally:
                    stop_ev.set()
                    thread.join(timeout=10.0)
                    self.assertFalse(thread.is_alive())

    def test_up_ui_auto_initializes_fresh_home(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            fresh_home = base / "fresh-home"
            ws = base / "ws"
            stop_ev = threading.Event()
            ready_ev = threading.Event()

            def _on_ready(_payload: dict[str, Any]) -> None:
                ready_ev.set()
                stop_ev.set()

            rc = run_up_service(
                home=str(fresh_home),
                workspace=str(ws),
                enable_ui=True,
                ui_port=0,
                llm=ScriptedLLM([]),
                stop_event=stop_ev,
                on_ready=_on_ready,
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(ready_ev.is_set())
            self.assertTrue((fresh_home / "kernel.toml").is_file())


if __name__ == "__main__":
    unittest.main()
