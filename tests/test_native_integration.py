"""Integration edges: typical HOME layout, long reviews and profile-bound sessions."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from evi.model import LLMResponse, ToolCall

from evi_agent.native_cli import parse_cli_output
from evi_agent.runtime import open_agent_runtime
from tests.helpers import ScriptedLLM, init_temp_env, make_tempdir, make_usage


class NativeIntegrationTests(unittest.TestCase):
    def test_codex_events_are_not_review_text(self) -> None:
        start = '{"type":"thread.started","thread_id":"thread_demo"}'
        internal = '{"type":"item.completed","item":{"type":"reasoning","text":"not a reply"}}'
        message = '{"type":"item.completed","item":{"type":"agent_message","text":"review"}}'
        self.assertEqual(parse_cli_output(start), ("", "thread_demo"))
        self.assertEqual(parse_cli_output(f"{start}\n{internal}"), ("", "thread_demo"))
        self.assertEqual(parse_cli_output(f"{start}\n{message}\n{internal}"), ("review", "thread_demo"))

    def test_long_reviews_over_real_tool_loop_with_nested_node_home(self) -> None:
        with make_tempdir() as tmp, patch.dict(os.environ, HOME=tmp):
            base = Path(tmp)
            home, ws = init_temp_env(base)
            reviewer = base / "reviewer"
            reviewer.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                f"assert os.environ['HOME'] == {tmp!r}\n"
                "assert 'EVI_ROOT_API_KEY' not in os.environ\n"
                "if sys.argv[1] == 'exec':\n"
                "    assert 'read-only' in sys.argv and 'model_reasoning_effort=high' in sys.argv\n"
                "    assert 'Review this' in sys.stdin.read()\n"
                "else:\n"
                "    assert '--thinking' in sys.argv and 'high' in sys.argv\n"
                "    assert '--no-session' in sys.argv and 'Review this' in sys.argv[-1]\n"
                "print(json.dumps({'result': 'review: ' + ('word\\n' * 4000)}))\n"
            )
            reviewer.chmod(0o700)
            config = '[native_cli]\nenabled = true\n'
            for cli in ("omp", "codex"):
                config += (
                    f'[native_cli.profiles.{cli}]\ncli = "{cli}"\nenabled = true\n'
                    f'executable = "{reviewer}"\ntrusted_account = true\n'
                    f'model = "example-{cli}"\nreasoning_effort = "high"\n'
                )
            cfg = home / "agent.toml"
            cfg.write_text(config)
            cfg.chmod(0o600)
            llm = ScriptedLLM([
                LLMResponse("", (ToolCall("search", "tool_search", {"query": "/cross-check"}),), make_usage()),
                LLMResponse("", (ToolCall("panel", "cross_check", {
                    "brief": "Review this", "profiles": ["omp", "codex"],
                }),), make_usage()),
                LLMResponse("Done", (), make_usage()),
            ])
            with open_agent_runtime(home, workspace=ws, llm=llm) as bundle:
                bundle.runtime.handle_user_message("Ask for reviews")
                result = next(
                    tr for msg in llm.requests[-1].messages for tr in msg.tool_results
                    if tr.call_id == "panel"
                )
                self.assertFalse(result.is_error, result.output[:300])
                payload = json.loads(result.output)
                self.assertEqual(payload["summary"]["succeeded"], 2, result.output[-300:])
                self.assertEqual([r["profile"] for r in payload["results"]], ["omp", "codex"])
                self.assertTrue(all(r["truncated"] and r["response"].startswith("review:") for r in payload["results"]))

    def test_session_continuation_does_not_follow_profile_redirection(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            exe = base / "cli"
            exe.write_text(f"#!{sys.executable}\nprint('ok')\n")
            exe.chmod(0o700)
            cfg = home / "agent.toml"
            config = (
                '[native_cli]\nenabled = true\n[native_cli.profiles.review]\n'
                f'enabled = true\ncli = "omp"\nexecutable = "{exe}"\nmodel = "local-one"\n'
            )
            cfg.write_text(config)
            cfg.chmod(0o600)
            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([])) as bundle:
                manager = bundle.native_sessions
                result = manager.run_session(bundle.runtime, profile_name="review", prompt="Hello")
                self.assertTrue(result["resumable"])
                cfg.write_text(config.replace("local-one", "local-two"))
                with self.assertRaises(PermissionError):
                    manager.continue_session(bundle.runtime, session_handle=result["session_handle"], prompt="More")
            self.assertFalse(any((home / "runtime/native_sessions").glob("nsess_*")))
