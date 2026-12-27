"""Integration edges: typical HOME layout, long reviews and profile-bound sessions."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from evi.model import LLMResponse, ToolCall

from evi_agent.native_cli import MAX_CAPTURE_BYTES, NativeRunOutcome, parse_cli_output, run_native_subprocess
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

    def test_denial_metadata_without_session_id_is_not_an_answer(self) -> None:
        raw = json.dumps({"response": "", "denied_actions": [{"action": "command"}]})
        self.assertEqual(parse_cli_output(raw), ("", ""))
        self.assertEqual(parse_cli_output('{"answer":42}'), ('{"answer":42}', ""))

    def test_noisy_cli_does_not_get_a_broken_pipe_or_leak_denial_details(self) -> None:
        with make_tempdir() as tmp:
            def invoke(script: str) -> NativeRunOutcome:
                return run_native_subprocess(
                    argv=[sys.executable, "-c", script], cwd=Path(tmp), env={}, stdin_text=None,
                    timeout_sec=10, max_output_chars=1000, scrubber_fn=lambda text: text.replace("sensitive", "***"),
                )

            noisy = invoke(f"import sys; sys.stderr.write('x' * {MAX_CAPTURE_BYTES * 4}); print('done')")
            self.assertEqual((noisy.status, noisy.output), ("completed", "done"))
            oversized = invoke(f"import json; print(json.dumps({{'response': 'x' * {MAX_CAPTURE_BYTES}}}))")
            self.assertEqual((oversized.status, oversized.truncated, oversized.output), ("failed", True, ""))
            metadata = {"conversation_id": "sid_1234", "response": "", "denied_actions": [{"action": "sensitive"}]}
            denied = invoke(f"print({json.dumps(metadata)!r})")
            self.assertEqual(denied.status, "failed")
            self.assertNotIn("sensitive", denied.error)

    def test_bad_native_result_releases_the_only_async_slot(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            exe = Path(tmp) / "reviewer"
            exe.write_text(f"#!{sys.executable}\n" """print('{"message":{"role":[],"content":"invalid"}}')\n""")
            exe.chmod(0o700)
            cfg = home / "agent.toml"
            cfg.write_text(
                '[native_cli]\nenabled = true\nmax_concurrent_jobs = 1\n[native_cli.profiles.review]\n'
                f'enabled = true\ncli = "omp"\nexecutable = "{exe}"\n'
            )
            cfg.chmod(0o600)
            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([]), owner="service") as bundle:
                manager = bundle.native_sessions

                def dispatch() -> str:
                    job = manager.run_session(bundle.runtime, profile_name="review", prompt="Hello", async_run=True)
                    self.assertTrue(manager.wait_job(job["job_id"], timeout=5))
                    return str(manager.control_job("result", job_id=job["job_id"])["state"])

                self.assertEqual(dispatch(), "FAILED")
                with patch("evi_agent.native_cli.run_native_subprocess", side_effect=TypeError("unexpected")):
                    self.assertEqual(dispatch(), "FAILED")
                exe.write_text(f"#!{sys.executable}\nprint('ok')\n")
                self.assertEqual(dispatch(), "DONE")
