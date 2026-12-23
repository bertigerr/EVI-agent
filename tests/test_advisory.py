"""Offline tests for Step 3: deferred advisor (/advisor /adviser) and cross_check (/cross-check)."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from evi.decision import EgressDenied
from evi.model import LLMResponse, ToolCall

from evi_agent.runtime import open_agent_runtime
from tests.helpers import (
    ScriptedLLM,
    append_kernel_toml,
    init_temp_env,
    make_tempdir,
    make_usage,
)
from tests.test_native_cli import _create_fake_native_cli, _write_agent_toml


def _tool_names(req) -> set[str]:
    return {t.name for t in req.tools}


class AdvisoryToolsTests(unittest.TestCase):
    def test_progressive_reveal_aliases_and_single_profile_cross_check_denial(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            fake_omp = _create_fake_native_cli(base / "fake_omp.py")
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

            # With only 1 enabled profile: advisor/adviser//advisor//adviser reveal `advisor`,
            # while `/cross-check` MUST report `cross_check` as unavailable (needs >=2 profiles).
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("q1", "tool_search", {"query": "/adviser"}),
                        ToolCall("q2", "tool_search", {"query": "/advisor"}),
                        ToolCall("q3", "tool_search", {"query": "/cross-check"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Checked aliases.", tool_calls=(), usage=make_usage()),
            ])
            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                bundle.runtime.handle_user_message("Search advisor and cross-check")
                self.assertIn("advisor", _tool_names(llm.requests[1]))
                self.assertNotIn("cross_check", _tool_names(llm.requests[1]))
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertIn("advisor", json.loads(by_id["q1"].output)["revealed"])
                self.assertIn("advisor", json.loads(by_id["q2"].output)["revealed"])
                xc = json.loads(by_id["q3"].output)
                self.assertNotIn("cross_check", xc["revealed"])
                self.assertTrue(any(u["name"] == "cross_check" for u in xc["unavailable"]))

    def test_advisor_forces_read_only_ephemeral_and_rejects_implicit_or_disallowed(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            rec = base / "advisor_rec.jsonl"
            fake_omp = _create_fake_native_cli(base / "fake_omp.py", record_file=rec)
            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.omp_edit_allowed]
cli = "omp"
enabled = true
executable = "{fake_omp}"
model = "google-ai-ultra/gemini-4-neon"
reasoning_effort = "high"
access = "edit"
allow_advisor = true
targets = ["workspace"]

[native_cli.profiles.omp_no_advisor]
cli = "omp"
enabled = true
executable = "{fake_omp}"
allow_advisor = false
targets = ["workspace"]
""",
            )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "adviser"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("ok", "advisor", {"profile": "omp_edit_allowed", "brief": "Critique API design"}),
                        ToolCall("denied_prof", "advisor", {"profile": "omp_no_advisor", "brief": "Critique"}),
                        ToolCall("missing_prof", "advisor", {"profile": "", "brief": "Critique"}),
                        ToolCall("bad_path", "advisor", {"profile": "omp_edit_allowed", "brief": "x", "brief_path": "a.txt"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Advisor synthesized.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                turn = bundle.runtime.handle_user_message("Ask advisor")
                self.assertEqual(turn.reply_text, "Advisor synthesized.")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertFalse(by_id["ok"].is_error)
                res = json.loads(by_id["ok"].output)
                self.assertEqual(res["tool"], "advisor")
                self.assertEqual(res["mode"], "read_only")
                self.assertEqual(res["status"], "completed")
                self.assertEqual(res["model"], "google-ai-ultra/gemini-4-neon")
                self.assertIn("NATIVE_OK", res["response"])

                # Even though profile has access="edit", advisor MUST force read-only tools & --no-session!
                call_rec = json.loads(rec.read_text(encoding="utf-8").splitlines()[0])
                self.assertIn("--no-session", call_rec["argv"])
                self.assertEqual(call_rec["argv"][call_rec["argv"].index("--tools") + 1], "read,grep,glob")

                self.assertTrue(by_id["denied_prof"].is_error)
                self.assertTrue(by_id["missing_prof"].is_error)
                self.assertTrue(by_id["bad_path"].is_error)

    def test_cross_check_independent_runs_validation_and_partial_failures(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            rec_a = base / "rec_a.jsonl"
            rec_b = base / "rec_b.jsonl"
            fake_omp = _create_fake_native_cli(base / "fake_omp.py", mode="echo", record_file=rec_a)
            fake_codex_fail = _create_fake_native_cli(
                base / "fake_codex.py",
                exit_code=1,
                stderr_text="codex error token ghp_CrossCheckSecretValue1234567890",
                record_file=rec_b,
            )
            fake_claude_slow = _create_fake_native_cli(base / "fake_claude.py", sleep_sec=10.0)

            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true
default_timeout_sec = 5
max_timeout_sec = 30

[native_cli.profiles.omp_neon_high]
cli = "omp"
enabled = true
executable = "{fake_omp}"
model = "google-ai-ultra/gemini-4-neon"
reasoning_effort = "high"
targets = ["workspace"]

[native_cli.profiles.codex_review]
cli = "codex"
enabled = true
executable = "{fake_codex_fail}"
model = "gpt-5.4"
reasoning_effort = "high"
targets = ["workspace"]

[native_cli.profiles.claude_slow]
cli = "claude_code"
enabled = true
executable = "{fake_claude_slow}"
model = "opus"
reasoning_effort = "high"
targets = ["workspace"]
""",
            )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "/cross-check"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        # Duplicate profiles rejected upfront.
                        ToolCall("dup", "cross_check", {"profiles": ["omp_neon_high", "omp_neon_high"], "brief": "Compare"}),
                        # Single profile rejected upfront.
                        ToolCall("one", "cross_check", {"profiles": ["omp_neon_high"], "brief": "Compare"}),
                        # 3 distinct profiles: 1 succeeds, 1 fails (scrubbed), 1 times out -> partial failure!
                        ToolCall(
                            "xc_partial",
                            "cross_check",
                            {
                                "profiles": ["omp_neon_high", "codex_review", "claude_slow"],
                                "brief": "Evaluate migration plan risks",
                                "timeout_sec": 1,
                            },
                        ),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Synthesized partial cross-check.", tool_calls=(), usage=make_usage()),
            ])

            with (
                patch.dict(os.environ, {"LEAK_TEST_KEY": "ghp_CrossCheckSecretValue1234567890"}),
                open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle,
            ):
                turn = bundle.runtime.handle_user_message("Cross-check migration plan")
                self.assertEqual(turn.reply_text, "Synthesized partial cross-check.")
                self.assertIn("cross_check", _tool_names(llm.requests[1]))
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertTrue(by_id["dup"].is_error)
                self.assertIn("distinct", by_id["dup"].output.lower())
                self.assertTrue(by_id["one"].is_error)

                self.assertFalse(by_id["xc_partial"].is_error)
                out = json.loads(by_id["xc_partial"].output)
                self.assertTrue(out["independent_runs"])
                self.assertFalse(out["shared_dialogue"])
                self.assertEqual(out["summary"]["requested"], 3)
                self.assertEqual(out["summary"]["succeeded"], 1)
                self.assertEqual(out["summary"]["failed"], 1)
                self.assertEqual(out["summary"]["timed_out"], 1)
                self.assertTrue(out["summary"]["partial_failure"])

                results_by_prof = {r["profile"]: r for r in out["results"]}
                self.assertEqual(results_by_prof["omp_neon_high"]["status"], "completed")
                self.assertIn("NATIVE_OK", results_by_prof["omp_neon_high"]["response"])
                self.assertEqual(results_by_prof["codex_review"]["status"], "failed")
                self.assertNotIn("ghp_CrossCheckSecretValue1234567890", results_by_prof["codex_review"]["error"])
                self.assertIn("***REDACTED***", results_by_prof["codex_review"]["error"])
                self.assertEqual(results_by_prof["claude_slow"]["status"], "timed_out")

                # Verify independent runs: neither model saw the other's response.
                a_rec = json.loads(rec_a.read_text(encoding="utf-8").splitlines()[0])
                b_rec = json.loads(rec_b.read_text(encoding="utf-8").splitlines()[0])
                self.assertIn("Evaluate migration plan risks", a_rec["argv"][-1])
                self.assertIn("Evaluate migration plan risks", b_rec["stdin"])
                self.assertNotIn("codex_review", a_rec["argv"][-1])
                self.assertNotIn("NATIVE_OK", b_rec["stdin"])

    def test_egress_guard_blocks_secrets_in_advisor_and_cross_check(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            marker = base / "must_not_run.jsonl"
            fake_a = _create_fake_native_cli(base / "fake_a.py", record_file=marker)
            fake_b = _create_fake_native_cli(base / "fake_b.py", record_file=marker)
            append_kernel_toml(home, '[decision]\nmode = "b0"\nrecipient_tier = "public_cloud"\n')
            _write_agent_toml(
                home,
                f"""
[native_cli]
enabled = true

[native_cli.profiles.prof_a]
cli = "omp"
enabled = true
executable = "{fake_a}"
targets = ["workspace"]

[native_cli.profiles.prof_b]
cli = "codex"
enabled = true
executable = "{fake_b}"
targets = ["workspace"]
""",
            )
            fake_ghp = "ghp_" + "A9b8C7d6E5f4G3h2I1j0K9l8M7n6O5p4Q3r2"
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("s1", "tool_search", {"query": "/advisor"}),
                        ToolCall("s2", "tool_search", {"query": "/cross-check"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("adv_leak", "advisor", {"profile": "prof_a", "brief": f"Check {fake_ghp}"}),
                        ToolCall("xc_leak", "cross_check", {"profiles": ["prof_a", "prof_b"], "brief": f"Check {fake_ghp}"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Blocked by egress.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                with self.assertRaises(EgressDenied):
                    bundle.runtime.handle_user_message("Consult models")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertEqual(by_id["adv_leak"].error_kind, "EgressDenied")
                self.assertEqual(by_id["xc_leak"].error_kind, "EgressDenied")
                self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
