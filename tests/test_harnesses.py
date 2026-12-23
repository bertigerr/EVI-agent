"""Tests for opt-in CLI harness discovery, permission gating, fake harness routing via proc_ctl, and failures."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from evi.decision import EgressDenied
from evi.model import LLMResponse, ToolCall

from evi_agent.harnesses import AUTH_UNVERIFIED_STATUS, discover_harnesses
from evi_agent.runtime import open_agent_runtime
from tests.helpers import (
    ScriptedLLM,
    append_kernel_toml,
    create_fake_harness_script,
    create_workbench,
    init_temp_env,
    make_tempdir,
    make_usage,
)


def _tool_names(req) -> set[str]:
    return {t.name for t in req.tools}


class HarnessSessionTests(unittest.TestCase):
    def test_stock_disabled_harnesses_never_reveal_harness_run_and_never_claim_auth(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            create_workbench(base, wb_id="demo", mount_in_home=home)

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "harness codex session"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("h_list", "harness_list", {}),
                        # Attempt calling harness_run while all stock harnesses are disabled.
                        ToolCall(
                            "h_run_blocked",
                            "harness_run",
                            {"workbench": "demo", "profile": "surgical_code", "brief": "do work"},
                        ),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="No harnesses enabled.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                turn = bundle.runtime.handle_user_message("Check CLI harnesses")
                self.assertEqual(turn.reply_text, "No harnesses enabled.")

                for req in llm.requests:
                    self.assertNotIn("harness_run", _tool_names(req))

                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                search_res = json.loads(by_id["s1"].output)
                self.assertNotIn("harness_run", search_res["revealed"])
                self.assertTrue(any(u.get("name") == "harness_run" for u in search_res["unavailable"]))

                list_res = json.loads(by_id["h_list"].output)
                self.assertFalse(list_res["can_start_sessions"])
                for h in list_res["harnesses"]:
                    self.assertFalse(h["enabled"])
                    self.assertEqual(h["auth_status"], AUTH_UNVERIFIED_STATUS)

                self.assertTrue(by_id["h_run_blocked"].is_error)
                self.assertEqual(by_id["h_run_blocked"].error_kind, "UnauthorizedTool")

    def test_short_lived_cli_chat_denies_harness_run_even_when_enabled(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            create_workbench(base, wb_id="demo", sandbox="local", mount_in_home=home)
            fake_bin = create_fake_harness_script(base / "fake_cli.py", mode="ok")
            append_kernel_toml(
                home,
                f'[harnesses.fake_cli]\nenabled = true\ncmd = ["{fake_bin}", "{{prompt}}"]\nresume_cmd = []\n\n'
                '[profiles.fake_prof]\nharness = "fake_cli"\nmax_cost_usd = 0.5\ntimeout_sec = 30\n',
            )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "harness session"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="Short-lived chat cannot spawn sessions.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="cli:chat") as bundle:
                statuses = {h.name: h for h in discover_harnesses(bundle.runtime.config)}
                self.assertTrue(statuses["fake_cli"].installed)
                self.assertTrue(statuses["fake_cli"].runnable)
                # Even when installed, discovery must NEVER claim authentication.
                self.assertEqual(statuses["fake_cli"].auth_status, AUTH_UNVERIFIED_STATUS)

                bundle.runtime.handle_user_message("Try harness in one-shot chat")
                for req in llm.requests:
                    self.assertNotIn("harness_run", _tool_names(req))

    def test_fake_harness_routed_via_procmgr_and_controlled_with_proc_ctl(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            create_workbench(base, wb_id="demo", sandbox="local", default_profile="fake_prof", mount_in_home=home)
            create_workbench(base, wb_id="untrusted", sandbox="local", default_profile="fake_prof", mount_in_home=home)
            fake_ok = create_fake_harness_script(base / "fake_ok.py", mode="ok")
            fake_fail = create_fake_harness_script(base / "fake_fail.py", mode="fail")
            fake_slow = create_fake_harness_script(base / "fake_slow.py", mode="slow")

            # Opt in trusted_local_workers ONLY for 'demo', NOT for 'untrusted'.
            cfg_path = home / "kernel.toml"
            cfg_raw = cfg_path.read_text(encoding="utf-8").replace(
                'bash_mode = "disabled"',
                'bash_mode = "disabled"\ntrusted_local_workers = ["demo"]',
            )
            cfg_path.write_text(cfg_raw, encoding="utf-8")
            append_kernel_toml(
                home,
                f'[harnesses.fake_ok]\nenabled = true\ncmd = ["{fake_ok}", "{{prompt}}"]\nresume_cmd = []\n\n'
                f'[harnesses.fake_fail]\nenabled = true\ncmd = ["{fake_fail}", "{{prompt}}"]\nresume_cmd = []\n\n'
                f'[harnesses.fake_slow]\nenabled = true\ncmd = ["{fake_slow}", "{{prompt}}"]\nresume_cmd = []\n\n'
                '[profiles.fake_prof]\nharness = "fake_ok"\nmax_cost_usd = 0.5\ntimeout_sec = 30\n\n'
                '[profiles.fail_prof]\nharness = "fake_fail"\nmax_cost_usd = 0.5\ntimeout_sec = 30\n\n'
                '[profiles.slow_prof]\nharness = "fake_slow"\nmax_cost_usd = 0.5\ntimeout_sec = 30\n',
            )

            spawned_pids: dict[str, str] = {}
            rt_holder: list = []

            def _step_check_results(req) -> LLMResponse:
                for msg in reversed(req.messages):
                    if msg.role == "tool":
                        for tr in msg.tool_results:
                            if tr.call_id in {"run_ok", "run_fail", "run_slow"} and not tr.is_error:
                                spawned_pids[tr.call_id] = json.loads(tr.output)["pid"]
                rt = rt_holder[0]
                self.assertTrue(rt.procmgr.wait(spawned_pids["run_ok"], timeout=10.0))
                self.assertTrue(rt.procmgr.wait(spawned_pids["run_fail"], timeout=10.0))
                return LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("ctl_ok_status", "proc_ctl", {"pid": spawned_pids["run_ok"], "action": "status"}),
                        ToolCall("ctl_ok_result", "proc_ctl", {"pid": spawned_pids["run_ok"], "action": "result"}),
                        ToolCall("ctl_fail_status", "proc_ctl", {"pid": spawned_pids["run_fail"], "action": "status"}),
                        ToolCall("ctl_fail_result", "proc_ctl", {"pid": spawned_pids["run_fail"], "action": "result"}),
                        ToolCall("ctl_slow_steer", "proc_ctl", {"pid": spawned_pids["run_slow"], "action": "steer", "payload": "check edge case"}),
                        ToolCall("ctl_slow_kill", "proc_ctl", {"pid": spawned_pids["run_slow"], "action": "kill", "payload": "done testing"}),
                    ),
                    usage=make_usage(),
                )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "fake_ok harness"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("run_untrusted", "harness_run", {"workbench": "untrusted", "profile": "fake_prof", "brief": "should fail policy"}),
                        ToolCall("run_ok", "harness_run", {"workbench": "demo", "profile": "fake_prof", "brief": "summarize module"}),
                        ToolCall("run_fail", "harness_run", {"workbench": "demo", "profile": "fail_prof", "brief": "trigger error"}),
                        ToolCall("run_slow", "harness_run", {"workbench": "demo", "profile": "slow_prof", "brief": "long task"}),
                    ),
                    usage=make_usage(),
                ),
                _step_check_results,
                LLMResponse(text="Harness sessions completed and verified.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                rt_holder.append(bundle.runtime)
                turn = bundle.runtime.handle_user_message("Run fake harness sessions")
                self.assertEqual(turn.reply_text, "Harness sessions completed and verified.")

                self.assertIn("harness_run", _tool_names(llm.requests[1]))
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }

                # Untrusted local workbench must fail closed through Core's trusted_local_workers check.
                self.assertTrue(by_id["run_untrusted"].is_error)
                self.assertIn("trusted_local_workers", by_id["run_untrusted"].output)

                # Successful fake harness routed through procmgr -> DONE + session_id + result.
                ok_status = json.loads(by_id["ctl_ok_status"].output)
                self.assertEqual(ok_status["state"], "DONE")
                self.assertEqual(ok_status["harness_sid"], "fake_sid_001")
                self.assertIn("FAKE_HARNESS_OK", by_id["ctl_ok_result"].output)

                # Failing fake harness -> FAILED + failure detail preserved.
                fail_status = json.loads(by_id["ctl_fail_status"].output)
                self.assertEqual(fail_status["state"], "FAILED")
                self.assertIn("FAKE_HARNESS_ERROR", by_id["ctl_fail_result"].output)

                # Slow fake harness steered and killed cleanly via proc_ctl.
                self.assertFalse(by_id["ctl_slow_steer"].is_error)
                self.assertFalse(by_id["ctl_slow_kill"].is_error)
                self.assertIn("Killed", by_id["ctl_slow_kill"].output)

    def test_egress_guard_blocks_secret_in_harness_brief_when_decision_b0_enabled(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            create_workbench(base, wb_id="demo", sandbox="local", default_profile="fake_prof", mount_in_home=home)
            fake_ok = create_fake_harness_script(base / "fake_ok.py", mode="ok")

            cfg_path = home / "kernel.toml"
            cfg_raw = cfg_path.read_text(encoding="utf-8").replace(
                'bash_mode = "disabled"',
                'bash_mode = "disabled"\ntrusted_local_workers = ["demo"]',
            )
            cfg_path.write_text(cfg_raw, encoding="utf-8")
            append_kernel_toml(
                home,
                f'[harnesses.fake_ok]\nenabled = true\ncmd = ["{fake_ok}", "{{prompt}}"]\nresume_cmd = []\n\n'
                '[profiles.fake_prof]\nharness = "fake_ok"\nmax_cost_usd = 0.5\ntimeout_sec = 30\n\n'
                '[decision]\nmode = "b0"\nrecipient_tier = "public_cloud"\n',
            )

            # Use a GitHub-style token pattern that Core's B0 detector deterministically blocks on egress.
            fake_ghp = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "fake_ok harness"}),),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "run_leak",
                            "harness_run",
                            {"workbench": "demo", "profile": "fake_prof", "brief": f"Use token {fake_ghp}"},
                        ),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Blocked by egress guard.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                # Core's EgressGate blocks both the egress=True harness_run dispatch AND any subsequent
                # outbound LLM request containing the secret in assistant tool-call history.
                with self.assertRaises(EgressDenied):
                    bundle.runtime.handle_user_message("Launch harness")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertTrue(by_id["run_leak"].is_error)
                self.assertEqual(by_id["run_leak"].error_kind, "EgressDenied")
                # Confirm nothing was spawned into proc_table.
                count = bundle.runtime.db.conn.execute("SELECT COUNT(*) FROM proc_table").fetchone()[0]
                self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
