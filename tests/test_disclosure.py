"""End-to-end KernelRuntime tests for progressive disclosure, permissions, and skill discovery."""

from __future__ import annotations

import json
import os
import stat
import unittest
from pathlib import Path

from evi.config import add_broker_skill
from evi.model import LLMResponse, ToolCall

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


class ProgressiveDisclosureTests(unittest.TestCase):
    def test_search_reveals_executes_unions_and_expires_on_next_message(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            (ws / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")

            llm = ScriptedLLM([
                # Turn 1, step 0: only tool_search + stock tools visible. Search for workspace read.
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("c1", "tool_search", {"query": "workspace read"}),),
                    usage=make_usage(),
                ),
                # Turn 1, step 1: workspace_read is now visible. Read file AND search for workspace edit (union).
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("c2", "workspace_read", {"path": "notes.txt"}),
                        ToolCall("c3", "tool_search", {"query": "workspace edit"}),
                    ),
                    usage=make_usage(),
                ),
                # Turn 1, step 2: BOTH workspace_read and workspace_edit must be visible. Edit the file.
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            "c4",
                            "workspace_edit",
                            {"path": "notes.txt", "old_text": "beta", "new_text": "gamma"},
                        ),
                    ),
                    usage=make_usage(),
                ),
                # Turn 1, step 3: final answer.
                LLMResponse(text="Updated notes.txt.", tool_calls=(), usage=make_usage()),
                # Turn 2, step 0: next user message must hide previously revealed deferred tools again.
                LLMResponse(text="Fresh turn ready.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                turn1 = bundle.runtime.handle_user_message("Read and update notes.txt")
                self.assertEqual(turn1.status, "completed")
                self.assertEqual(turn1.reply_text, "Updated notes.txt.")
                self.assertEqual((ws / "notes.txt").read_text(encoding="utf-8"), "alpha\ngamma\n")

                turn2 = bundle.runtime.handle_user_message("Second message")
                self.assertEqual(turn2.status, "completed")
                self.assertEqual(turn2.reply_text, "Fresh turn ready.")

            self.assertEqual(len(llm.requests), 5)
            # Step 0: stock Core tools + tool_search present; deferred tools hidden.
            req0_tools = _tool_names(llm.requests[0])
            self.assertIn("tool_search", req0_tools)
            self.assertIn("fs_read", req0_tools)
            self.assertIn("proc_ctl", req0_tools)
            self.assertIn("pilot_log_search", req0_tools)
            self.assertIn("self_inspect", req0_tools)
            self.assertNotIn("workspace_read", req0_tools)
            self.assertNotIn("workspace_edit", req0_tools)
            self.assertNotIn("native_cli_run", req0_tools)

            # Step 1: workspace_read revealed on NEXT request after search.
            req1_tools = _tool_names(llm.requests[1])
            self.assertIn("workspace_read", req1_tools)
            self.assertNotIn("workspace_edit", req1_tools)

            # Step 2: union within same input_event keeps workspace_read AND adds workspace_edit.
            req2_tools = _tool_names(llm.requests[2])
            self.assertIn("workspace_read", req2_tools)
            self.assertIn("workspace_edit", req2_tools)

            # Turn 2 (req4): next user message expires all revealed tools.
            req4_tools = _tool_names(llm.requests[4])
            self.assertIn("tool_search", req4_tools)
            self.assertNotIn("workspace_read", req4_tools)
            self.assertNotIn("workspace_edit", req4_tools)

    def test_empty_generic_and_unknown_searches_reveal_nothing(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("q1", "tool_search", {"query": ""}),
                        ToolCall("q2", "tool_search", {"query": "   "}),
                        ToolCall("q3", "tool_search", {"query": "*"}),
                        ToolCall("q4", "tool_search", {"query": "all tools please"}),
                        ToolCall("q5", "tool_search", {"query": "quantum_teleport_999"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Nothing revealed.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                turn = bundle.runtime.handle_user_message("Test empty/unknown search")
                self.assertEqual(turn.reply_text, "Nothing revealed.")
                self.assertEqual(bundle.registry.revealed_for(bundle.runtime.mmu.input_event), frozenset())

            self.assertEqual(len(llm.requests), 2)
            req1_tools = _tool_names(llm.requests[1])
            for deferred_name in (
                "workspace_list", "workspace_read", "workspace_glob", "workspace_search",
                "workspace_create", "workspace_edit", "workspace_shell",
                "attachment_list", "attachment_read", "artifact_create",
                "native_cli_status", "native_cli_run", "native_cli_continue", "native_cli_ctl",
                "advisor", "cross_check",
            ):
                self.assertNotIn(deferred_name, req1_tools)

    def test_same_batch_bypass_is_blocked(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            (ws / "secret_free.txt").write_text("hello world\n", encoding="utf-8")

            llm = ScriptedLLM([
                # Attempt to call tool_search AND workspace_read in the SAME batch.
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("c1", "tool_search", {"query": "workspace read"}),
                        ToolCall("c2", "workspace_read", {"path": "secret_free.txt"}),
                    ),
                    usage=make_usage(),
                ),
                # On the next step, workspace_read IS legitimately revealed and works.
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("c3", "workspace_read", {"path": "secret_free.txt"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="Done after proper step.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                turn = bundle.runtime.handle_user_message("Try same-batch bypass")
                self.assertEqual(turn.reply_text, "Done after proper step.")

                # Verify tool results in Zone C: c2 was rejected as UnauthorizedTool, c3 succeeded.
                tool_results = [
                    tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                ]
                by_id = {tr.call_id: tr for tr in tool_results}
                self.assertTrue(by_id["c2"].is_error)
                self.assertEqual(by_id["c2"].error_kind, "UnauthorizedTool")
                self.assertFalse(by_id["c3"].is_error)
                self.assertIn("hello world", by_id["c3"].output)

    def test_per_runtime_isolation_has_no_global_leak(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home_a, ws_a = init_temp_env(base / "a")
            home_b, ws_b = init_temp_env(base / "b")

            llm_a = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("a1", "tool_search", {"query": "workspace read"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="A done.", tool_calls=(), usage=make_usage()),
            ])
            llm_b = ScriptedLLM([
                LLMResponse(text="B done.", tool_calls=(), usage=make_usage()),
            ])

            with (
                open_agent_runtime(home_a, workspace=ws_a, llm=llm_a, owner="agent") as bundle_a,
                open_agent_runtime(home_b, workspace=ws_b, llm=llm_b, owner="agent") as bundle_b,
            ):
                bundle_a.runtime.handle_user_message("Search in A")
                bundle_b.runtime.handle_user_message("No search in B")

            self.assertIn("workspace_read", _tool_names(llm_a.requests[1]))
            self.assertNotIn("workspace_read", _tool_names(llm_b.requests[0]))

    def test_permission_denial_for_disabled_shell_and_invocation_recheck(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            llm = ScriptedLLM([
                # Search for shell when bash_mode = "disabled" (stock default).
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "workspace shell bash"}),),
                    usage=make_usage(),
                ),
                # Attempt calling workspace_shell anyway.
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s2", "workspace_shell", {"cmd": "echo hi"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="Shell remains denied.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                turn = bundle.runtime.handle_user_message("Try workspace shell")
                self.assertEqual(turn.reply_text, "Shell remains denied.")
                # workspace_shell must never appear in LLMRequest.tools
                for req in llm.requests:
                    self.assertNotIn("workspace_shell", _tool_names(req))
                tool_results = [
                    tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                ]
                by_id = {tr.call_id: tr for tr in tool_results}
                search_payload = json.loads(by_id["s1"].output)
                self.assertNotIn("workspace_shell", search_payload["revealed"])
                self.assertTrue(any(u.get("name") == "workspace_shell" for u in search_payload["unavailable"]))
                self.assertTrue(by_id["s2"].is_error)
                self.assertEqual(by_id["s2"].error_kind, "UnauthorizedTool")

    def test_mounted_skills_discovery_and_policy_enforcement(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            wb = create_workbench(base, wb_id="tools", mount_in_home=home)

            # Create an allowed broker skill and a denied skill inside the mounted workbench.
            allowed_dir = wb / "skills" / "echo_note"
            (allowed_dir / "scripts").mkdir(parents=True)
            (allowed_dir / "SKILL.md").write_text("---\ndescription: Echo a formatted note\n---\n", encoding="utf-8")
            run_py = allowed_dir / "scripts" / "run.py"
            run_py.write_text(
                "import sys\nprint('ECHO_SKILL:' + ' '.join(sys.argv[1:]))\n",
                encoding="utf-8",
            )
            os.chmod(run_py, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

            denied_dir = wb / "skills" / "danger_op"
            (denied_dir / "scripts").mkdir(parents=True)
            (denied_dir / "SKILL.md").write_text("---\ndescription: Dangerous restricted skill\n---\n", encoding="utf-8")
            (denied_dir / "scripts" / "run.py").write_text("print('SHOULD_NOT_RUN')\n", encoding="utf-8")

            add_broker_skill(home, "tools/echo_note")
            append_kernel_toml(
                home,
                '[security.skill_policies]\n"tools/danger_op" = "deny"\n',
            )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("k1", "tool_search", {"query": "echo_note"}),
                        ToolCall("k2", "tool_search", {"query": "danger_op"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("k3", "skill_run", {"workbench": "tools", "skill": "echo_note", "args": ["hello"]}),
                        ToolCall("k4", "skill_run", {"workbench": "tools", "skill": "danger_op", "args": []}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Skill checks complete.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                turn = bundle.runtime.handle_user_message("Discover and run skills")
                self.assertEqual(turn.reply_text, "Skill checks complete.")
                tool_results = [
                    tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                ]
                by_id = {tr.call_id: tr for tr in tool_results}

                echo_search = json.loads(by_id["k1"].output)
                self.assertEqual([s["ref"] for s in echo_search["skills"]], ["tools/echo_note"])
                self.assertEqual(echo_search["skills"][0]["invoke_via"], "skill_run")

                danger_search = json.loads(by_id["k2"].output)
                self.assertEqual(danger_search["skills"], [])
                self.assertTrue(any(u.get("ref") == "tools/danger_op" for u in danger_search["unavailable"]))

                self.assertFalse(by_id["k3"].is_error)
                self.assertIn("ECHO_SKILL:hello", by_id["k3"].output)

                self.assertTrue(by_id["k4"].is_error)
                self.assertIn("denied", by_id["k4"].output.lower())

    def test_invocation_time_recheck_blocks_revoked_permission_mid_turn(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            (ws / "sample.txt").write_text("hello\n", encoding="utf-8")

            bundle_box: list = []

            def _revoke_then_call(_req) -> LLMResponse:
                # Simulate workspace becoming unavailable (replaced by a symlink) after workspace_read was revealed.
                (ws / "sample.txt").unlink()
                ws.rmdir()
                target = Path(tmp) / "other"
                target.mkdir()
                ws.symlink_to(target)
                return LLMResponse(
                    text="",
                    tool_calls=(ToolCall("r_revoked", "workspace_read", {"path": "sample.txt"}),),
                    usage=make_usage(),
                )

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "workspace read"}),),
                    usage=make_usage(),
                ),
                _revoke_then_call,
                LLMResponse(text="Revoked workspace rejected.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                bundle_box.append(bundle)
                turn = bundle.runtime.handle_user_message("Test mid-turn workspace revocation")
                self.assertEqual(turn.reply_text, "Revoked workspace rejected.")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertTrue(by_id["r_revoked"].is_error)
                self.assertIn("symlink", by_id["r_revoked"].output.lower())

    def test_exact_tool_and_slash_alias_queries_are_never_dropped_and_self_inspect_includes_agent_layer(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            agent_toml = home / "agent.toml"
            agent_toml.write_text(
                """
[native_cli]
enabled = true
allow_workspace = true

[native_cli.profiles.omp_ro]
cli = "omp"
enabled = true
executable = "/bin/echo"
model = "m-omp"
access = "read_only"
allow_advisor = true

[native_cli.profiles.codex_ro]
cli = "codex"
enabled = true
executable = "/bin/echo"
model = "m-codex"
access = "read_only"
allow_advisor = true
""".strip() + "\n",
                encoding="utf-8",
            )
            os.chmod(agent_toml, 0o600)

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("si", "self_inspect", {"topic": "overview"}),
                        ToolCall("q_slash", "tool_search", {"query": "/advisor /cross-check"}),
                        ToolCall("q_mixed", "tool_search", {"query": "advisor workspace_shell"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("q_repeat", "tool_search", {"query": "cross_check"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="Done.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="service") as bundle:
                self.assertEqual(bundle.runtime.max_tool_steps, 16)
                turn = bundle.runtime.handle_user_message("Inspect capabilities")
                self.assertEqual(turn.status, "completed")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                si_data = json.loads(by_id["si"].output)
                self.assertIn("agent_layer", si_data)
                self.assertTrue(si_data["agent_layer"]["advisor_available"])
                self.assertTrue(si_data["agent_layer"]["cross_check_available"])
                self.assertEqual(len(si_data["agent_layer"]["native_cli"]["profiles"]), 2)

                slash_res = json.loads(by_id["q_slash"].output)
                self.assertIn("advisor", slash_res["revealed"])
                self.assertIn("cross_check", slash_res["revealed"])
                self.assertIn("all remaining steps", slash_res["next_step"])

                mixed_res = json.loads(by_id["q_mixed"].output)
                self.assertIn("advisor", mixed_res["revealed"])
                self.assertEqual(mixed_res["revealed"][0], "advisor")
                self.assertIn("workspace_shell", [u["name"] for u in mixed_res["unavailable"]])

                repeat_res = json.loads(by_id["q_repeat"].output)
                self.assertIn("already revealed", repeat_res["next_step"])


if __name__ == "__main__":
    unittest.main()
