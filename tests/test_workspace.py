"""Tests for standalone workspace tools, conflict/match checks, and security boundaries."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from evi.model import LLMResponse, ToolCall
from evi.sandbox import REDACTED, SandboxViolationError

from evi_agent.runtime import open_agent_runtime
from evi_agent.workspace import resolve_workspace
from tests.helpers import ScriptedLLM, init_temp_env, make_tempdir, make_usage


class WorkspaceTests(unittest.TestCase):
    def test_workspace_rejects_overlap_with_evi_home_and_symlinks(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home = base / "evi-home"
            home.mkdir()
            with self.assertRaises(ValueError):
                resolve_workspace(home, evi_home=home)
            with self.assertRaises(ValueError):
                resolve_workspace(home / "sub", evi_home=home)
            with self.assertRaises(ValueError):
                resolve_workspace(base, evi_home=home)

            real_ws = base / "real-ws"
            real_ws.mkdir()
            sym_ws = base / "sym-ws"
            sym_ws.symlink_to(real_ws)
            with self.assertRaises(SandboxViolationError):
                resolve_workspace(sym_ws, evi_home=home)

    def test_incomplete_edits_are_not_deletions_and_executable_bits_survive(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            script = ws / "demo.sh"
            script.write_text("echo old\n", encoding="utf-8")
            script.chmod(0o750)
            llm = ScriptedLLM([
                LLMResponse("", (ToolCall("search", "tool_search", {"query": "workspace edit create"}),), make_usage()),
                LLMResponse("", (
                    ToolCall("bad", "workspace_edit", {"path": "demo.sh", "old_text": "old"}),
                    ToolCall("empty", "workspace_create", {"path": "missing.txt"}),
                    ToolCall("ok", "workspace_edit", {"path": "demo.sh", "old_text": "old", "new_text": "new"}),
                ), make_usage()),
                LLMResponse("done", (), make_usage()),
            ])
            with open_agent_runtime(home, workspace=ws, llm=llm) as bundle:
                bundle.runtime.handle_user_message("Update script")
                results = {r.call_id: r for msg in llm.requests[-1].messages for r in msg.tool_results}
                self.assertTrue(results["bad"].is_error)
                self.assertTrue(results["empty"].is_error)
                self.assertFalse(results["ok"].is_error)
            self.assertFalse((ws / "missing.txt").exists())
            self.assertEqual(script.read_text(encoding="utf-8"), "echo new\n")
            self.assertEqual(script.stat().st_mode & 0o777, 0o750)

    def test_edit_never_retargets_or_ignores_malformed_conflict_guards(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            for name in ("1", "1 "):
                (ws / name).write_text("aaa", encoding="utf-8")
            edit = {"path": "1", "old_text": "aaa", "new_text": "changed"}
            llm = ScriptedLLM([
                LLMResponse("", (ToolCall("search", "tool_search", {"query": "workspace_edit"}),), make_usage()),
                LLMResponse("", (
                    ToolCall("number", "workspace_edit", {**edit, "path": 1}),
                    ToolCall("slash", "workspace_edit", {**edit, "path": "1/"}),
                    ToolCall("guard", "workspace_edit", {**edit, "expected_sha256": False}),
                    ToolCall("overlap", "workspace_edit", {**edit, "old_text": "aa"}),
                    ToolCall("exact", "workspace_edit", {**edit, "path": "1 "}),
                ), make_usage()),
                LLMResponse("done", (), make_usage()),
            ])
            with open_agent_runtime(home, workspace=ws, llm=llm) as bundle:
                bundle.runtime.handle_user_message("Edit selected file")
                results = {r.call_id: r for msg in llm.requests[-1].messages for r in msg.tool_results}
                for cid in ("number", "slash", "guard", "overlap"):
                    self.assertTrue(results[cid].is_error, cid)
                self.assertIn("Ambiguous", results["overlap"].output)
                self.assertFalse(results["exact"].is_error)
            self.assertEqual((ws / "1").read_bytes(), b"aaa")
            self.assertEqual((ws / "1 ").read_bytes(), b"changed")

    def test_failed_create_does_not_publish_or_unlink_a_concurrent_file(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            target = ws / "result.txt"

            def fail_sync(_fd: int) -> None:
                self.assertFalse(target.exists())
                target.write_bytes(b"other writer")
                raise OSError("disk full")

            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([])) as bundle:
                with patch("os.fsync", side_effect=fail_sync), self.assertRaisesRegex(OSError, "disk full"):
                    bundle.workspace.create_file(bundle.runtime, target.name, "partial")
            self.assertEqual(target.read_bytes(), b"other writer")
            self.assertEqual(list(ws.iterdir()), [target])

    def test_parent_swap_during_edit_cannot_replace_outside_file(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            parent = ws / "sub"
            outside = base / "outside"
            for directory in (parent, outside):
                directory.mkdir()
                (directory / "file").write_bytes(b"old")

            def swap(_fd: int) -> None:
                parent.rename(ws / "moved")
                parent.symlink_to(outside)

            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([])) as bundle:
                with patch("os.fsync", side_effect=swap), self.assertRaisesRegex(ValueError, "Conflict"):
                    bundle.workspace.edit_file(bundle.runtime, "sub/file", old_text="old", new_text="new")
            self.assertEqual((outside / "file").read_bytes(), b"old")
            self.assertEqual((ws / "moved/file").read_bytes(), b"old")
            self.assertEqual(list((ws / "moved").iterdir()), [ws / "moved/file"])

    def test_truncation_distinguishes_exact_limits_from_unvisited_files(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            (ws / "a").write_bytes(b"one")
            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([])) as bundle:
                scope, rt = bundle.workspace, bundle.runtime
                self.assertFalse(scope.list_dir(rt, max_entries=1)["truncated"])
                self.assertFalse(scope.search_text(rt, "one", max_matches=1)["truncated"])
                (ws / "b").write_bytes(b"two")
                with patch("evi_agent.workspace.MAX_WALK_ENTRIES", 1):
                    self.assertTrue(scope.glob_files(rt, "*.md")["truncated"])
                    self.assertTrue(scope.search_text(rt, "two")["truncated"])
                with patch("evi_agent.workspace.MAX_SEARCH_FILES", 1):
                    result = scope.search_text(rt, "two")
                    self.assertTrue(result["truncated"])
                    self.assertEqual(result["files_scanned"], 1)

    def test_workspace_crud_search_glob_conflict_and_no_silent_overwrite(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            secret_val = "sk-test-workspace-secret-99887766"
            prev_env = os.environ.get("EVI_ROOT_API_KEY")
            os.environ["EVI_ROOT_API_KEY"] = secret_val
            try:
                (ws / "leaked.txt").write_text(f"token={secret_val}\n", encoding="utf-8")

                # Dynamic step callback so we can feed the real sha256 from workspace_read into workspace_edit.
                captured_sha: list[str] = []

                def _step_edit(req) -> LLMResponse:
                    for msg in reversed(req.messages):
                        if msg.role == "tool":
                            for tr in msg.tool_results:
                                if tr.call_id == "w3":
                                    captured_sha.append(json.loads(tr.output)["sha256"])
                    sha = captured_sha[-1]
                    return LLMResponse(
                        text="",
                        tool_calls=(
                            # Conflict check: wrong sha256 must fail.
                            ToolCall(
                                "w6_bad_sha",
                                "workspace_edit",
                                {
                                    "path": "docs/plan.md",
                                    "old_text": "item",
                                    "new_text": "task",
                                    "expected_sha256": "0" * 64,
                                    "replace_all": True,
                                },
                            ),
                            # Ambiguous match: 'item' appears twice, replace_all=False must fail.
                            ToolCall(
                                "w7_ambig",
                                "workspace_edit",
                                {
                                    "path": "docs/plan.md",
                                    "old_text": "item",
                                    "new_text": "task",
                                    "expected_sha256": sha,
                                },
                            ),
                            # Missing match must fail.
                            ToolCall(
                                "w8_missing",
                                "workspace_edit",
                                {
                                    "path": "docs/plan.md",
                                    "old_text": "does-not-exist",
                                    "new_text": "x",
                                    "expected_sha256": sha,
                                },
                            ),
                            # Valid unique edit with matching sha256 succeeds.
                            ToolCall(
                                "w9_ok",
                                "workspace_edit",
                                {
                                    "path": "docs/plan.md",
                                    "old_text": "item two",
                                    "new_text": "item TWO",
                                    "expected_sha256": sha,
                                },
                            ),
                        ),
                        usage=make_usage(),
                    )

                llm = ScriptedLLM([
                    LLMResponse(
                        text="",
                        tool_calls=(
                            ToolCall("s1", "tool_search", {"query": "workspace list read glob search create edit", "limit": 10}),
                        ),
                        usage=make_usage(),
                    ),
                    LLMResponse(
                        text="",
                        tool_calls=(
                            ToolCall("w1", "workspace_create", {"path": "docs/plan.md", "content": "item one\nitem two\n"}),
                            ToolCall("w2_dup", "workspace_create", {"path": "docs/plan.md", "content": "overwrite"}),
                            ToolCall("w3", "workspace_read", {"path": "docs/plan.md"}),
                            ToolCall("w3_scrub", "workspace_read", {"path": "leaked.txt"}),
                            ToolCall("w4", "workspace_glob", {"pattern": "**/*.md"}),
                            ToolCall("w5", "workspace_search", {"query": "item"}),
                        ),
                        usage=make_usage(),
                    ),
                    _step_edit,
                    LLMResponse(text="Workspace flow verified.", tool_calls=(), usage=make_usage()),
                ])

                with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                    turn = bundle.runtime.handle_user_message("Exercise workspace tools")
                    self.assertEqual(turn.reply_text, "Workspace flow verified.")
                    by_id = {
                        tr.call_id: tr
                        for msg in bundle.runtime.mmu.zone_c
                        if msg.role == "tool"
                        for tr in msg.tool_results
                    }

                    self.assertFalse(by_id["w1"].is_error)
                    self.assertTrue(by_id["w2_dup"].is_error)
                    self.assertIn("already exists", by_id["w2_dup"].output.lower())

                    self.assertFalse(by_id["w3"].is_error)
                    self.assertIn("item one", by_id["w3"].output)

                    self.assertFalse(by_id["w3_scrub"].is_error)
                    self.assertNotIn(secret_val, by_id["w3_scrub"].output)
                    self.assertIn(REDACTED, by_id["w3_scrub"].output)

                    glob_data = json.loads(by_id["w4"].output)
                    self.assertEqual(glob_data["matches"], ["docs/plan.md"])

                    search_data = json.loads(by_id["w5"].output)
                    self.assertEqual(len(search_data["matches"]), 2)

                    self.assertTrue(by_id["w6_bad_sha"].is_error)
                    self.assertIn("conflict", by_id["w6_bad_sha"].output.lower())
                    self.assertTrue(by_id["w7_ambig"].is_error)
                    self.assertIn("ambiguous", by_id["w7_ambig"].output.lower())
                    self.assertTrue(by_id["w8_missing"].is_error)
                    self.assertIn("not found", by_id["w8_missing"].output.lower())
                    self.assertFalse(by_id["w9_ok"].is_error)

                    self.assertEqual((ws / "docs" / "plan.md").read_text(encoding="utf-8"), "item one\nitem TWO\n")
            finally:
                if prev_env is None:
                    os.environ.pop("EVI_ROOT_API_KEY", None)
                else:
                    os.environ["EVI_ROOT_API_KEY"] = prev_env

    def test_workspace_blocks_escapes_symlinks_git_and_hidden_credentials(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            outside = base / "outside.txt"
            outside.write_text("OUTSIDE_SECRET", encoding="utf-8")
            outside_dir = base / "outside-dir"
            outside_dir.mkdir()
            (outside_dir / "escape.txt").write_text("ESCAPED", encoding="utf-8")

            # Seed protected entries and symlinks inside workspace.
            (ws / "visible.txt").write_text("ok\n", encoding="utf-8")
            (ws / ".git").mkdir()
            (ws / ".git" / "config").write_text("[core]\n", encoding="utf-8")
            (ws / ".creds").mkdir()
            (ws / ".creds" / "api.env").write_text("TOKEN=123\n", encoding="utf-8")
            (ws / ".env").write_text("SECRET=abc\n", encoding="utf-8")
            (ws / "private.pem").write_text("PEMDATA\n", encoding="utf-8")
            (ws / "link_out.txt").symlink_to(outside)
            (ws / "alias.txt").hardlink_to(outside)
            (ws / "link_dir").symlink_to(outside_dir)

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("s1", "tool_search", {"query": "workspace list read glob search create edit", "limit": 10}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall("ls", "workspace_list", {"path": "."}),
                        ToolCall("gl", "workspace_glob", {"pattern": "**/*"}),
                        ToolCall("sr", "workspace_search", {"query": "SECRET"}),
                        ToolCall("e_up", "workspace_read", {"path": "../outside.txt"}),
                        ToolCall("e_abs", "workspace_read", {"path": str(outside)}),
                        ToolCall("e_sym", "workspace_read", {"path": "link_out.txt"}),
                        ToolCall("e_alias", "workspace_read", {"path": "alias.txt"}),
                        ToolCall("e_symd", "workspace_read", {"path": "link_dir/escape.txt"}),
                        ToolCall("e_git", "workspace_read", {"path": ".git/config"}),
                        ToolCall("e_env", "workspace_read", {"path": ".env"}),
                        ToolCall("e_pem", "workspace_read", {"path": "private.pem"}),
                        ToolCall("e_creds", "workspace_create", {"path": ".creds/new.txt", "content": "x"}),
                        ToolCall("e_home", "workspace_create", {"path": "../evi-home/pwn.txt", "content": "x"}),
                    ),
                    usage=make_usage(),
                ),
                LLMResponse(text="All boundaries held.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                turn = bundle.runtime.handle_user_message("Test workspace security")
                self.assertEqual(turn.reply_text, "All boundaries held.")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }

                listed_names = [e["name"] for e in json.loads(by_id["ls"].output)["entries"]]
                self.assertEqual(listed_names, ["visible.txt"])

                globbed = json.loads(by_id["gl"].output)["matches"]
                self.assertEqual(globbed, ["visible.txt"])

                searched = json.loads(by_id["sr"].output)["matches"]
                self.assertEqual(searched, [])

                for cid in ("e_up", "e_abs", "e_sym", "e_alias", "e_symd", "e_git", "e_env", "e_pem", "e_creds", "e_home"):
                    self.assertTrue(by_id[cid].is_error, f"{cid} should have failed: {by_id[cid].output}")

                self.assertFalse((home / "pwn.txt").exists())
                self.assertFalse((ws / ".creds" / "new.txt").exists())


if __name__ == "__main__":
    unittest.main()
