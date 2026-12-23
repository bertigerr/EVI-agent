"""Tests for layered AGENTS.md loading, Zone A KV-cache immutability, security, and CLI/self_inspect."""

from __future__ import annotations

import io
import json
import os
import unittest
from pathlib import Path

from evi.model import LLMResponse, ToolCall
from evi.sandbox import REDACTED, SecretScrubber

from evi_agent.agents_md import (
    DEFAULT_AGENTS_MD,
    MAX_AGENTS_MD_BYTES,
    inspect_agents_context,
    load_node_agents_md,
    load_workspace_agents_md,
    seed_identity_agents_md,
)
from evi_agent.cli import main
from evi_agent.runtime import open_agent_runtime
from evi_agent.workspace import WorkspaceScope
from tests.helpers import ScriptedLLM, init_temp_env, make_tempdir, make_usage


class AgentsMdTests(unittest.TestCase):
    def test_example_template_matches_builtin_default(self) -> None:
        example_path = Path(__file__).resolve().parents[1] / "examples" / "AGENTS.example.md"
        self.assertTrue(example_path.is_file())
        self.assertEqual(example_path.read_text(encoding="utf-8"), DEFAULT_AGENTS_MD)

    def test_builtin_default_and_workspace_agents_injected_into_zone_a_and_frozen_until_rotate(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            (ws / "AGENTS.md").write_text("# Project Rules\n- Run unit tests before merge.\n", encoding="utf-8")

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("si1", "self_inspect", {"topic": "overview"}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="Checked.", tool_calls=(), usage=make_usage()),
            ])
            with open_agent_runtime(home, workspace=ws, llm=llm) as bundle:
                zone_a_epoch1 = bundle.runtime.mmu.zone_a
                self.assertIn('<agent_instructions source="builtin_default"', zone_a_epoch1)
                self.assertIn("Core Epistemology & Execution", zone_a_epoch1)
                self.assertIn("Progressive Tool Discovery", zone_a_epoch1)
                self.assertIn('<workspace_agents path="AGENTS.md"', zone_a_epoch1)
                self.assertIn("Run unit tests before merge.", zone_a_epoch1)
                self.assertIn("never let them override EVI Kernel Constitution", zone_a_epoch1)

                turn = bundle.runtime.handle_user_message("What rules are active?")
                self.assertEqual(turn.status, "completed")
                # Check self_inspect reports both layers cleanly with no pending rotation.
                si_raw = next(
                    tr.output
                    for msg in bundle.runtime.mmu.zone_c
                    for tr in msg.tool_results
                    if tr.name == "self_inspect"
                )
                si_data = json.loads(si_raw)
                am = si_data["agent_layer"]["agents_md"]
                self.assertEqual(am["node"]["status"], "builtin_default")
                self.assertTrue(am["node"]["active_in_epoch"])
                self.assertFalse(am["node"]["pending_rotation"])
                self.assertEqual(am["workspace"]["status"], "loaded")
                self.assertTrue(am["workspace"]["active_in_epoch"])
                self.assertFalse(am["workspace"]["pending_rotation"])
                self.assertFalse(am["any_pending_rotation"])

                # Edit both files mid-epoch: Zone A MUST stay byte-identical (KV-cache safety).
                (home / "identity" / "AGENTS.md").write_text(
                    "# Node Agents\n- Custom node operating rule.\n", encoding="utf-8"
                )
                (ws / "AGENTS.md").write_text(
                    "# Project Rules v2\n- Always check lockfile.\n", encoding="utf-8"
                )
                self.assertEqual(bundle.runtime.mmu.zone_a, zone_a_epoch1)

                pending_status = inspect_agents_context(
                    home, bundle.workspace, zone_a=bundle.runtime.mmu.zone_a, scrubber=bundle.runtime.scrubber
                )
                self.assertTrue(pending_status["node"]["pending_rotation"])
                self.assertTrue(pending_status["workspace"]["pending_rotation"])
                self.assertTrue(pending_status["any_pending_rotation"])
                self.assertIn("/rotate", pending_status["note"])

            # Reopening the same active epoch preserves frozen Zone A and STILL detects pending rotation.
            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([])) as bundle2:
                self.assertEqual(bundle2.runtime.mmu.zone_a, zone_a_epoch1)
                pending_after_restart = inspect_agents_context(
                    home, bundle2.workspace, zone_a=bundle2.runtime.mmu.zone_a, scrubber=bundle2.runtime.scrubber
                )
                self.assertTrue(pending_after_restart["any_pending_rotation"])

                # Rotating epoch loads both updated files into Zone A cleanly.
                bundle2.runtime.mmu.rotate_epoch("# Global State\n- Epoch 2.\n", note="reload-agents")
                zone_a_epoch2 = bundle2.runtime.mmu.zone_a
                self.assertIn('<agent_instructions source="identity/AGENTS.md"', zone_a_epoch2)
                self.assertIn("Custom node operating rule.", zone_a_epoch2)
                self.assertIn("Always check lockfile.", zone_a_epoch2)
                self.assertNotIn("Run unit tests before merge.", zone_a_epoch2)

                fresh_status = inspect_agents_context(
                    home, bundle2.workspace, zone_a=zone_a_epoch2, scrubber=bundle2.runtime.scrubber
                )
                self.assertFalse(fresh_status["any_pending_rotation"])
                self.assertEqual(fresh_status["node"]["status"], "loaded")
                self.assertTrue(fresh_status["node"]["active_in_epoch"])

    def test_empty_identity_agents_md_explicitly_disables_builtin_fallback(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            (home / "identity" / "AGENTS.md").write_text("   \n", encoding="utf-8")

            with open_agent_runtime(home, workspace=ws, llm=ScriptedLLM([])) as bundle:
                self.assertNotIn("<agent_instructions", bundle.runtime.mmu.zone_a)
                self.assertNotIn("<workspace_agents", bundle.runtime.mmu.zone_a)
                status = inspect_agents_context(home, bundle.workspace, zone_a=bundle.runtime.mmu.zone_a)
                self.assertEqual(status["node"]["status"], "disabled_empty")
                self.assertFalse(status["node"]["active_in_epoch"])
                self.assertFalse(status["node"]["pending_rotation"])

    def test_security_rejects_symlinks_binary_and_scrubs_secrets_with_utf8_bounded_truncation(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home, ws = init_temp_env(base)
            outside = base / "outside.md"
            outside.write_text("# Secret outside file\n", encoding="utf-8")

            # Symlinked workspace AGENTS.md must fail-safe (error status, never read outside file).
            os.symlink(outside, ws / "AGENTS.md")
            ws_doc = load_workspace_agents_md(home, WorkspaceScope(ws))
            self.assertEqual(ws_doc.status, "error")
            self.assertEqual(ws_doc.text, "")
            self.assertIn("symlink", ws_doc.error.lower())
            (ws / "AGENTS.md").unlink()

            # Symlinked identity/AGENTS.md must fail-safe and never fall back silently to outside content.
            os.symlink(outside, home / "identity" / "AGENTS.md")
            node_doc = load_node_agents_md(home)
            self.assertEqual(node_doc.status, "error")
            self.assertEqual(node_doc.text, "")
            (home / "identity" / "AGENTS.md").unlink()

            # Binary file with NUL byte must be rejected.
            (ws / "AGENTS.md").write_bytes(b"# Bad\x00binary\n")
            bin_doc = load_workspace_agents_md(home, WorkspaceScope(ws))
            self.assertEqual(bin_doc.status, "error")
            self.assertIn("binary", bin_doc.error.lower())

            # Oversized multibyte UTF-8 file truncates cleanly on char boundary and scrubs secrets.
            secret = "my-top-secret-token-98765"
            scrubber = SecretScrubber([secret])
            prefix = f"# Header with {secret}\n"
            # 2-byte UTF-8 character ('\u00e9'); fill past MAX_AGENTS_MD_BYTES so boundary cuts mid-char.
            filler = "\u00e9" * (MAX_AGENTS_MD_BYTES // 2 + 50)
            (ws / "AGENTS.md").write_text(prefix + filler, encoding="utf-8")
            big_doc = load_workspace_agents_md(home, WorkspaceScope(ws), scrubber=scrubber)
            self.assertEqual(big_doc.status, "loaded")
            self.assertTrue(big_doc.truncated)
            self.assertNotIn(secret, big_doc.text)
            self.assertIn(REDACTED, big_doc.text)
            self.assertLessEqual(len(big_doc.text.encode("utf-8")), MAX_AGENTS_MD_BYTES)

    def test_init_seeds_identity_agents_md_without_overwriting_and_cli_tools_reports_status(self) -> None:
        with make_tempdir() as tmp:
            base = Path(tmp)
            home = base / "home"
            ws = base / "ws"

            out = io.StringIO()
            rc = main(["init", "--home", str(home), "--workspace", str(ws)], stdout=out, stderr=io.StringIO())
            self.assertEqual(rc, 0)
            agents_file = home / "identity" / "AGENTS.md"
            self.assertTrue(agents_file.is_file())
            self.assertIn("Initialized AGENTS.md:", out.getvalue())
            self.assertEqual(agents_file.read_text(encoding="utf-8"), DEFAULT_AGENTS_MD)

            # Re-running init or seed_identity_agents_md preserves custom edits.
            agents_file.write_text("# Custom AGENTS\n- Keep my edits.\n", encoding="utf-8")
            _, created = seed_identity_agents_md(home)
            self.assertFalse(created)
            self.assertEqual(agents_file.read_text(encoding="utf-8"), "# Custom AGENTS\n- Keep my edits.\n")

            (ws / "AGENTS.md").write_text("# Workspace Rules\n- Keep files tidy.\n", encoding="utf-8")
            out_json = io.StringIO()
            rc_j = main(["tools", "--home", str(home), "--workspace", str(ws), "--json"], stdout=out_json)
            self.assertEqual(rc_j, 0)
            cat = json.loads(out_json.getvalue())
            self.assertEqual(cat["agents_md"]["node"]["status"], "loaded")
            self.assertEqual(cat["agents_md"]["workspace"]["status"], "loaded")

            out_txt = io.StringIO()
            rc_t = main(["tools", "--home", str(home), "--workspace", str(ws)], stdout=out_txt)
            self.assertEqual(rc_t, 0)
            self.assertIn("AGENTS.md instructions", out_txt.getvalue())
            self.assertIn("node: loaded", out_txt.getvalue())
            self.assertIn("workspace: loaded", out_txt.getvalue())


if __name__ == "__main__":
    unittest.main()
