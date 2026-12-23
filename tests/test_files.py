"""Tests for offline attachment reading and validated text artifact creation via Core's skill_io."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from evi import skill_io
from evi.model import LLMResponse, ToolCall
from evi.sandbox import REDACTED

from evi_agent.runtime import open_agent_runtime
from tests.helpers import ScriptedLLM, init_temp_env, make_tempdir, make_usage


class AttachmentAndArtifactTests(unittest.TestCase):
    def test_attachment_read_artifact_create_and_safety_checks(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            secret_val = "sk-test-attachment-secret-554433"
            prev_env = os.environ.get("EVI_ROOT_API_KEY")
            os.environ["EVI_ROOT_API_KEY"] = secret_val
            try:
                att_ids: dict[str, str] = {}

                def _step_files(req) -> LLMResponse:
                    return LLMResponse(
                        text="",
                        tool_calls=(
                            ToolCall("f_list", "attachment_list", {"kind": "all"}),
                            ToolCall("f_txt", "attachment_read", {"file_id": att_ids["txt"]}),
                            ToolCall("f_bin", "attachment_read", {"file_id": att_ids["png"]}),
                            ToolCall("f_art_ok", "artifact_create", {"filename": "summary.md", "content": "# Summary\nAll good.\n"}),
                            ToolCall("f_art_sec", "artifact_create", {"filename": "leak.md", "content": f"key={secret_val}\n"}),
                            ToolCall("f_art_ext", "artifact_create", {"filename": "script.py", "content": "print(1)\n"}),
                        ),
                        usage=make_usage(),
                    )

                llm = ScriptedLLM([
                    LLMResponse(
                        text="",
                        tool_calls=(ToolCall("s1", "tool_search", {"query": "attachment artifact read create"}),),
                        usage=make_usage(),
                    ),
                    _step_files,
                    LLMResponse(text="Files processed.", tool_calls=(), usage=make_usage()),
                ])

                with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                    rec_txt = skill_io.store_attachment(
                        home,
                        bundle.runtime.db,
                        filename="notes.txt",
                        data=f"line one\nsecret={secret_val}\n".encode(),
                        mime="text/plain",
                        source="test",
                    )
                    rec_png = skill_io.store_attachment(
                        home,
                        bundle.runtime.db,
                        filename="photo.png",
                        data=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
                        mime="image/png",
                        source="test",
                    )
                    att_ids["txt"] = rec_txt.id
                    att_ids["png"] = rec_png.id

                    turn = bundle.runtime.handle_user_message("Inspect attachments and emit summary artifact")
                    self.assertEqual(turn.reply_text, "Files processed.")

                    by_id = {
                        tr.call_id: tr
                        for msg in bundle.runtime.mmu.zone_c
                        if msg.role == "tool"
                        for tr in msg.tool_results
                    }

                    listed = json.loads(by_id["f_list"].output)["files"]
                    self.assertEqual({f["id"] for f in listed}, {rec_txt.id, rec_png.id})

                    self.assertFalse(by_id["f_txt"].is_error)
                    txt_data = json.loads(by_id["f_txt"].output)
                    self.assertIn("line one", txt_data["content"])
                    self.assertNotIn(secret_val, txt_data["content"])
                    self.assertIn(REDACTED, txt_data["content"])

                    self.assertTrue(by_id["f_bin"].is_error)
                    self.assertIn("plain-text", by_id["f_bin"].output.lower())

                    self.assertFalse(by_id["f_art_ok"].is_error)
                    art_info = json.loads(by_id["f_art_ok"].output)["artifact"]
                    self.assertTrue(art_info["id"].startswith("art_"))
                    art_rec, art_bytes = skill_io.read_artifact_bytes(home, bundle.runtime.db, art_info["id"])
                    self.assertEqual(art_rec.name, "summary.md")
                    self.assertEqual(art_bytes.decode("utf-8"), "# Summary\nAll good.\n")

                    # Secret in text artifact must be rejected by Core's collect_outbox.
                    self.assertTrue(by_id["f_art_sec"].is_error)
                    self.assertIn("secret", by_id["f_art_sec"].output.lower())

                    # Disallowed extension rejected.
                    self.assertTrue(by_id["f_art_ext"].is_error)
            finally:
                if prev_env is None:
                    os.environ.pop("EVI_ROOT_API_KEY", None)
                else:
                    os.environ["EVI_ROOT_API_KEY"] = prev_env

    def test_tampered_attachment_fails_integrity_check(self) -> None:
        with make_tempdir() as tmp:
            home, ws = init_temp_env(Path(tmp))
            att_id_box: list[str] = []

            llm = ScriptedLLM([
                LLMResponse(
                    text="",
                    tool_calls=(ToolCall("s1", "tool_search", {"query": "attachment read"}),),
                    usage=make_usage(),
                ),
                lambda _req: LLMResponse(
                    text="",
                    tool_calls=(ToolCall("r1", "attachment_read", {"file_id": att_id_box[0]}),),
                    usage=make_usage(),
                ),
                LLMResponse(text="Integrity error detected.", tool_calls=(), usage=make_usage()),
            ])

            with open_agent_runtime(home, workspace=ws, llm=llm, owner="agent") as bundle:
                rec = skill_io.store_attachment(
                    home,
                    bundle.runtime.db,
                    filename="clean.txt",
                    data=b"original\n",
                    mime="text/plain",
                    source="test",
                )
                att_id_box.append(rec.id)
                _r, stored_path = skill_io.get_file(home, bundle.runtime.db, rec.id)
                stored_path.write_text("tampered\n", encoding="utf-8")

                turn = bundle.runtime.handle_user_message("Read tampered attachment")
                self.assertEqual(turn.reply_text, "Integrity error detected.")
                by_id = {
                    tr.call_id: tr
                    for msg in bundle.runtime.mmu.zone_c
                    if msg.role == "tool"
                    for tr in msg.tool_results
                }
                self.assertTrue(by_id["r1"].is_error)
                self.assertIn("integrity", by_id["r1"].output.lower())


if __name__ == "__main__":
    unittest.main()
