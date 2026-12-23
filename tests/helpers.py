"""Shared offline test fixtures (ScriptedLLM, temp homes/workspaces/workbenches, fake CLI harnesses)."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from evi.config import init_evi_home, mount_workbench
from evi.model import LLMRequest, LLMResponse, UsageStats


class ScriptedLLM:
    """Deterministic offline LLM client recording every LLMRequest it receives."""

    def __init__(self, responses: Sequence[LLMResponse | Callable[[LLMRequest], LLMResponse]]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError(f"ScriptedLLM ran out of responses on call #{len(self.requests)}")
        nxt = self._responses.pop(0)
        if callable(nxt):
            return nxt(request)
        return nxt


def make_usage(in_tok: int = 120, out_tok: int = 40) -> UsageStats:
    return UsageStats.compute(
        input_tokens=in_tok,
        cached_tokens=None,
        output_tokens=out_tok,
        context_window_tokens=200_000,
        reported=True,
    )


def init_temp_env(base: Path) -> tuple[Path, Path]:
    """Create isolated temporary EVI_HOME and separate workspace under `base`."""
    home = base / "evi-home"
    workspace = base / "workspace"
    init_evi_home(home)
    workspace.mkdir(parents=True, mode=0o700)
    return home, workspace


def create_workbench(
    base: Path,
    *,
    wb_id: str = "demo",
    sandbox: str = "bwrap",
    default_profile: str = "surgical_code",
    mount_in_home: Path | None = None,
) -> Path:
    """Create a disposable external workbench directory outside EVI_HOME."""
    wb_dir = base / f"wb-{wb_id}"
    wb_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (wb_dir / "workbench.toml").write_text(
        f'[workbench]\nid = "{wb_id}"\nname = "{wb_id}"\ndefault_profile = "{default_profile}"\n\n'
        f'[security]\nsandbox = "{sandbox}"\n',
        encoding="utf-8",
    )
    if mount_in_home is not None:
        mount_workbench(mount_in_home, wb_dir)
    return wb_dir


def create_fake_harness_script(path: Path, *, mode: str = "ok") -> Path:
    """Create a local executable Python fixture simulating a CLI coding harness (NDJSON output)."""
    if mode == "ok":
        body = (
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "prompt = sys.argv[-1] if len(sys.argv) > 1 else ''\n"
            "print(json.dumps({\n"
            "    'session_id': 'fake_sid_001',\n"
            "    'result': f'FAKE_HARNESS_OK: {prompt[:80]}',\n"
            "    'usage': {'input_tokens': 25, 'output_tokens': 12},\n"
            "    'cost_usd': 0.001,\n"
            "}), flush=True)\n"
        )
    elif mode == "fail":
        body = (
            f"#!{sys.executable}\n"
            "import sys\n"
            "sys.stderr.write('FAKE_HARNESS_ERROR: simulated failure\\n')\n"
            "sys.exit(2)\n"
        )
    elif mode == "slow":
        body = (
            f"#!{sys.executable}\n"
            "import json, time\n"
            "print(json.dumps({'session_id': 'fake_sid_slow', 'text': 'working'}), flush=True)\n"
            "time.sleep(30)\n"
        )
    else:
        raise ValueError(f"Unknown fake harness mode: {mode!r}")

    path.write_text(body, encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)
    return path


def append_kernel_toml(home: Path, snippet: str) -> None:
    cfg = home / "kernel.toml"
    raw = cfg.read_text(encoding="utf-8")
    cfg.write_text(raw.rstrip() + "\n\n" + snippet.strip() + "\n", encoding="utf-8")
    os.chmod(cfg, 0o600)


def make_tempdir() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="evi-agent-test-")
