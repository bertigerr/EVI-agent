# EVI-agent

Standalone single-agent layer built on **EVI Core** (1.1.0+) using Python 3.12+ stdlib only.

EVI-agent keeps one persistent `KernelRuntime` owner (no agent hierarchies), preserves EVI Core's configuration, `default_extensions()`, secret scrubbing, egress guards, and worker isolation, and adds:

1. **Per-runtime progressive tool disclosure (`tool_search`)**
   - One always-on `tool_search(query, limit?)` tool over a compact per-runtime registry.
   - Deferred native extensions remain hidden (`ToolExtension.spec_fn` returns `None`) until `tool_search` matches and reveals them for the active `input_event`.
   - Multiple searches within one turn union their revealed tools; all revealed tools expire automatically on the next user message.
   - Empty, generic, or unknown queries reveal nothing.
   - Permissions are checked before revealing and re-checked on invocation; same-batch bypasses are blocked by Core's per-step allowlist snapshot and handler checks.
   - Approved mounted workbench skills (`policy == "allow"`) are searchable through `tool_search` and executed through Core's existing `skill_run` syscall (which enforces `security.skill_policies`, bwrap sandboxing, and broker rules).

2. **Standalone offline workspace tools**
   - Works without mounting any workbench, scoped to a dedicated workspace (default `~/evi`, configure with `EVI_WORKSPACE` or override with `--workspace` per command).
   - Rejects any overlap with `EVI_HOME` and refuses symlinked roots, path traversal, symlinks on any path component, `.git`, `.creds`, `.env*`, key/credential files, and protected directories.
   - Deferred workspace tools:
     - `workspace_list` — bounded single-level directory listing
     - `workspace_read` — bounded UTF-8 file read with line numbers and SHA-256 digest
     - `workspace_glob` — bounded glob file search (`*`, `?`, `**`)
     - `workspace_search` — bounded literal/regex UTF-8 text search
     - `workspace_create` — atomic `O_CREAT | O_EXCL | O_NOFOLLOW` creation (no silent overwrite)
     - `workspace_edit` — exact match + optional `expected_sha256` conflict check + atomic replace
     - `workspace_shell` — available only with `security.bash_mode = "bwrap"`; runs against an offline, read-only copy. Explicitly enabled host commands still use Core’s stock `bash` tool and budget checks

3. **Offline attachment and text artifact tools**
   - `attachment_list` — list stored `att_...` attachments and `art_...` artifacts via Core's `evi.skill_io`
   - `attachment_read` — read verified plain UTF-8 text attachments/artifacts by ID (rejects binary/tampered files; scrubs secrets)
   - `artifact_create` — create validated, secret-scanned UTF-8 text artifacts through Core's `evi.skill_io.collect_outbox`

4. **Opt-in CLI harness sessions**
   - `harness_list` — inspect configured CLI harnesses (`codex`, `claude_code`, `pi`, `agy`, or custom harnesses in `kernel.toml`), enabled/installed status, opt-in profiles, and mounted workbenches. Always reports `auth_status = "unverified"` (binary presence never implies authentication).
   - `harness_run` — revealed only when at least one CLI harness is enabled + installed with an opt-in profile, a target workbench is mounted, and the runtime is long-lived (not one-shot `cli:chat`).
   - Routes exclusively through Core's `ProcessManager.spawn(...)` and is marked `egress=True` so Core's `EgressGate` applies when `[decision].mode != "off"`.
   - Returns a task handle (`pid`) managed through Core's stock `proc_ctl(pid, action, payload?)` (`status`, `result`, `steer`, `resume`, `kill`).

## Installation (Local EVI Core)

EVI-agent depends only on Python 3.12+ stdlib and a local `evi-core` checkout. Run these commands from EVI-agent with EVI-core in the same parent directory. The supplied uv source pins Core to this local checkout. Do not fetch a similarly named package from PyPI.

```bash
uv sync --offline  # requires a cached build backend
.venv/bin/evi-agent tools --home "$HOME/.evi" --query "workspace edit"
```

For a Python environment that already includes hatchling:

```bash
# Editable install from sibling checkouts without external PyPI packages:
pip install --no-index --no-build-isolation --no-deps -e ../EVI-core -e .
```

Or run directly from source without installing:

```bash
PYTHONPATH=src:../EVI-core/src python3.12 -m evi_agent --help
```

## CLI Usage

`init` creates local state and a workspace, not a model account. For chat, run `evi setup --home /path/to/evi-home --no-chat` first or pass the `--home` of an already configured, stopped Core node. The workspace path passed to `init` is not persisted; use `EVI_WORKSPACE` or pass `--workspace` on each launch.

```bash
# 1. Initialize EVI_HOME and a separate workspace
evi-agent init --home /path/to/evi-home --workspace /path/to/workspace

# 2. Inspect available tools, skills, and harnesses offline (no LLM call)
evi-agent tools --home /path/to/evi-home --workspace /path/to/workspace
evi-agent tools --home /path/to/evi-home --workspace /path/to/workspace --query "workspace edit" --json

# 3. Standalone chat (single-turn or interactive REPL)
evi-agent chat --home /path/to/evi-home --workspace /path/to/workspace "Summarize workspace notes"
evi-agent chat --home /path/to/evi-home --workspace /path/to/workspace

# 4. Long-lived runtime for CLI harness sessions (and optional EVI UI API)
evi-agent up --home /path/to/evi-home --workspace /path/to/workspace
evi-agent up --home /path/to/evi-home --workspace /path/to/workspace --ui --ui-port 7700
```

When `evi-agent up` is running, `evi-agent chat` against the same `--home` forwards turns to its owner via Core’s SQLite inbox/delivery IPC. Omit `--workspace` when attaching; the service owns the workspace. A stock `evi up` service does not provide Agent tools.

## Using CLI Harnesses Alongside Offline Tools

- Keep everyday file drafting, reading, search, and text artifact generation inside the standalone workspace (`workspace_*`, `attachment_*`, `artifact_create`) — these work offline with no mounted project and no shell access.
- When you want to run an independent CLI coding harness against a project:
  1. Mount the target project as an EVI workbench (`evi workbench mount /path/to/project`).
  2. Explicitly opt in by setting `enabled = true` under `[harnesses.<name>]` and binding a `[profiles.<name>]` in `$EVI_HOME/kernel.toml`.
  3. Run a long-lived runtime (`evi-agent up` or interactive `evi-agent chat`).
  4. The agent discovers `harness_run` via `tool_search`, starts a scoped session with explicit `workbench`, `profile`, and `brief`, and monitors/steers/reads results/kills it through Core's `proc_ctl`.

### Stock Restrictions & Optional UI Scope

- **Stock Core defaults remain intact:** `security.bash_mode = "disabled"`, all stock CLI harnesses have `enabled = false`, and `sandbox = "local"` workbenches require explicit opt-in in `security.trusted_local_workers`.
- **Authentication is never inferred:** `harness_list` and `evi-agent tools` check for a local executable, not its license, sandbox compatibility, or credentials; they always mark authentication as `unverified`.
- **One-shot `cli:chat` cannot spawn harnesses:** background harness sessions require a long-lived owner (`evi-agent up` or interactive REPL) so tasks are not immediately interrupted on exit.
- **Optional `--ui` scope:** `evi-agent up --ui` reuses Core's `evi_adapters.ui_http.serve_ui` directly over the live EVI-agent runtime on `127.0.0.1` with ephemeral `0600` Bearer token authentication (`runtime/ui.token`). Chat turns sent via the UI API use the same progressive disclosure and agent extensions. Core's UI terminal and browser relays remain disabled (`enable_terminal=False`, `browser_cdp_url=""`), Telegram polling is not started by `evi-agent up`, and Core's `/api/v1/files/*` endpoints remain scoped to mounted workbenches.
- **No external providers faked:** MCP servers, browser automation, and background schedulers are intentionally omitted rather than stubbed.

## Running Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:../EVI-core/src python3.12 -B -m unittest discover -s tests -v
```
