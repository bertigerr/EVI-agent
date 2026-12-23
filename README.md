# EVI-agent

Standalone single-agent layer built on **EVI Core** (1.1.0+) using Python 3.12+ stdlib only.

One persistent `KernelRuntime` owns goals, memory, and final decisions (never a multi-agent hierarchy). EVI-agent preserves EVI Core's configuration, `default_extensions()`, secret scrubbing, egress guards, Telegram polling, CLI IPC, UI API, and worker isolation, and adds:

1. **Per-runtime progressive tool disclosure (`tool_search`)**
   - One always-on `tool_search(query, limit?)` tool over a compact per-runtime registry.
   - Deferred native extensions remain hidden (`ToolExtension.spec_fn` returns `None`) until `tool_search` matches and reveals them for the active `input_event`.
   - Multiple searches within one turn union their revealed tools; all revealed tools expire automatically on the next user message.
   - Empty, generic, or unknown queries reveal nothing.
   - Permissions are checked before revealing and re-checked on invocation; same-batch bypasses are blocked by Core's per-step allowlist snapshot and handler checks.
   - Approved mounted workbench skills (`policy == "allow"`) are searchable through `tool_search` and executed through Core's existing `skill_run` syscall.

2. **Standalone offline workspace tools**
   - Works without mounting any workbench, scoped to a dedicated workspace (default `~/evi`, configure with `EVI_WORKSPACE` or override with `--workspace` per command).
   - Rejects overlap with `EVI_HOME`, symlinked roots, path traversal, symlinks on any component, `.git`, `.creds`, `.env*`, key/credential files, and protected directories.
   - Deferred tools: `workspace_list`, `workspace_read`, `workspace_glob`, `workspace_search`, `workspace_create`, `workspace_edit`, `workspace_shell` (`bwrap` only).

3. **Offline attachment and text artifact tools**
   - `attachment_list`, `attachment_read`, `artifact_create` over Core's `evi.skill_io`.

4. **Two distinct CLI delegation paths (no automatic fallback)**
   - **Core isolated harnesses (`harness_list`, `harness_run` + Core `proc_ctl`)**: unchanged Core `ProcessManager.spawn(...)` path with `bwrap` isolation and `kernel.toml` `[harnesses.*]` / `[profiles.*]`.
   - **Opt-in host-trusted native CLI sessions (`native_cli_status`, `native_cli_run`, `native_cli_continue`, `native_cli_ctl`)**: real native CLI runners for `codex`, `claude_code`, `pi`, `omp`, and `agy`, configured separately per-`EVI_HOME` in `$EVI_HOME/agent.toml` (disabled by default).

5. **Deferred read-only advisory tools (`advisor` and `cross_check`)**
   - Searchable via `tool_search` as `advisor`, `adviser`, `/advisor`, `/adviser`, `cross_check`, and `/cross-check`.
   - Backed by the same native CLI runner, requesting a fresh read-only review with explicitly selected, operator-approved profiles and independent comparison across >=2 distinct approved profiles with no shared dialogue.

6. **Layered `AGENTS.md` operating instructions (Zone A, KV-cache safe)**
   - **Node layer (`$EVI_HOME/identity/AGENTS.md`):** operator-owned operating contract next to `SOUL.md` and `USER.md`. Seeded by `evi-agent init` from `examples/AGENTS.example.md` (never overwrites existing edits); uses the built-in default when absent, or disables injection when explicitly empty. Supported by `evi reflect` diff staging/approval.
   - **Workspace layer (`<workspace>/AGENTS.md`):** optional project-specific rules read safely (no symlinks, regular UTF-8 only, 32,000-byte boundary truncation, scrubbed via `SecretScrubber`) and explicitly framed so it can never override Core Constitution, security boundaries, egress guards, or approval gates.
   - Injected into Core's frozen Zone A at epoch boot/rotation via `KernelExtensions.extra_zone_a`, keeping KV-cache prefixes intact; `self_inspect` and `evi-agent tools` report load status and whether on-disk edits are pending `/rotate`.

## Installation (Local EVI Core)

EVI-agent depends only on Python 3.12+ stdlib and a local `evi-core` checkout. Run from `EVI-agent/` with `EVI-core/` as a sibling directory. The supplied uv source pins Core to this local checkout. Do not fetch a similarly named package from PyPI.

```bash
uv sync --frozen --offline  # requires a cached build backend
source .venv/bin/activate
```

Alternatively, in a Python environment that already includes hatchling:

```bash
pip install --no-index --no-build-isolation --no-deps -e ../EVI-core -e .
```

Or run directly from source without installing:

```bash
PYTHONPATH=src:../EVI-core/src python3.12 -m evi_agent --help
```

## Using Standard `evi-app` (Activation & Rollback)

EVI-agent does **not** fork `evi-app` or run a duplicate service. It ships a console entry point `evi-app-agent` that delegates to `evi_agent.cli:main` and matches the stock `evi-app` launcher's process recognition (`_is_evi_cmd` checks for `evi-app` in process cmdline), supporting:

- `evi-app` / `evi-app start` / `evi-app stop` / `evi-app status` / `evi-app restart`
- `--personal` and `--work` preceding `up`
- explicit `--home DIR`, `--api-port`, `--ui-port`, `--verbose`, and `EVI_WORKSPACE`
- stock Telegram polling + `telegram_owner` validation when `[channels.telegram].enabled = true`
- stock CLI IPC (`evi chat`, `evi ps`, `evi-agent chat`, etc. attaching to `owner="service"`)
- stock hardened loopback UI API (`enable_terminal=False`, `browser_cdp_url=""`; no extra unsafe UI capabilities)

### Activate with plain `evi-app`

Use a configured node. For a new node, complete `evi setup --home /path/to/evi-home --no-chat` first; `evi-agent init` alone does not configure a model account. Use the same Core revision as your node. Activating the environment does not change a running service. Starting the stock launcher can replace the existing service for that home, so wait for active work to finish.

```bash
# Inspect or apply EVI_BIN / EVI_PYTHON (and optional EVI_WORKSPACE) in your current shell:
eval "$(evi-agent launcher-env --workspace "$HOME/evi")"

# Then use plain evi-app normally:
evi-app --personal
# Or, on the work node:
# evi-app --work --api-port 7701 --ui-port 8788 --verbose
# From another terminal, with the same profile:
# evi-app status --personal
# evi-app stop --personal
```

Or export the hooks manually in your shell profile:

```bash
export EVI_BIN="/path/to/venv/bin/evi-app-agent"
export EVI_PYTHON="/path/to/venv/bin/python"
export EVI_WORKSPACE="$HOME/evi"
```

### Roll back to stock EVI Core

```bash
evi-app stop --personal  # use the same profile as at startup
eval "$(evi-agent launcher-env --unset)"
# Plain `evi-app` now launches stock `evi` again.
```

## Opt-In Host-Trusted Native CLI Sessions (`$EVI_HOME/agent.toml`)

Core's isolated `harness_run` / `proc_ctl` path remains intact and cannot use host network/auth formats under `bwrap`. When you explicitly want EVI to call local userland CLIs (`codex`, `claude_code`, `pi`, `omp`, `agy`) with your local account login:

1. Copy `examples/agent.example.toml` to `$EVI_HOME/agent.toml` (outside the workspace) and lock permissions:
   ```bash
   node="$HOME/.evi"  # or the chosen work/custom node
   test ! -e "$node/agent.toml" && install -m 600 examples/agent.example.toml "$node/agent.toml"
   ```
2. Set `enabled = true` in `[native_cli]` **and** in each desired profile. Review the model, billing plan, target and account for each node separately. No profile in the example is enabled by default.
3. Preview discovery offline: `evi-agent tools --home "$node" --query "/cross-check"`. One approved profile is enough for `advisor`; `cross_check` needs at least two distinct configurations sharing a permitted target. The workspace must exist. Codex retains its normal Git trust check: use a trusted checkout as the workspace or declare a named target under `[native_cli.targets]`.

### OMP Neon High Example

```toml
[native_cli]
enabled = true
allow_workspace = true

[native_cli.profiles.omp_neon_high]
cli = "omp"
enabled = true
executable = "omp"
model = "google-ai-ultra/gemini-4-neon"
reasoning_effort = "high"
access = "read_only"
trusted_account = true
targets = ["workspace"]
allow_advisor = true
```

This invokes `omp` without a shell using `--model google-ai-ultra/gemini-4-neon --thinking high` and read-only tools (`--no-tools --tools read,grep,glob`).

### Host Security Boundaries & Limitations

- **Cwd is NOT a sandbox:** native CLI sessions run directly on the host under your OS user account with network access. The target selects the starting directory; it cannot constrain what a native CLI reads, transmits or persists. Read-only mode selects restrictive CLI flags, not OS isolation. CLI settings, login state and project configuration must be trusted. Keep profiles `access = "read_only"` by default; only opt a profile into `access = "edit"` when you want scoped editing (and never permission-bypass flags).
- **No automatic fallback:** disabled by default; `harness_run` and `native_cli_run` never fall back to each other.
- **Core mount trust boundaries:** EVI-agent refuses any native target overlapping `EVI_HOME`, any sensitive directory (`.creds`, `.ssh`, `.git`, etc.), any Core `bwrap` or `docker` mounted workbench, or any `local` mounted workbench not explicitly listed in Core's `[security].trusted_local_workers`.
- **Minimal environment, no credential copying:** API key/token/secret environment variables are never inherited. Provider `HOME` (for local CLI login) is passed only when `trusted_account = true`; otherwise a private temporary `HOME` is used for the lifetime of the session. A trusted home can contain paid API credentials. Login and billing cannot be inferred by EVI.
- **No option or `@file` injection:** all subprocess calls use `shell=False` with validated argv, `--` option termination (stdin for `codex`, a dedicated `--print` argument for `agy`), and neutralization of leading `@` / `-` prompt arguments.
- **Egress guard:** `native_cli_run`, `native_cli_continue`, `advisor`, and `cross_check` are all marked `egress=True` and reject `brief_path` / file indirection so Core can apply its egress policy to the explicit prompt when decision mode is enabled. This does not inspect network traffic or files read inside a native CLI.
- **Auth is never inferred:** status reports `auth_status = "unverified"`.
- **Async & cleanup:** async native jobs are bounded (`max_concurrent_jobs`), managed via `native_cli_ctl` (`list`, `status`, `result`, `cancel`), forbidden in one-shot `cli:chat`, never touch Core SQLite from worker threads, and kill process groups cleanly on timeout, cancel, or runtime close.
- **Explicit EVI-owned continuation handles:** `native_cli_continue` only accepts runtime-issued `nsess_*` handles bound to their original `(profile, target, access)` and never uses `--last` or `--continue` or secretly replays prior prompts:
  - `claude_code`: uses EVI-generated `--session-id <uuid>` and `--resume <uuid>`.
  - `pi`, `omp`: uses EVI-owned `--session-dir` under `$EVI_HOME/runtime/native_sessions/` and `--session-id <uuid>`.
  - `codex`: resumable via `codex exec resume <thread_id>` only when Codex emits a validated thread/session ID.
  - `agy`: resumable via `--conversation <id>` only when `agy` emits a validated conversation/session ID; read-only mode relies on `--mode plan --sandbox`.

Changing the profile or its target requires a new session. Handles and jobs are local to the current runtime. Shutdown discards handles and removes EVI-managed temporary session directories; provider histories may still exist in a trusted home or on the provider's servers.

## Read-Only `advisor` and `cross_check`

These are deferred tools, not shell commands or automatic background reviewers. Slash spellings are search aliases. EVI calls `tool_search` first, then invokes a revealed tool in the next model step. For example, with both profiles enabled and a trusted Git workspace:

```text
tool_search(query="/adviser")
advisor(profile="omp_neon_high", brief="Which tests would falsify this migration plan? ...")

tool_search(query="/cross-check")
cross_check(profiles=["omp_neon_high", "codex_review"], brief="Review the migration plan: ...")
```

Reviewers receive the same explicit brief, not the EVI conversation. Each result includes a profile, status and response or error. EVI compares them; it does not count votes. Long answers are shortened within the 12,000-character Core tool-result budget, with a truncation flag per affected reviewer.

- **`advisor`** (searchable via `tool_search` as `advisor`, `adviser`, `/advisor`, `/adviser`): runs one bounded, fresh, read-only call on an explicitly chosen approved profile with a supplied `brief`.
- **`cross_check`** (searchable via `tool_search` as `cross_check`, `/cross-check`): requires >=2 explicitly chosen distinct approved profiles, validates all profiles and target upfront, sends the same brief independently with no shared dialogue, and returns labeled responses and any partial failures so EVI synthesizes the final decision.

## Native session example

```text
tool_search(query="native cli omp")
native_cli_run(profile="omp_neon_high", prompt="Inspect the parser for regressions", async_run=true)
tool_search(query="native_cli_ctl")
native_cli_ctl(action="result", job_id="<returned job_id>")
tool_search(query="native_cli_continue")
native_cli_continue(session_handle="<returned session_handle>", prompt="Explain the first finding")
```

Omit `async_run` to wait synchronously. Continue only after completion and when `resumable` is true. Editing requires both an operator profile with `access = "edit"` and an explicit `mode="edit"` call. For isolation instead of a trusted host session, mount a workbench and configure Core's own `kernel.toml` harness/profile; use `harness_run` and `proc_ctl` rather than native tools.

## CLI Usage

```bash
evi-agent init --home /path/to/evi-home --workspace /path/to/workspace
evi-agent tools --home /path/to/evi-home --workspace /path/to/workspace --query "/cross-check" --json
evi-agent chat --home /path/to/evi-home --workspace /path/to/workspace "Summarize workspace notes"
evi-agent --personal up --ui --ui-port 7700
```

When `evi-agent up` is running, `evi-agent chat` against the same home uses the service over SQLite IPC. Omit `--workspace` when attaching; the service owns the workspace. A running stock `evi up` does not gain Agent tools by attaching a client.

## Running Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:../EVI-core/src python3.12 -B -m unittest discover -s tests -v
```
