"""EVI-agent: single persistent agent layer over EVI Core with progressive tool disclosure."""

from evi_agent.disclosure import TOOL_SEARCH_SPEC, DeferredTool, DisclosureRegistry
from evi_agent.harnesses import HarnessStatus, discover_harnesses
from evi_agent.native_cli import (
    NativeCLIConfig,
    NativeProfileConfig,
    NativeSessionManager,
    load_native_config,
)
from evi_agent.runtime import (
    AgentRuntimeBundle,
    build_agent_extensions,
    offline_tool_catalog,
    open_agent_runtime,
)
from evi_agent.workspace import (
    WorkspaceScope,
    default_workspace_path,
    resolve_workspace,
)

__version__ = "0.1.0"

__all__ = [
    "TOOL_SEARCH_SPEC",
    "AgentRuntimeBundle",
    "DeferredTool",
    "DisclosureRegistry",
    "HarnessStatus",
    "NativeCLIConfig",
    "NativeProfileConfig",
    "NativeSessionManager",
    "WorkspaceScope",
    "__version__",
    "build_agent_extensions",
    "default_workspace_path",
    "discover_harnesses",
    "load_native_config",
    "offline_tool_catalog",
    "open_agent_runtime",
    "resolve_workspace",
]
