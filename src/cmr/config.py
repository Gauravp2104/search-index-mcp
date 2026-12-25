"""Load MCP server definitions from LiveMCPBench's all_config.json.

all_config.json is a JSON *array* of entries like:
    {"name": "Fetch MCP Server", "category": "Discovery", "description": ...,
     "config": {"mcpServers": {"fetch": {"command": "uvx", "args": [...], "env": {...}}}}}

We also accept the standard Claude-Desktop shape {"mcpServers": {...}}.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from mcp import StdioServerParameters


@dataclass
class ServerSpec:
    key: str                      # unique id used to namespace tools, e.g. "fetch"
    params: StdioServerParameters
    display_name: str = ""
    category: str = ""
    description: str = ""
    meta: dict = field(default_factory=dict)


def _sandbox_args(args: list[str], fs_root: Path) -> list[str]:
    # Upstream grants some servers the whole disk ("/"); point them at our sandbox.
    return [str(fs_root) if a == "/" else a for a in args]


PY_MCP_PIN = "mcp<2"
_MCP_PIN_RE = re.compile(r"^mcp(\[[^\]]*\])?\s*[=<>~!]")  # "mcp==1.9.0", not "mcp-foo==1"


def _pin_python_mcp_sdk(command: str, args: list[str]) -> list[str]:
    """Make uvx-launched servers resolve the MCP SDK to 1.x.

    LiveMCPBench's Python servers were written against mcp 1.x but mostly declare
    an unpinned `mcp` dependency, so uvx now resolves mcp 2.x and they crash on
    import (FastMCP renamed, Server.list_prompts removed, ...). Leave a server
    alone if its config already pins mcp itself (e.g. sitemap: --with mcp==1.9.0).
    """
    if any(_MCP_PIN_RE.match(a) for a in args):
        return args
    if command == "uvx":
        return ["--with", PY_MCP_PIN, *args]
    if command == "uv" and args[:2] == ["tool", "run"]:
        return ["tool", "run", "--with", PY_MCP_PIN, *args[2:]]
    return args


# Per-server fixes for upstream entries that broke after the benchmark froze.
# Each value is applied to the *raw* config entry before anything else.
SERVER_OVERRIDES: dict[str, dict] = {
    # Later releases ship no console script ("does not provide any executables").
    "investor": {"args": ["--from", "investor-agent==1.1.0", "investor-agent"]},
    # uv's console-script launcher is a #!/bin/sh trampoline, and macOS SIP strips
    # DYLD_* vars when running /bin/sh, so cairo (via cairocffi) can't be found.
    # Start the entry point with python directly instead.
    "chess": {"args": ["--from", "mcp-chess", "python", "-c",
                       "from mcp_chess.server import main; main()"]},
    # Works with mcp 2.x on its latest release; keep it there (an older,
    # mcp<2-compatible release can't parse the config the latest one writes).
    # Also keep its notes/config out of $HOME, inside the sandbox.
    "basic-memory": {"no_mcp_pin": True,
                     "env": {"BASIC_MEMORY_CONFIG_DIR": "{fs_root}/.basic-memory",
                             "BASIC_MEMORY_HOME": "{fs_root}/basic-memory"}},
    # Pins mcp==1.9.0, which imports a pydantic internal removed in pydantic 2.12.
    "sitemap": {"args_prepend": ["--with", "pydantic<2.12"]},
}


def _native_lib_env() -> dict[str, str]:
    """On macOS, let uv-managed Pythons find Homebrew native libs (e.g. cairo)."""
    if sys.platform != "darwin":
        return {}
    libs = [d for d in ("/opt/homebrew/lib", "/usr/local/lib") if Path(d).is_dir()]
    return {"DYLD_FALLBACK_LIBRARY_PATH": ":".join(libs)} if libs else {}


# Servers that load native libraries via ctypes/cffi (need `brew install cairo`).
NATIVE_LIB_SERVERS = {"chess"}

# Servers that need a key from our .env; passed through only if set.
SERVER_ENV_PASSTHROUGH: dict[str, list[str]] = {
    "mcp-crypto-price": ["COINCAP_API_KEY"],  # newer releases require it
}


def _apply_overrides(key: str, raw: dict, fs_root: Path) -> dict:
    raw = {**raw, "args": list(raw.get("args", [])), "env": dict(raw.get("env") or {})}
    ov = SERVER_OVERRIDES.get(key, {})
    if "args" in ov:
        raw["args"] = list(ov["args"])
    raw["args"] = ov.get("args_prepend", []) + raw["args"]
    raw["env"].update({k: v.format(fs_root=fs_root) for k, v in ov.get("env", {}).items()})
    raw["no_mcp_pin"] = ov.get("no_mcp_pin", False)
    if key in NATIVE_LIB_SERVERS:
        raw["env"].update(_native_lib_env())
    for var in SERVER_ENV_PASSTHROUGH.get(key, []):
        if os.environ.get(var):
            raw["env"][var] = os.environ[var]
    return raw


def _make_spec(key: str, raw: dict, cwd: Path, fs_root: Path, entry: dict | None) -> ServerSpec:
    entry = entry or {}
    raw = _apply_overrides(key, raw, fs_root)
    params = StdioServerParameters(
        command=raw["command"],
        args=_sandbox_args(raw["args"], fs_root) if raw["no_mcp_pin"]
        else _pin_python_mcp_sdk(raw["command"], _sandbox_args(raw["args"], fs_root)),
        env={k: str(v) for k, v in (raw.get("env") or {}).items()} or None,
        cwd=str(cwd),  # relative paths in args (e.g. ./annotated_data/files) resolve here
    )
    return ServerSpec(
        key=key,
        params=params,
        display_name=entry.get("name", key),
        category=entry.get("category", ""),
        description=entry.get("description", ""),
        meta={k: entry[k] for k in ("organization", "web") if k in entry},
    )


def load_server_specs(
    config_path: str | os.PathLike,
    cwd: str | os.PathLike | None = None,
    fs_root: str | os.PathLike = "workspace",
) -> dict[str, ServerSpec]:
    config_path = Path(config_path)
    cwd = Path(cwd).resolve() if cwd else config_path.resolve().parents[2]  # repo root
    fs_root = Path(fs_root).resolve()
    fs_root.mkdir(parents=True, exist_ok=True)

    data = json.loads(config_path.read_text())
    specs: dict[str, ServerSpec] = {}

    def add(key: str, raw: dict, entry: dict | None) -> None:
        unique, n = key, 2
        while unique in specs:  # a few upstream entries reuse keys
            unique, n = f"{key}_{n}", n + 1
        specs[unique] = _make_spec(unique, raw, cwd, fs_root, entry)

    if isinstance(data, list):
        for entry in data:
            for key, raw in entry.get("config", {}).get("mcpServers", {}).items():
                add(key, raw, entry)
    elif isinstance(data, dict) and "mcpServers" in data:
        for key, raw in data["mcpServers"].items():
            add(key, raw, None)
    else:
        raise ValueError(f"Unrecognized config format in {config_path}")
    return specs
