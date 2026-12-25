# code_mode_replication

Optimized tool search and code mode for MCP, tested on [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench).

## Layout

```
├── pyproject.toml              # uv project (mcp SDK 2.x, python-dotenv)
├── .env.example                # copy to .env
├── scripts/
│   ├── fetch_livemcpbench.sh   # clones the benchmark into third_party/
│   └── connect_servers.py      # connects to servers, dumps the tool catalog
├── src/cmr/
│   ├── config.py               # all_config.json → ServerSpec / StdioServerParameters
│   ├── mcp_client.py           # multi-server MCPClient (stdio)
│   ├── search/                 # custom tool index (todo)
│   └── codemode/               # LLM-generated JS → MCP tool bridge (todo)
├── tests/
├── data/                       # generated: tools.json, connect_report.json
├── workspace/                  # sandbox root for filesystem-type servers
└── third_party/LiveMCPBench/   # upstream checkout (gitignored)
```

## Connecting to the LiveMCPBench servers

LiveMCPBench has **69 stdio MCP servers**, listed in
`tools/LiveMCPTool/all_config.json`. That file is a JSON array, and each entry
has its own `config.mcpServers` block. Each server is started as an `npx`, `uvx`
or `uv tool run` subprocess, so there is no remote endpoint. The servers in
this config need no API keys.

1. **Prerequisites:** `uv`, Node 18+ (`npx`) and `git`.
2. **Install:** `uv sync && cp .env.example .env`
3. **Fetch the benchmark:** `bash scripts/fetch_livemcpbench.sh`
4. **List the servers:** `uv run scripts/connect_servers.py --list`
5. **Smoke test:** `uv run scripts/connect_servers.py --only calculator fetch time`
6. **Connect all and dump tools:** `uv run scripts/connect_servers.py`
   - The first run downloads every npm/PyPI package, so it is slow. Run it again
     if some servers time out (the upstream README says the same).
   - Writes `data/tools.json` (the tool catalog for the search index) and
     `data/connect_report.json` (which servers failed and why).

## Using the client

```python
from cmr.config import load_server_specs
from cmr.mcp_client import MCPClient, result_to_text

specs = load_server_specs("third_party/LiveMCPBench/tools/LiveMCPTool/all_config.json")
async with MCPClient(specs) as client:
    await client.connect_all()                      # or connect_all(["fetch", "time"])
    tools = client.list_tools()                     # ToolInfo with ids like "calculator__calculate"
    r = await client.call_tool("calculator__calculate", {"expression": "2**10 + 7"})
    print(result_to_text(r))
```

## Fixes for servers that broke after the benchmark was published

With these fixes, 68 of 69 servers connect (598 tools). Each server's stderr is
saved to `data/logs/<server>.log`, and the last lines appear in the failure report.

| Problem | Servers | Fix (in `src/cmr/config.py` and `mcp_client.py`) |
|---|---|---|
| Unpinned `mcp` resolves to SDK 2.x, and servers written for 1.x crash on import | about 15 uvx servers | uvx and `uv tool run` get `--with "mcp<2"` unless the entry already pins `mcp` |
| The 2.x client rejects a tool `inputSchema` with no `"type"` | filesystem | Client middleware adds `"type": "object"` to `tools/list` results |
| Newer releases have no executable | investor | Pinned to `investor-agent==1.1.0` |
| `mcp==1.9.0` doesn't work with pydantic 2.12 or later | sitemap | `--with "pydantic<2.12"` |
| Needs cairo; macOS SIP strips `DYLD_*` from uv's `/bin/sh` launcher | chess | `brew install cairo`; launched with `python -c` and `DYLD_FALLBACK_LIBRARY_PATH` |
| Older 1.x-compatible release can't read the config the latest release writes; writes to `$HOME` | basic-memory | Kept on the latest release; config and notes moved into `workspace/` |
| Needs an API key | mcp-crypto-price | Set `COINCAP_API_KEY` in `.env` (free at pro.coincap.io) |
| Calls the China Railway API at startup | 12306-mcp | Sometimes fails with ECONNRESET depending on network or region; rerun |

## Differences from upstream

- **Filesystem sandbox:** when a server's args include `/` (the whole disk), it
  gets `MCP_FS_ROOT` (default `workspace/`) instead.
- **Working directory:** servers run with the benchmark checkout as their cwd,
  so relative args such as `./annotated_data/files` resolve as upstream expects.
- **Duplicate keys:** a few upstream entries reuse a server key. These are
  renamed `key_2`, `key_3` and so on.
- **Tasks:** `third_party/LiveMCPBench/annotated_data/all_annotations.json`, also
  on Hugging Face as `ICIP/LiveMCPBench`. Upstream scripts expect the data under
  `/root`; ours do not.
