"""Connect to LiveMCPBench servers and dump the tool catalog.

    uv run scripts/connect_servers.py                    # all servers
    uv run scripts/connect_servers.py --only fetch time  # a subset
    uv run scripts/connect_servers.py --list             # just print server keys

Writes data/tools.json (tool catalog for the search index) and
data/connect_report.json (which servers connected / failed and why).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from cmr.config import load_server_specs
from cmr.mcp_client import MCPClient

ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    load_dotenv(ROOT / ".env")
    bench = ROOT / os.getenv("LIVEMCPBENCH_DIR", "third_party/LiveMCPBench")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(bench / "tools/LiveMCPTool/all_config.json"))
    ap.add_argument("--only", nargs="*", help="server keys to connect")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    specs = load_server_specs(args.config, cwd=bench, fs_root=ROOT / os.getenv("MCP_FS_ROOT", "workspace"))

    if args.list:
        for k, s in specs.items():
            print(f"{k:35s} {s.category:20s} {s.params.command} {' '.join(s.params.args)}")
        print(f"\n{len(specs)} servers")
        return

    keys = args.only or list(specs)
    if unknown := set(keys) - set(specs):
        raise SystemExit(f"unknown server keys: {sorted(unknown)}")

    t0 = time.time()
    async with MCPClient(
        specs,
        connect_timeout=float(os.getenv("MCP_CONNECT_TIMEOUT", 180)),
        max_concurrent=int(os.getenv("MCP_MAX_CONCURRENT", 8)),
        log_dir=Path(args.out) / "logs",
    ) as client:
        await client.connect_all(keys)
        tools = client.list_tools()

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        catalog = [
            {**t.to_dict(), "server_name": specs[t.server].display_name,
             "category": specs[t.server].category}
            for t in tools
        ]
        (out / "tools.json").write_text(json.dumps(catalog, indent=2))
        (out / "connect_report.json").write_text(json.dumps({
            "connected": {k: len(c.tools) for k, c in client.connections.items()},
            "failed": client.failures,
        }, indent=2))

        print(f"\nConnected {len(client.connections)}/{len(keys)} servers, "
              f"{len(tools)} tools in {time.time() - t0:.0f}s -> {out / 'tools.json'}")
        for k, err in sorted(client.failures.items()):
            print(f"  FAILED {k}: {err}")


if __name__ == "__main__":
    asyncio.run(main())
