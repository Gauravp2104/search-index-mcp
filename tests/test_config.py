import json

from cmr.config import load_server_specs


def test_loads_livemcpbench_array_format(tmp_path):
    cfg = tmp_path / "tools" / "LiveMCPTool" / "all_config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps([
        {"name": "Fetch MCP Server", "category": "Discovery",
         "config": {"mcpServers": {"fetch": {"command": "uvx", "args": ["mcp-server-fetch"]}}}},
        {"name": "Filesystem", "category": "File Access",
         "config": {"mcpServers": {"filesystem": {"command": "npx", "args": ["-y", "pkg", "/"]}}}},
        {"name": "Dup", "config": {"mcpServers": {"fetch": {"command": "x", "env": {"A": 1}}}}},
    ]))
    specs = load_server_specs(cfg, fs_root=tmp_path / "ws")

    assert list(specs) == ["fetch", "filesystem", "fetch_2"]
    assert specs["fetch"].category == "Discovery"
    assert specs["filesystem"].params.args[-1] == str((tmp_path / "ws").resolve())  # "/" sandboxed
    assert specs["fetch_2"].params.env == {"A": "1"}
    assert specs["fetch"].params.cwd == str(tmp_path.resolve())  # repo root


def test_loads_mcpservers_dict_format(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"mcpServers": {"time": {"command": "uvx", "args": ["mcp-server-time"]}}}))
    specs = load_server_specs(cfg, cwd=tmp_path, fs_root=tmp_path / "ws")
    assert specs["time"].params.command == "uvx"


def test_pins_mcp_v1_for_uvx_servers(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"mcpServers": {
        "plain": {"command": "uvx", "args": ["mcp-chess"]},
        "arxiv": {"command": "uv", "args": ["tool", "run", "arxiv-mcp-server"]},
        "pinned": {"command": "uvx", "args": ["--with", "mcp==1.9.0", "sitemap-mcp-server"]},
        "arxiv2": {"command": "uvx", "args": ["mcp-simple-arxiv==0.2.3", "mcp-simple-arxiv"]},
        "node": {"command": "npx", "args": ["-y", "pkg"]},
    }}))
    s = load_server_specs(cfg, cwd=tmp_path, fs_root=tmp_path / "ws")
    assert s["plain"].params.args == ["--with", "mcp<2", "mcp-chess"]
    assert s["arxiv"].params.args == ["tool", "run", "--with", "mcp<2", "arxiv-mcp-server"]
    assert s["pinned"].params.args == ["--with", "mcp==1.9.0", "sitemap-mcp-server"]
    assert s["arxiv2"].params.args[:2] == ["--with", "mcp<2"]  # package name starting "mcp-" is not a pin
    assert s["node"].params.args == ["-y", "pkg"]
