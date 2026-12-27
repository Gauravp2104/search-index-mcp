"""Combine LiveMCPBench tools and ToolRet distractors into one retrieval pool.

A ToolRet tool that does the same job as a real MCP tool must not sit in the pool:
for a LiveMCPBench task it would be an unlabeled correct answer, so retrieving it
would be scored as a miss. We find such duplicates by embedding similarity (each
ToolRet tool vs. its nearest MCP tool) and drop them. ToolRet query labels that
point at a dropped tool are redirected to the MCP tool that replaced it, so ToolRet
queries stay answerable against the pool.

Embedding work lives in scripts/build_pool.py; this module is pure data logic.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_DESC_CHARS = 1000


def tool_text(t: dict) -> str:
    """Text we embed for a tool: its name plus the start of its description."""
    desc = " ".join(str(t.get("description") or "").split())[:MAX_DESC_CHARS]
    return f"{t['name']}: {desc}" if desc else t["name"]


@dataclass
class Duplicate:
    id: str            # ToolRet id removed from the pool
    name: str
    match: str         # MCP tool id it duplicates
    match_name: str
    sim: float         # embedding cosine
    lexical_sim: float | None  # TF-IDF score from fetch_toolret.py, for reference


def find_duplicates(
    toolret: list[dict],
    mcp: list[dict],
    nearest: list[tuple[int, float]],
    threshold: float,
) -> list[Duplicate]:
    """nearest[i] = (index into mcp, cosine) for toolret[i]. Returns those >= threshold."""
    out = []
    for t, (j, sim) in zip(toolret, nearest, strict=True):
        if sim >= threshold:
            m = mcp[j]
            out.append(Duplicate(t["id"], t["name"], m["id"], m["name"], round(float(sim), 4),
                                 t.get("livemcpbench_sim")))
    return sorted(out, key=lambda d: -d.sim)


def mcp_id(t: dict) -> str:
    return t.get("id") or f"{t['server']}__{t['name']}"


def build_pool(mcp: list[dict], toolret: list[dict], removed: set[str]) -> list[dict]:
    """MCP tools first (tagged origin=livemcpbench), then ToolRet tools not in `removed`."""
    pool = [{**t, "id": mcp_id(t), "origin": "livemcpbench"} for t in mcp]
    pool += [t for t in toolret if t["id"] not in removed]
    ids = [t["id"] for t in pool]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in pool")
    return pool


def remap_labels(queries: list[dict], replaced_by: dict[str, str]) -> list[dict]:
    """Point ToolRet query labels at the MCP tool that replaced a removed duplicate."""
    out = []
    for q in queries:
        seen, labels = set(), []
        for l in q["labels"]:
            lid = replaced_by.get(l["id"], l["id"])
            if lid not in seen:
                seen.add(lid)
                labels.append({**l, "id": lid, **({"original_id": l["id"]} if lid != l["id"] else {})})
        out.append({**q, "labels": labels})
    return out
