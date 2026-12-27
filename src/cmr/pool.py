"""Combine LiveMCPBench tools and ToolRet distractors into one retrieval pool.

A ToolRet tool that does the same job as a real MCP tool must not sit in the pool:
for a LiveMCPBench task it would be an unlabeled correct answer, so retrieving it
would be scored as a miss. Each ToolRet tool is compared with its nearest MCP tool
by embedding cosine:

    sim >= auto_threshold                    removed (near-certain duplicate)
    judge_from <= sim < auto_threshold       an LLM judge decides
    sim < judge_from                         kept

ToolRet query labels that point at a removed tool are redirected to the MCP tool
that replaced it, so ToolRet queries stay answerable against the pool.

Embedding and LLM calls live in scripts/build_pool.py and cmr.judge; this module is
pure data logic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

MAX_DESC_CHARS = 1000


def tool_text(t: dict) -> str:
    """Text we embed for a tool: its name plus the start of its description."""
    desc = " ".join(str(t.get("description") or "").split())[:MAX_DESC_CHARS]
    return f"{t['name']}: {desc}" if desc else t["name"]


@dataclass
class Verdict:
    id: str            # ToolRet id
    name: str
    match: str         # nearest MCP tool id
    match_name: str
    sim: float         # embedding cosine
    duplicate: bool
    decided_by: str    # "embedding" (sim >= auto_threshold) or "judge"


def classify(
    toolret: list[dict],
    mcp: list[dict],
    nearest: list[tuple[int, float]],
    auto_threshold: float,
    judge_from: float,
    judge: Callable[[list[tuple[dict, dict]]], list[bool]] | None,
) -> list[Verdict]:
    """nearest[i] = (index into mcp, cosine) for toolret[i].

    Returns a verdict for every tool at or above judge_from (those below are kept
    without one). judge gets all band pairs at once, so the caller can batch,
    parallelize and cache; with judge=None the band is kept.
    """
    out, band = [], []
    for t, (j, sim) in zip(toolret, nearest, strict=True):
        if sim < judge_from:
            continue
        v = Verdict(t["id"], t["name"], mcp[j]["id"], mcp[j]["name"], round(float(sim), 4),
                    sim >= auto_threshold, "embedding" if sim >= auto_threshold else "judge")
        out.append(v)
        if v.decided_by == "judge":
            band.append((v, t, mcp[j]))
    if band and judge:
        for (v, _, _), dup in zip(band, judge([(t, m) for _, t, m in band]), strict=True):
            v.duplicate = bool(dup)
    return sorted(out, key=lambda v: -v.sim)


def build_pool(mcp: list[dict], toolret: list[dict], removed: set[str]) -> list[dict]:
    """MCP tools first (tagged origin=livemcpbench), then ToolRet tools not in `removed`."""
    pool = [{**t, "origin": "livemcpbench"} for t in mcp]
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
