"""Map LiveMCPBench task annotations to tool ids in our catalog.

Each task's "Annotator Metadata" -> "Tools" is a numbered list of bare tool
names, with no server. We turn each name into a *slot*: the set of catalog ids
("server__tool") that satisfy it. Retrieval of any id in the slot counts.

Slot status:
  exact      name exists on exactly one server
  ambiguous  name exists on several servers; resolved by context where possible
  renamed    tool was renamed/merged upstream since the benchmark; see RENAMES
  meta       server now hides its tools behind a search/call meta-tool (biomcp)
  unavailable  maps to a server that is not connected (no tools in catalog)
  dropped    no equivalent tool exists and the task doesn't need one
  unmapped   no catalog match and no manual mapping (add one to RENAMES)
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field

# Annotated name -> (status, [acceptable ids], reason). Checked by hand against
# upstream tools/LiveMCPTool/tools.json (the benchmark-time tool snapshot).
RENAMES: dict[str, tuple[str, list[str], str]] = {
    "valorant-characters-statistics": (
        "renamed", ["opgg-mcp__valorant_list_agent_statistics"], "opgg-mcp renamed its tools"),
    "lol-champion-analysis": (
        "renamed", ["opgg-mcp__lol_get_champion_analysis"], "opgg-mcp renamed its tools"),
    "lol-champion-positions-data": (
        "renamed", ["opgg-mcp__lol_list_lane_meta_champions"], "opgg-mcp renamed its tools"),
    "get_ticker_info": (
        "renamed", ["yfmcp__yfinance_get_ticker_info"], "yfmcp added a yfinance_ prefix"),
    "get-library-docs": (
        "renamed", ["Context7__query-docs"], "Context7 replaced get-library-docs with query-docs"),
    "get_maven_latest_version": (
        "renamed", ["maven-deps-server__get_latest_release"], "maven-deps-server renamed it"),
    "ddg-search": (
        "renamed", ["duckduckgo-search__duckduckgo_web_search"],
        "annotator's name for the DuckDuckGo search tool; not in the upstream snapshot"),
    "execute_command": (
        "renamed", ["desktop-commander__start_process"],
        "desktop-commander's old command tool; start_process runs shell commands now"),
    # biomcp now exposes only search_tools + call_tool; the real tools are hidden behind them.
    "article_searcher": ("meta", ["biomcp__call_tool", "biomcp__search_tools"], "biomcp meta-tools"),
    "trial_searcher": ("meta", ["biomcp__call_tool", "biomcp__search_tools"], "biomcp meta-tools"),
    "variant_searcher": ("meta", ["biomcp__call_tool", "biomcp__search_tools"], "biomcp meta-tools"),
    "trial_references": ("meta", ["biomcp__call_tool", "biomcp__search_tools"],
                         "not in the upstream snapshot; a biomcp trial tool"),
    # Server fails to connect without COINCAP_API_KEY.
    "get-crypto-price": ("unavailable", ["mcp-crypto-price__get-crypto-price"], "needs COINCAP_API_KEY"),
    "get-market-analysis": ("unavailable", ["mcp-crypto-price__get-market-analysis"], "needs COINCAP_API_KEY"),
    # word-document-server has no open step; create_document + add_paragraph suffice.
    "open_document": ("dropped", [], "no such tool on any server; not needed for the task"),
}


# Servers whose same-named tools do the same job. When every candidate server of
# an ambiguous name falls in one group, all are accepted: co-occurring tools only
# show which server the annotator happened to use, not that the others are wrong.
# (Contrast add_table: word-document-server vs ppt are different tools.)
EQUIVALENT_SERVERS: list[set[str]] = [
    {"filesystem", "desktop-commander"},
    {"mcp-simple-arxiv", "arxiv-mcp-server"},
]


def _equivalent(servers: list[str]) -> bool:
    return any(set(servers) <= g for g in EQUIVALENT_SERVERS)


@dataclass
class Slot:
    label: str
    status: str
    acceptable: list[str]
    note: str = ""


@dataclass
class TaskLabels:
    task_id: str
    question: str
    category: str
    answer: str
    file_name: str
    slots: list[Slot] = field(default_factory=list)

    @property
    def scorable_slots(self) -> list[Slot]:
        """Slots that a retriever over the current catalog can satisfy."""
        return [s for s in self.slots if s.status not in ("dropped", "unavailable")]

    @property
    def fully_scorable(self) -> bool:
        kept = [s for s in self.slots if s.status != "dropped"]
        return bool(kept) and all(s.status in ("exact", "ambiguous", "renamed") for s in kept)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fully_scorable"] = self.fully_scorable
        return d


def parse_tool_names(tools_field: str) -> list[str]:
    names, seen = [], set()
    for line in tools_field.splitlines():
        n = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
        if n and n not in seen:  # a task may list the same tool twice
            seen.add(n)
            names.append(n)
    return names


def build_labels(tasks: list[dict], catalog: list[dict]) -> list[TaskLabels]:
    by_name: dict[str, list[str]] = defaultdict(list)
    catalog_ids = {t["id"] for t in catalog}
    for t in catalog:
        by_name[t["name"]].append(t["server"])

    out = []
    for task in tasks:
        names = parse_tool_names(task["Annotator Metadata"].get("Tools", ""))
        # Servers that host an unambiguous tool of this task; used to break ties.
        context = {by_name[n][0] for n in names if len(by_name.get(n, [])) == 1}

        slots = []
        for n in names:
            servers = by_name.get(n, [])
            if len(servers) == 1:
                slots.append(Slot(n, "exact", [f"{servers[0]}__{n}"]))
            elif len(servers) > 1:
                preferred = [] if _equivalent(servers) else [s for s in servers if s in context]
                chosen = preferred or servers
                note = (f"resolved by co-occurring tools from {preferred}" if preferred
                        else f"any of {len(servers)} servers accepted")
                slots.append(Slot(n, "ambiguous", [f"{s}__{n}" for s in chosen], note))
            elif n in RENAMES:
                status, ids, why = RENAMES[n]
                if status in ("renamed", "meta") and not all(i in catalog_ids for i in ids):
                    status, why = "unavailable", f"{why}; mapped id missing from catalog"
                slots.append(Slot(n, status, ids, why))
            else:
                slots.append(Slot(n, "unmapped", [], "no catalog match and no manual mapping"))

        out.append(TaskLabels(
            task_id=task["task_id"],
            question=task["Question"].strip(),
            category=task.get("category", ""),
            answer=str(task.get("answers", "")),
            file_name=task.get("file_name", ""),
            slots=slots,
        ))
    return out
