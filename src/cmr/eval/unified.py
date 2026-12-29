"""One eval format for LiveMCPBench tasks and ToolRet queries, scored against data/pool.json.

Each record is a query plus the tool *slots* it needs; a slot is hit if any of its
acceptable pool ids is retrieved (see cmr.eval.metrics). LiveMCPBench slots come
from cmr.eval.labels; each ToolRet label becomes its own one-id slot.

Everything here is test data. Training data stays in data/toolret/train.jsonl:
LiveMCPBench is the benchmark we report on (95 tasks, too few to split), and the
ToolRet queries are ToolRet's own eval set, so keeping them whole keeps our numbers
comparable to its published ones. train.jsonl already drops rows whose query is a
ToolRet eval query.

Report metrics per `source` (and per `dataset` for ToolRet): 7,961 ToolRet queries
would otherwise drown out the 95 LiveMCPBench tasks.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cmr.eval.labels import Slot


@dataclass
class EvalQuery:
    task_id: str        # unique across sources: "livemcpbench__<uuid>" / "toolret__<query_id>"
    source: str         # livemcpbench | toolret
    dataset: str        # livemcpbench, or the ToolRet sub-dataset (toolbench, apigen, ...)
    split: str          # always "test"; training data lives in train.jsonl
    query: str
    instruction: str = ""   # ToolRet's task instruction (for instruction-aware retrievers)
    category: str = ""
    steps: list[str] = field(default_factory=list)  # LiveMCPBench annotated steps (sub-query setting)
    slots: list[Slot] = field(default_factory=list)

    @property
    def scorable_slots(self) -> list[Slot]:
        return [s for s in self.slots if s.status not in ("dropped", "unavailable")]


def parse_steps(text: str) -> list[str]:
    """'1. Get trends\\n2. Make a chart' -> ['Get trends', 'Make a chart']."""
    parts = re.split(r"(?:^|\s)\d+[.)]\s+", text or "")
    return [p.strip() for p in parts if p.strip()]


def from_livemcpbench(labels: list[dict], annotations: list[dict]) -> list[EvalQuery]:
    steps = {a["task_id"]: parse_steps(a.get("Annotator Metadata", {}).get("Steps", "")) for a in annotations}
    return [
        EvalQuery(
            task_id=f"livemcpbench__{l['task_id']}", source="livemcpbench", dataset="livemcpbench",
            split="test", query=l["question"], category=l.get("category", ""),
            steps=steps.get(l["task_id"], []),
            slots=[Slot(**s) for s in l["slots"]],
        )
        for l in labels
    ]


def from_toolret(queries: list[dict]) -> list[EvalQuery]:
    out = []
    for q in queries:
        slots = [
            Slot(label=l["id"], status="exact", acceptable=[l["id"]],
                 note=f"replaces removed duplicate {l['original_id']}" if "original_id" in l else "")
            for l in q["labels"]
        ]
        out.append(EvalQuery(
            task_id=f"toolret__{q['query_id']}", source="toolret", dataset=q["dataset"], split="test",
            query=q["query"], instruction=q.get("instruction", ""), category=q.get("category", ""),
            slots=slots,
        ))
    return out


def check_against_pool(queries: list[EvalQuery], pool_ids: set[str]) -> list[str]:
    """Problems that would make scores wrong: duplicate ids, scorable ids missing from the pool."""
    problems = []
    seen: set[str] = set()
    for q in queries:
        if q.task_id in seen:
            problems.append(f"duplicate task_id {q.task_id}")
        seen.add(q.task_id)
        for s in q.scorable_slots:
            missing = [i for i in s.acceptable if i not in pool_ids]
            if len(missing) == len(s.acceptable):
                problems.append(f"{q.task_id}: no acceptable id of slot {s.label!r} is in the pool")
    return problems


def save(queries: list[EvalQuery], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(q) for q in queries], indent=1, ensure_ascii=False))


def load(path: str | Path) -> list[EvalQuery]:
    out = []
    for d in json.loads(Path(path).read_text()):
        slots = [Slot(**s) for s in d.pop("slots")]
        out.append(EvalQuery(**d, slots=slots))
    return out
