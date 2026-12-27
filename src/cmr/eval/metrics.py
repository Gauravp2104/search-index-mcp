"""Retrieval metrics over task -> tool labels.

A retriever returns a ranked list of catalog ids for a task's question. A slot is
hit at k if any of its acceptable ids is in the top k. Only scorable slots count
(dropped/unavailable slots can't be retrieved from the current catalog).

  slot_recall@k     share of a task's slots hit at k (averaged over tasks)
  complete@k        share of tasks whose slots are *all* hit at k: the agent
                    could solve it with only the retrieved tools
  mrr               mean over slots of 1/rank of the first acceptable id
"""

from __future__ import annotations

import json
from pathlib import Path

from cmr.eval.labels import Slot, TaskLabels


def load_labels(path: str | Path) -> list[TaskLabels]:
    out = []
    for d in json.loads(Path(path).read_text()):
        d.pop("fully_scorable", None)
        slots = [Slot(**s) for s in d.pop("slots")]
        out.append(TaskLabels(**d, slots=slots))
    return out


def _first_rank(slot: Slot, ranked: list[str]) -> int | None:
    ok = set(slot.acceptable)
    return next((i + 1 for i, tid in enumerate(ranked) if tid in ok), None)


def evaluate(
    labels: list[TaskLabels],
    rankings: dict[str, list[str]],
    ks: tuple[int, ...] = (1, 3, 5, 10, 20),
) -> dict[str, float]:
    """rankings: task_id -> ranked catalog ids. Tasks with no scorable slot are skipped;
    a task missing from rankings counts as retrieving nothing."""
    tasks = [t for t in labels if t.scorable_slots]
    ranks = [[_first_rank(s, rankings.get(t.task_id, [])) for s in t.scorable_slots] for t in tasks]
    n = max(len(tasks), 1)
    res: dict[str, float] = {"tasks": len(tasks)}
    for k in ks:
        hit = [[r is not None and r <= k for r in rs] for rs in ranks]
        res[f"slot_recall@{k}"] = sum(sum(h) / len(h) for h in hit) / n
        res[f"complete@{k}"] = sum(all(h) for h in hit) / n
    flat = [r for rs in ranks for r in rs]
    res["mrr"] = sum(1 / r for r in flat if r) / max(len(flat), 1)
    return res
