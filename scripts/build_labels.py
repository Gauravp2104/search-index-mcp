"""Build task -> tool labels for LiveMCPBench and report how usable they are.

    uv run scripts/build_labels.py

Reads the benchmark's annotated_data/all_annotations.json and data/tools.json,
writes data/labels/livemcpbench_tool_labels.json, and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from cmr.eval.labels import build_labels

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv(ROOT / ".env")
    bench = ROOT / os.getenv("LIVEMCPBENCH_DIR", "third_party/LiveMCPBench")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(bench / "annotated_data/all_annotations.json"))
    ap.add_argument("--catalog", default=str(ROOT / "data/tools.json"))
    ap.add_argument("--out", default=str(ROOT / "data/labels/livemcpbench_tool_labels.json"))
    args = ap.parse_args()

    tasks = json.loads(Path(args.tasks).read_text())
    catalog = json.loads(Path(args.catalog).read_text())
    labels = build_labels(tasks, catalog)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([t.to_dict() for t in labels], indent=2, ensure_ascii=False))

    slots = [s for t in labels for s in t.slots]
    status = Counter(s.status for s in slots)
    full = [t for t in labels if t.fully_scorable]
    sizes = Counter(len(t.slots) for t in labels)
    tool_freq = Counter(i for s in slots for i in s.acceptable[:1])
    gold = {i for s in slots for i in s.acceptable}

    print(f"{len(labels)} tasks, {len(slots)} tool slots -> {out}")
    print("slot status:", dict(status.most_common()))
    print(f"fully scorable tasks: {len(full)}/{len(labels)}")
    print("tools per task:", dict(sorted(sizes.items())))
    print(f"distinct gold tool ids: {len(gold)} of {len(catalog)} in catalog")
    print("most frequent gold tools:", tool_freq.most_common(6))
    print("categories:", dict(Counter(t.category for t in labels).most_common()))
    if unmapped := [s.label for s in slots if s.status == "unmapped"]:
        print("UNMAPPED:", unmapped)


if __name__ == "__main__":
    main()
