import json

from cmr.eval.labels import Slot, TaskLabels
from cmr.eval.metrics import evaluate, load_labels


def tl(tid, *slots):
    return TaskLabels(tid, "q", "c", "a", "", list(slots))


LABELS = [
    tl("t1", Slot("a", "exact", ["s__a"]), Slot("b", "ambiguous", ["x__b", "y__b"])),
    tl("t2", Slot("c", "exact", ["s__c"]), Slot("gone", "unavailable", ["z__gone"])),
    tl("t3", Slot("d", "dropped", [])),  # no scorable slot -> skipped
]


def test_evaluate_recall_complete_mrr():
    r = evaluate(LABELS, {"t1": ["s__a", "q__q", "y__b"], "t2": ["q__q", "s__c"]}, ks=(1, 3))
    assert r["tasks"] == 2
    assert r["slot_recall@1"] == 0.25          # t1: 1/2, t2: 0/1 (unavailable ignored)
    assert r["slot_recall@3"] == 1.0
    assert r["complete@1"] == 0.0 and r["complete@3"] == 1.0
    assert abs(r["mrr"] - (1 + 1 / 3 + 1 / 2) / 3) < 1e-9


def test_missing_ranking_counts_as_miss():
    assert evaluate(LABELS, {}, ks=(5,))["slot_recall@5"] == 0.0


def test_load_labels_roundtrip(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps([t.to_dict() for t in LABELS]))
    assert load_labels(p) == LABELS
