from cmr.eval.metrics import evaluate
from cmr.eval.unified import EvalQuery, check_against_pool, from_livemcpbench, from_toolret, load, parse_steps, save

LABELS = [{"task_id": "t1", "question": "Make a PDF", "category": "Office", "answer": "", "file_name": "",
           "fully_scorable": True,
           "slots": [{"label": "convert_to_pdf", "status": "exact", "acceptable": ["word__convert_to_pdf"], "note": ""},
                     {"label": "gone", "status": "unavailable", "acceptable": [], "note": ""}]}]
ANN = [{"task_id": "t1", "Annotator Metadata": {"Steps": "1. Write doc \n2. Convert to pdf"}}]
TR = [{"query_id": "q1", "query": "stock price?", "instruction": "Given a ...", "dataset": "toolbench",
       "category": "web", "labels": [{"id": "yf__price", "relevance": 1, "original_id": "toolret__x"},
                                     {"id": "toolret__y", "relevance": 1}]}]


def test_parse_steps():
    assert parse_steps("1. Write doc \n2. Convert to pdf") == ["Write doc", "Convert to pdf"]
    assert parse_steps("") == []


def test_both_sources_share_one_format():
    lmb, tr = from_livemcpbench(LABELS, ANN), from_toolret(TR)
    assert lmb[0].task_id == "livemcpbench__t1" and lmb[0].steps == ["Write doc", "Convert to pdf"]
    assert [s.label for s in lmb[0].scorable_slots] == ["convert_to_pdf"]
    assert tr[0].task_id == "toolret__q1" and tr[0].dataset == "toolbench"
    assert [s.acceptable for s in tr[0].slots] == [["yf__price"], ["toolret__y"]]
    assert "toolret__x" in tr[0].slots[0].note
    assert {q.split for q in lmb + tr} == {"test"}


def test_check_against_pool_flags_missing_ids():
    qs = from_livemcpbench(LABELS, ANN) + from_toolret(TR)
    assert check_against_pool(qs, {"word__convert_to_pdf", "yf__price", "toolret__y"}) == []
    assert len(check_against_pool(qs, {"word__convert_to_pdf", "yf__price"})) == 1


def test_roundtrip_and_metrics(tmp_path):
    qs = from_livemcpbench(LABELS, ANN) + from_toolret(TR)
    save(qs, tmp_path / "u.json")
    back = load(tmp_path / "u.json")
    assert [q.task_id for q in back] == [q.task_id for q in qs] and isinstance(back[0], EvalQuery)
    res = evaluate(back, {"livemcpbench__t1": ["word__convert_to_pdf"], "toolret__q1": ["yf__price", "z"]})
    assert res["tasks"] == 2 and res["slot_recall@1"] == 0.75   # (1/1 + 1/2) / 2
