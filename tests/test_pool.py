import pytest

from cmr.pool import build_pool, classify, remap_labels, tool_text

MCP = [{"id": "time__get_current_time", "server": "time", "name": "get_current_time", "description": "Get time"},
       {"id": "excel__read_sheet", "server": "excel", "name": "read_sheet", "description": "Read a sheet"}]
TR = [{"id": "toolret__a", "name": "Current Time", "description": "Time in a zone"},
      {"id": "toolret__b", "name": "Joke", "description": "Tell a joke"}]


def test_tool_text_name_only_when_no_description():
    assert tool_text({"name": "x", "description": "  a\n b "}) == "x: a b"
    assert tool_text({"name": "x", "description": ""}) == "x"


TR3 = TR + [{"id": "toolret__c", "name": "Excel Reader", "description": "Read cells"}]


def test_classify_auto_band_and_below():
    near = [(0, 0.95), (1, 0.70), (1, 0.88)]
    calls = []

    def judge(pairs):
        calls.append([(t["id"], m["id"]) for t, m in pairs])
        return [True]

    v = {x.id: x for x in classify(TR3, MCP, near, auto_threshold=0.92, judge_from=0.86, judge=judge)}
    assert calls == [[("toolret__c", "excel__read_sheet")]]       # only the band is judged
    assert (v["toolret__a"].duplicate, v["toolret__a"].decided_by) == (True, "embedding")
    assert (v["toolret__c"].duplicate, v["toolret__c"].decided_by) == (True, "judge")
    assert "toolret__b" not in v                                     # below the band: kept, no verdict


def test_classify_without_judge_keeps_band():
    v = classify(TR3, MCP, [(0, 0.95), (1, 0.70), (1, 0.88)], 0.92, 0.86, judge=None)
    assert {x.id: x.duplicate for x in v} == {"toolret__a": True, "toolret__c": False}


def test_build_pool_drops_removed_and_tags_origin():
    pool = build_pool(MCP, TR, {"toolret__a"})
    assert [t["id"] for t in pool] == ["time__get_current_time", "excel__read_sheet", "toolret__b"]
    assert pool[0]["origin"] == "livemcpbench"


def test_build_pool_rejects_id_collisions():
    with pytest.raises(ValueError):
        build_pool(MCP, [{**TR[0], "id": "excel__read_sheet"}], set())


def test_remap_labels_redirects_and_dedupes():
    q = [{"query_id": "q1", "labels": [{"id": "toolret__a", "relevance": 1},
                                       {"id": "toolret__c", "relevance": 1},
                                       {"id": "toolret__b", "relevance": 1}]}]
    out = remap_labels(q, {"toolret__a": "time__get_current_time", "toolret__c": "time__get_current_time"})
    assert out[0]["labels"] == [
        {"id": "time__get_current_time", "relevance": 1, "original_id": "toolret__a"},
        {"id": "toolret__b", "relevance": 1},
    ]


def test_judge_parses_ollama_answer(monkeypatch):
    import io
    import json

    from cmr import judge

    sent = {}

    def fake_urlopen(req, timeout):
        sent.update(json.loads(req.data))
        answer = {"tool_a_does": "x", "tool_b_does": "x", "duplicate": True}
        return io.BytesIO(json.dumps({"response": json.dumps(answer)}).encode())

    monkeypatch.setattr(judge.urllib.request, "urlopen", fake_urlopen)
    assert judge.is_duplicate(TR[0], MCP[0]) is True
    assert sent["model"] == "qwen2.5:3b" and sent["options"]["temperature"] == 0
    assert "Current Time" in sent["prompt"] and "get_current_time" in sent["prompt"]
