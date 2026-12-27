import pytest

from cmr.pool import build_pool, find_duplicates, remap_labels, tool_text

MCP = [{"id": "time__get_current_time", "server": "time", "name": "get_current_time", "description": "Get time"},
       {"id": "excel__read_sheet", "server": "excel", "name": "read_sheet", "description": "Read a sheet"}]
TR = [{"id": "toolret__a", "name": "Current Time", "description": "Time in a zone"},
      {"id": "toolret__b", "name": "Joke", "description": "Tell a joke"}]


def test_tool_text_name_only_when_no_description():
    assert tool_text({"name": "x", "description": "  a\n b "}) == "x: a b"
    assert tool_text({"name": "x", "description": ""}) == "x"


def test_find_duplicates_uses_threshold():
    dups = find_duplicates(TR, MCP, [(0, 0.95), (1, 0.70)], threshold=0.9)
    assert [(d.id, d.match) for d in dups] == [("toolret__a", "time__get_current_time")]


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
