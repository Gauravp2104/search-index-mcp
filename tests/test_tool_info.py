from mcp import types

from cmr.mcp_client import _to_tool_info


def test_keeps_output_schema_title_and_annotations():
    t = types.Tool(
        name="get_rank",
        description="d",
        input_schema={"type": "object"},
        output_schema={"type": "object", "properties": {"rank": {"type": "integer"}}},
        annotations=types.ToolAnnotations(read_only_hint=True, title="Get rank"),
    )
    d = _to_tool_info("weread", t).to_dict()
    assert d["id"] == "weread__get_rank"
    assert d["output_schema"]["properties"]["rank"] == {"type": "integer"}
    assert d["title"] == "Get rank"
    assert d["annotations"] == {"title": "Get rank", "readOnlyHint": True}


def test_missing_optional_fields_are_none():
    d = _to_tool_info("s", types.Tool(name="x", input_schema={"type": "object"})).to_dict()
    assert d["output_schema"] is None and d["annotations"] is None and d["title"] is None
