from cmr.toolret import OverlapIndex, convert_query, convert_tool, norm_type


def test_norm_type():
    assert norm_type("str, optional") == ("string", True)
    assert norm_type("List[int]") == ("array", False)
    assert norm_type("STRING") == ("string", False)
    assert norm_type("weird") == (None, False)


def test_json_schema_like_toolace():
    t = convert_tool("toolACE_tool_0", {
        "name": "new_eth_address", "description": "Create an address",
        "parameters": {"type": "dict", "properties": {"password": {"type": "string", "description": "pw"}},
                       "required": ["password"]}}, "web")
    assert t["id"] == "toolret__toolACE_tool_0" and t["server"] == "toolret-toolACE"
    assert t["input_schema"] == {"type": "object", "properties": {"password": {"type": "string", "description": "pw"}},
                                 "required": ["password"]}
    assert t["callable"] is False


def test_name_to_spec_apigen():
    t = convert_tool("apigen_tool_1", {"name": "search", "description": "d", "parameters": {
        "q": {"type": "str", "description": "query", "default": ""},
        "limit": {"type": "int, optional", "description": "n", "default": "10"}}}, "web")
    s = t["input_schema"]
    assert s["properties"]["q"]["type"] == "string" and s["properties"]["limit"]["type"] == "integer"
    assert s["required"] == ["q"]


def test_toolbench_required_optional_lists():
    t = convert_tool("toolbench_tool_2", {"name": "orders", "description": " ", "category_name": "Tools",
        "required_parameters": [{"name": "id", "type": "STRING", "description": "", "default": ""}],
        "optional_parameters": [{"name": "page", "type": "NUMBER", "description": "p", "default": "1"}]}, "web")
    assert t["input_schema"]["required"] == ["id"]
    assert t["input_schema"]["properties"]["page"]["type"] == "number"
    assert t["low_info"] and t["category"] == "Tools"


def test_name_to_text_toolalpaca_and_code_fallback():
    t = convert_tool("toolalpaca_tool_1", {"name": "getSongLink", "description": "d",
        "parameters": {"song_id": "Required. string. The unique ID."}}, "customized")
    assert t["input_schema"]["properties"]["song_id"]["type"] == "string"
    assert t["input_schema"]["required"] == ["song_id"]
    c = convert_tool("toolink_tool_3", {"name": "f", "description": "does x", "func_description": "def f(): ..."}, "code")
    assert c["input_schema"] == {"type": "object", "properties": {}} and "def f()" in c["description"]


def test_query_labels_use_catalog_ids():
    q = convert_query({"id": "q1", "query": "hi", "instruction": "i", "category": "web",
                       "labels": '[{"id": "apigen_tool_5", "doc": {}, "relevance": 1}]'}, "apigen")
    assert q["labels"] == [{"id": "toolret__apigen_tool_5", "relevance": 1}] and q["dataset"] == "apigen"


def test_overlap_index_finds_lookalike():
    idx = OverlapIndex([
        {"id": "time__get_current_time", "name": "get_current_time", "description": "Get current time in a timezone"},
        {"id": "excel__read_sheet", "name": "excel_read_sheet", "description": "Read values from an Excel sheet"},
    ])
    match, sim = idx.best_match({"name": "getCurrentTime", "description": "Returns the current time for a timezone"})
    assert match == "time__get_current_time" and sim > 0.5


def test_overlap_counts_words_missing_from_reference():
    idx = OverlapIndex([
        {"id": "web3__search", "name": "search", "description": ""},
        {"id": "excel__read_sheet", "name": "excel_read_sheet", "description": "Read values from an Excel sheet"},
        {"id": "time__get_current_time", "name": "get_current_time", "description": "Get current time"},
        {"id": "git__git_log", "name": "git_log", "description": "Shows the commit logs"},
        {"id": "maps__geocode", "name": "geocode", "description": "Convert an address to coordinates"},
    ])
    # Before the fix, words unknown to the reference were dropped and this scored 1.0.
    _, sim = idx.best_match({"name": "searchRecalls", "description": "Search recalls"})
    _, exact = idx.best_match({"name": "search", "description": ""})
    assert exact == 1.0 and sim < 0.7
