from cmr.search.bm25 import ToolIndex, interleave, tokenize

TOOLS = [
    {"id": "time__get_current_time", "name": "get_current_time", "description": "Get the current time in a timezone",
     "input_schema": {"properties": {"timezone": {}}}},
    {"id": "word__convert_to_pdf", "name": "convert_to_pdf", "description": "Convert a Word document to PDF"},
    {"id": "excel__read_sheet", "name": "excel_read_sheet", "description": "Read values from an Excel sheet"},
]


def test_tokenize_splits_camel_snake_and_drops_stopwords():
    assert tokenize("getCurrentTime of NYC_stock") == ["current", "time", "nyc", "stock"]


def test_search_ranks_matching_tool_first():
    idx = ToolIndex(TOOLS)
    assert idx.search("convert my report to a PDF")[0] == "word__convert_to_pdf"
    assert idx.search("what time is it in the Tokyo timezone")[0] == "time__get_current_time"
    assert idx.search("zzz unknown words") == []


def test_interleave_round_robin_without_repeats():
    assert interleave([["a", "b", "c"], ["b", "d"]], k=10) == ["a", "b", "d", "c"]
    assert interleave([["a", "b"], ["c"]], k=2) == ["a", "c"]
