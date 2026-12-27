from cmr.eval.labels import build_labels, parse_tool_names

CATALOG = [
    {"id": "word-document-server__add_table", "server": "word-document-server", "name": "add_table"},
    {"id": "word-document-server__create_document", "server": "word-document-server", "name": "create_document"},
    {"id": "ppt__add_table", "server": "ppt", "name": "add_table"},
    {"id": "filesystem__read_file", "server": "filesystem", "name": "read_file"},
    {"id": "desktop-commander__read_file", "server": "desktop-commander", "name": "read_file"},
    {"id": "yfmcp__yfinance_get_ticker_info", "server": "yfmcp", "name": "yfinance_get_ticker_info"},
]


def task(tools):
    return {"task_id": "t", "Question": "q", "Annotator Metadata": {"Tools": tools}}


def test_parse_numbered_list_dedupes():
    assert parse_tool_names("1. a\n2) b\n\n3. a") == ["a", "b"]


def test_ambiguous_resolved_by_context_or_kept_open():
    [t] = build_labels([task("1. create_document\n2. add_table\n3. read_file")], CATALOG)
    by = {s.label: s for s in t.slots}
    assert by["create_document"].status == "exact"
    assert by["add_table"].acceptable == ["word-document-server__add_table"]  # word server in context
    assert sorted(by["read_file"].acceptable) == ["desktop-commander__read_file", "filesystem__read_file"]
    assert t.fully_scorable


def test_renamed_unavailable_dropped_unmapped():
    [t] = build_labels([task("1. get_ticker_info\n2. get-crypto-price\n3. open_document\n4. nope")], CATALOG)
    st = {s.label: s.status for s in t.slots}
    assert st == {"get_ticker_info": "renamed", "get-crypto-price": "unavailable",
                  "open_document": "dropped", "nope": "unmapped"}
    assert not t.fully_scorable and [s.label for s in t.scorable_slots] == ["get_ticker_info", "nope"]


def test_equivalent_servers_not_narrowed_by_context():
    cat = CATALOG + [{"id": "filesystem__list_directory", "server": "filesystem", "name": "list_directory"}]
    # filesystem is in context via list_directory, but read_file on desktop-commander does the same job.
    [t] = build_labels([task("1. list_directory\n2. read_file")], cat)
    read = next(s for s in t.slots if s.label == "read_file")
    assert sorted(read.acceptable) == ["desktop-commander__read_file", "filesystem__read_file"]
