"""Convert ToolRet (mangopy/ToolRet-*) tool docs into our catalog format.

ToolRet merges ~35 tool-use datasets, each with its own doc schema. We normalize
every doc to the same record shape as data/tools.json:

    {"id", "server", "name", "description", "title", "input_schema",
     "output_schema", "annotations", ...ToolRet extras}

so a retriever can index ToolRet distractors and real MCP tools together, and
cmr.eval.metrics can score ToolRet queries. Parameter formats handled:

  JSON-Schema-like  {"type": "dict", "properties": {...}, "required": [...]}   toolACE, ultraTool
  name -> spec      {"q": {"type": "str, optional", "description", "default"}}  apigen, gpt4tools
  name -> text      {"song_id": "Required. string. The unique ID ..."}         toolalpaca
  list of params    [{"name", "type" | "schema", "description", "required"}]   toolbench, OpenAPI-style
  none              code tools (gorilla, toolink, craft) -> {"type": "object"}
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

ID_PREFIX = "toolret__"

_TYPE_MAP = {
    "str": "string", "string": "string", "text": "string", "char": "string",
    "int": "integer", "integer": "integer", "long": "integer",
    "float": "number", "double": "number", "number": "number", "decimal": "number",
    "bool": "boolean", "boolean": "boolean",
    "list": "array", "array": "array", "tuple": "array", "set": "array",
    "dict": "object", "object": "object", "map": "object", "json": "object",
}


def norm_type(t: Any) -> tuple[str | None, bool]:
    """'str, optional' -> ('string', True); 'List[int]' -> ('array', False); unknown -> (None, ...)."""
    if not isinstance(t, str):
        return None, False
    s = t.strip().lower()
    optional = "optional" in s
    s = s.replace("optional", "").strip(" ,[]")
    head = re.split(r"[\[\s,|(]", s, maxsplit=1)[0]
    return _TYPE_MAP.get(head), optional


def _prop(spec: dict) -> dict:
    """Normalize one parameter spec to a JSON Schema property."""
    src = spec.get("schema") if isinstance(spec.get("schema"), dict) else spec
    out: dict[str, Any] = {}
    jt, _ = norm_type(src.get("type"))
    if jt:
        out["type"] = jt
    desc = spec.get("description") or src.get("description")
    if desc:
        out["description"] = str(desc).strip()
    for k in ("enum", "items", "default", "example"):
        v = src.get(k)
        if v not in (None, "", []):
            out[k] = v
    return out


def _is_required(spec: dict, type_str: Any) -> bool:
    r = spec.get("required")
    if isinstance(r, str):
        return r.strip().lower() == "true"
    if isinstance(r, bool):
        return r
    _, optional = norm_type(type_str)
    return not optional and spec.get("default") in (None, "")


def _from_param_list(params: list, default_required: bool | None = None) -> tuple[dict, list]:
    props, req = {}, []
    for p in params or []:
        if not isinstance(p, dict) or not p.get("name"):
            continue
        name = str(p["name"])
        props[name] = _prop(p)
        is_req = default_required if default_required is not None else _is_required(p, p.get("type"))
        if is_req:
            req.append(name)
    return props, req


def params_to_schema(doc: dict) -> dict:
    """Best-effort conversion of a ToolRet doc's parameters to an MCP inputSchema."""
    props: dict[str, Any] = {}
    req: list[str] = []
    p = doc.get("parameters", doc.get("doc_arguments"))

    if isinstance(p, dict) and isinstance(p.get("properties"), dict):        # JSON-Schema-like
        props = {k: _prop(v) if isinstance(v, dict) else {} for k, v in p["properties"].items()}
        req = [r for r in (p.get("required") or []) if r in props]
    elif isinstance(p, dict):
        for name, spec in p.items():
            if isinstance(spec, dict):                                       # name -> spec
                props[name] = _prop(spec)
                if _is_required(spec, spec.get("type")):
                    req.append(name)
            elif isinstance(spec, str):                                      # name -> "Required. string. ..."
                parts = [s.strip() for s in spec.split(".", 2)]
                jt = norm_type(parts[1])[0] if len(parts) > 1 else None
                props[name] = {"description": spec.strip(), **({"type": jt} if jt else {})}
                if spec.lower().startswith("required"):
                    req.append(name)
    elif isinstance(p, list):                                                # OpenAPI-style list
        props, req = _from_param_list(p)

    if "required_parameters" in doc or "optional_parameters" in doc:         # toolbench, t-eval
        rp, rr = _from_param_list(doc.get("required_parameters") or [], True)
        op, _ = _from_param_list(doc.get("optional_parameters") or [], False)
        props.update(rp)
        props.update({k: v for k, v in op.items() if k not in props})
        req += rr

    schema: dict[str, Any] = {"type": "object", "properties": props}
    if req:
        schema["required"] = sorted(set(req), key=req.index)
    return schema


def _description(doc: dict) -> str:
    parts = [str(doc.get("description") or "").strip()]
    for k in ("functionality", "func_description", "summary"):    # code tools keep their signature
        if doc.get(k):
            parts.append(str(doc[k]).strip())
    if isinstance(doc.get("tools"), list):                          # toolemu toolkits
        parts += [f"{t.get('name')}: {t.get('summary', '')}" for t in doc["tools"] if isinstance(t, dict)]
    return "\n".join(p for p in parts if p)


def source_of(toolret_id: str) -> str:
    return toolret_id.rsplit("_tool_", 1)[0] if "_tool_" in toolret_id else "unknown"


def convert_tool(toolret_id: str, doc: dict | str, subset: str) -> dict:
    if isinstance(doc, str):
        doc = json.loads(doc)
    src = source_of(toolret_id)
    desc = _description(doc)
    out = doc.get("output") or doc.get("template_response") or doc.get("responses") or doc.get("return_data")
    return {
        "id": f"{ID_PREFIX}{toolret_id}",
        "server": f"toolret-{src}",
        "name": str(doc.get("name") or doc.get("api_call") or toolret_id).strip(),
        "description": desc,
        "title": doc.get("name_for_human"),
        "input_schema": params_to_schema(doc),
        "output_schema": None,      # ToolRet return info is free text, not JSON Schema
        "annotations": None,
        "server_name": src,
        "category": doc.get("category_name") or doc.get("category") or doc.get("domain") or "",
        # ToolRet extras
        "origin": "toolret",
        "toolret_id": toolret_id,
        "toolret_subset": subset,   # web | code | customized
        "callable": False,          # descriptions only: no server behind them
        "low_info": len(desc) < 10,
        "return_hint": out if isinstance(out, str) else (json.dumps(out)[:500] if out else None),
    }


def convert_query(row: dict, subset_name: str) -> dict:
    labels = json.loads(row["labels"]) if isinstance(row["labels"], str) else row["labels"]
    return {
        "query_id": row["id"],
        "query": row["query"],
        "instruction": row.get("instruction") or "",
        "dataset": subset_name,
        "category": row.get("category") or "",
        "labels": [
            {"id": f"{ID_PREFIX}{l['id']}", "relevance": l.get("relevance", 1)}
            for l in labels if isinstance(l, dict) and l.get("id")
        ],
    }


# ---- overlap with LiveMCPBench ------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(_CAMEL.sub(" ", text).lower()) if len(t) > 1]


class OverlapIndex:
    """TF-IDF cosine between ToolRet tools and a small reference catalog.

    Finds *candidate* ToolRet tools that duplicate a real (LiveMCPBench) tool's
    capability. Duplicates must be kept out of distractor pools (they'd be unlabeled
    correct answers) and training data (test leakage). Lexical cosine is only a
    pre-filter: confirm candidates with embeddings or an LLM judge.
    """

    def __init__(self, reference: list[dict]):
        self.ref_ids = [t["id"] for t in reference]
        docs = [tokens(f"{t['name']} {t['name']} {t.get('description', '')[:400]}") for t in reference]
        df = Counter(tok for d in docs for tok in set(d))
        n = len(docs)
        self.idf = {tok: math.log((n + 1) / (c + 1)) + 1 for tok, c in df.items()}
        # Words absent from the reference get the highest idf: they still count toward a
        # tool's norm, so "searchRecalls" no longer scores 1.0 against a bare "search".
        self.oov_idf = math.log(n + 1) + 1
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, d in enumerate(docs):
            vec = self._vec(d)
            for tok, w in vec.items():
                self.postings[tok].append((i, w))

    def _vec(self, toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, self.oov_idf) for t, c in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def best_match(self, tool: dict) -> tuple[str | None, float]:
        vec = self._vec(tokens(f"{tool['name']} {tool['name']} {tool.get('description', '')[:400]}"))
        scores: dict[int, float] = defaultdict(float)
        for tok, w in vec.items():
            for i, rw in self.postings.get(tok, ()):
                scores[i] += w * rw
        if not scores:
            return None, 0.0
        i, s = max(scores.items(), key=lambda kv: kv[1])
        return self.ref_ids[i], round(s, 3)
