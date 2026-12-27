"""Ask a local LLM (Ollama) whether two tool descriptions are duplicates.

Used by scripts/build_pool.py for the embedding band where similarity alone can't
tell duplicates from related-but-different tools. On 20 hand-labeled pairs from that
band, qwen2.5:3b with this prompt agreed 15/20: no false "duplicate" calls, but it
missed 5 of 8 true duplicates, so it errs toward keeping a tool in the pool.

Standard library only: talks to Ollama's HTTP API with a JSON-schema constrained answer.
"""

from __future__ import annotations

import json
import urllib.request

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_URL = "http://localhost:11434"

PROMPT = """You compare two software tools (APIs) an AI agent can call.

First write, in at most 8 words each, the action and the object of each tool
(e.g. "get / current weather for a location"). Then answer "duplicate": true only
if the agent could use EITHER tool to fulfil the same user request: they perform
the same action on the same kind of data and return the same kind of result.
Wording, naming, provider and minor extra options don't matter.

Answer false if they act on different things, do different actions (search vs.
get details, read vs. format), or one is much broader or narrower than the other.

Tool A: {a}
Tool B: {b}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "tool_a_does": {"type": "string"},
        "tool_b_does": {"type": "string"},
        "duplicate": {"type": "boolean"},
    },
    "required": ["tool_a_does", "tool_b_does", "duplicate"],
}


def describe(t: dict, max_chars: int = 500) -> str:
    desc = " ".join(str(t.get("description") or "").split())[:max_chars]
    params = list((t.get("input_schema") or {}).get("properties", {}))[:10]
    return f"{t['name']} | {desc or '(no description)'} | parameters: {', '.join(params) or 'none'}"


def is_duplicate(a: dict, b: dict, model: str = DEFAULT_MODEL, url: str = DEFAULT_URL,
                 timeout: float = 120) -> bool:
    """True if the LLM calls the pair a duplicate. A reply that is cut off or not valid
    JSON is retried once with more room; if it still fails, raises ValueError."""
    for num_predict in (200, 600):
        try:
            return _ask(a, b, model, url, timeout, num_predict)
        except (json.JSONDecodeError, KeyError) as e:
            err = e
    raise ValueError(f"judge gave no valid answer for {a['name']!r} vs {b['name']!r}: {err}")


def _ask(a: dict, b: dict, model: str, url: str, timeout: float, num_predict: int) -> bool:
    body = {
        "model": model,
        "prompt": PROMPT.format(a=describe(a), b=describe(b)),
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0, "num_predict": num_predict},
    }
    req = urllib.request.Request(f"{url}/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return bool(json.loads(json.loads(r.read())["response"])["duplicate"])
