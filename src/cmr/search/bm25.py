"""BM25 keyword search over tool records (name + description + parameter names).

Okapi BM25 with an inverted index and numpy score accumulation: no external search
library, fast enough for ~45k tools x ~8k queries on a laptop.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by can do for from get given has have i in into is it its me my of on "
    "or our so that the their them then this to was we what when which will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """'getCurrentTime of NYC_stock' -> ['current', 'time', 'nyc', 'stock'] (camel/snake split)."""
    return [t for t in _TOKEN.findall(_CAMEL.sub(" ", text).lower())
            if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def tool_document(t: dict) -> str:
    params = " ".join((t.get("input_schema") or {}).get("properties", {}))
    return f"{t['name']} {t.get('title') or ''} {t.get('description') or ''} {params}"


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.n = len(docs)
        lens = np.array([len(d) for d in docs], dtype=np.float32)
        norm = k1 * (1 - b + b * lens / max(lens.mean(), 1e-9))
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for tok, tf in Counter(d).items():
                postings[tok].append((i, tf))
        self.index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tok, plist in postings.items():
            ids = np.fromiter((i for i, _ in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((f for _, f in plist), dtype=np.float32, count=len(plist))
            idf = math.log(1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5))
            self.index[tok] = (ids, (idf * tf * (k1 + 1) / (tf + norm[ids])).astype(np.float32))

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for tok in set(query):          # each query word counts once
            if tok in self.index:
                ids, w = self.index[tok]
                s[ids] += w
        return s

    def search(self, query: list[str], k: int) -> list[int]:
        """Indices of the top-k documents with a positive score, best first."""
        s = self.scores(query)
        k = min(k, int((s > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        return top[np.argsort(-s[top], kind="stable")].tolist()


class ToolIndex:
    """BM25 over tool records; returns tool ids."""

    def __init__(self, tools: list[dict], **bm25_args):
        self.ids = [t["id"] for t in tools]
        self.bm25 = BM25([tokenize(tool_document(t)) for t in tools], **bm25_args)

    def search(self, query: str, k: int = 100) -> list[str]:
        return [self.ids[i] for i in self.bm25.search(tokenize(query), k)]


def interleave(rankings: list[list[str]], k: int) -> list[str]:
    """Round-robin merge of several rankings (one per sub-query), dropping repeats."""
    out, seen = [], set()
    for rank in range(max((len(r) for r in rankings), default=0)):
        for r in rankings:
            if rank < len(r) and r[rank] not in seen:
                seen.add(r[rank])
                out.append(r[rank])
                if len(out) == k:
                    return out
    return out
