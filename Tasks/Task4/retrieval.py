"""BM25 retrieval (from scratch) and the tool environment — the agent's ONLY window onto the corpus."""
from __future__ import annotations

import math
import re
from collections import Counter

from corpus import PAPER_BY_KEY

STOPWORDS = set("""a an and are as at be by can do does for from has have how in is it its of on or
that the their them these this to was were what when where which while who why with without
into than then there they not but if also such using use used between""".split())

K_DEFAULT = 5
FILLER = {"difference", "differ", "between", "compare", "each", "both", "role", "treatment", "mechanisms", "come"}
SNIPPET_WORDS = 40


def _stem(w: str) -> str:
    # deliberately tiny, deterministic plural/inflection stripping
    for suf in ("ings", "ing", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4 and not w.endswith("ss"):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 with k1=1.5, b=0.75 and idf = ln(1 + (N - df + .5)/(df + .5)).

    Each passage is indexed together with its paper's short alias (e.g. "Reflexion", "Tree of Thoughts")
    so that a query naming a paper can target that paper — needed for comparative questions.
    """

    def __init__(self, chunks: dict, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.paper = {cid:c["paper"] for cid,c in chunks.items()}
        self.ids = sorted(chunks)  # deterministic order for tie-breaking
        self.tf, self.len = {}, {}
        df = Counter()
        for cid in self.ids:
            c = chunks[cid]
            toks = tokenize(PAPER_BY_KEY.get(c["paper"], {}).get("alias", "") + " " + c["text"])
            self.tf[cid] = Counter(toks)
            self.len[cid] = len(toks)
            df.update(set(toks))
        self.N = len(self.ids)
        self.avgdl = sum(self.len.values()) / max(self.N, 1)
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: str) -> list[tuple[float, str]]:
        q = Counter(tokenize(query))
        out = []
        for cid in self.ids:
            tf, dl, s = self.tf[cid], self.len[cid], 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                out.append((s, cid))
        out.sort(key=lambda x: (-x[0], x[1]))
        return out

    def rank(self, query: str, k: int, paper=None) -> list[str]:
        return [cid for _, cid in self.scores(query) if paper is None or self.paper[cid] == paper][:k]


def snippet(text: str, query: str, n: int = SNIPPET_WORDS) -> str:
    """Best n-word window by number of query-term hits (ties -> earliest)."""
    words = text.split()
    if len(words) <= n:
        return text
    q = set(tokenize(query))
    hits = [1 if (tokenize(w) and tokenize(w)[0] in q) else 0 for w in words]
    best, best_i, cur = -1, 0, sum(hits[:n])
    for i in range(0, len(words) - n + 1):
        if i:
            cur += hits[i + n - 1] - hits[i - 1]
        if cur > best:
            best, best_i = cur, i
    pre = "... " if best_i else ""
    post = " ..." if best_i + n < len(words) else ""
    return pre + " ".join(words[best_i:best_i + n]) + post


class ToolEnv:
    """Executes tools. Enforces access rules independently of the controller (defence in depth)."""

    def __init__(self, chunks: dict, index: BM25):
        self._chunks, self._index = chunks, index
        self.returned: set[str] = set()
        self.read_ids: list[str] = []

    def search(self, query: str, k: int = K_DEFAULT, paper=None) -> list[dict]:
        ids = self._index.rank(query, max(1, min(int(k), K_DEFAULT)), paper=paper)
        self.returned.update(ids)
        res = []
        for cid in ids:
            c = self._chunks[cid]
            res.append({"chunk_id": cid, "arxiv_id": c["arxiv_id"],
                        "paper_title": PAPER_BY_KEY[c["paper"]]["title"],
                        "page": c["page_start"] if c["page_start"] == c["page_end"]
                        else f"{c['page_start']}-{c['page_end']}",
                        "snippet": snippet(c["text"], query)})
        return res

    def read(self, chunk_id: str) -> dict:
        if chunk_id not in self.returned:
            raise PermissionError(f"{chunk_id} was not returned by any search in this episode")
        if chunk_id in self.read_ids:
            raise PermissionError(f"{chunk_id} was already read")
        self.read_ids.append(chunk_id)
        c = self._chunks[chunk_id]
        return {"chunk_id": chunk_id, "arxiv_id": c["arxiv_id"],
                "paper_title": PAPER_BY_KEY[c["paper"]]["title"],
                "page_start": c["page_start"], "page_end": c["page_end"], "text": c["text"],
                "page_segments": c.get("page_segments", {})}


def papers_named(question: str) -> list[str]:
    """Paper keys whose alias literally appears in the question (string match on the question only)."""
    q = question.lower()
    return [k for k, p in PAPER_BY_KEY.items() if p["alias"].lower() in q]


def focused_query(question: str, paper: str, others: list[str]) -> str:
    """Paper alias + the question's content words, with the other papers' names and comparison filler removed."""
    text = question
    for o in others:
        if o != paper:
            text = re.sub(re.escape(PAPER_BY_KEY[o]["alias"]), " ", text, flags=re.I)
    words = [w for w in re.findall(r"[A-Za-z0-9-]+", text) if w.lower() not in STOPWORDS | FILLER]
    return PAPER_BY_KEY[paper]["alias"] + " " + " ".join(words)
