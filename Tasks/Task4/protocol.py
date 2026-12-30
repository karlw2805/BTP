"""Finite, action-specific JSON grammar for llama.cpp. No reference-answer access.

GBNF is the decoding constraint; Python validates independently. The only state
used for action masks is the already-enforced legal action/read set. Citation
identifiers/quotes are NOT masked against the evidence: grounding is scored.
"""
from __future__ import annotations
import json, re, hashlib

VERSION = "task4-gbnf-v3"
QUERY_MAX = 180
JUSTIFICATION_MAX = 180
REASON_MAX = 500
CLAIM_MAX = 600
QUOTE_MAX = 420
MAX_CLAIMS = 8
MAX_CITATIONS = 3
FINISH_MAX_TOKENS = 4096
ACTION_MAX_TOKENS = FINISH_MAX_TOKENS  # action is chosen by the model, not a separate hidden call
METHODS = ("direct", "rag", "decomp", "rag_reflect", "agent", "agent_reflect")
AGENT_METHODS = ("agent", "agent_reflect")
REFLECT_METHODS = ("rag_reflect", "agent_reflect")

def strict_object(raw):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate JSON key: " + k)
            out[k] = v
        return out
    def reject_constant(x):
        raise ValueError("non-JSON constant: " + x)
    obj = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("expected exactly one JSON object")
    return obj

def make_spec(method, *, actions=("finish",), legal_read_ids=()):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    actions = tuple(a for a in ("search", "read", "finish") if a in actions)
    ids = tuple(sorted(set(legal_read_ids)))
    if not actions or "finish" not in actions:
        raise ValueError("finish must remain legal")
    if method not in AGENT_METHODS and actions != ("finish",):
        raise ValueError("non-agent model may only finish")
    if "read" in actions and not ids:
        raise ValueError("read mask empty")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]{1,48}", x) for x in ids):
        raise ValueError("unsafe chunk ID")
    return {"method": method, "actions": list(actions), "legal_read_ids": list(ids) if "read" in actions else []}

def grammar_for(spec):
    """Generate one compact GBNF. Fixed key order; bounded fields/whitespace.
    JSON strings use literal Unicode or ordinary escapes (not unicode escapes).
    Query disallows braces, backslashes, quotes, controls; starts alphanumeric.
    Other prose has bounded length; actual quote strings can contain braces.
    """
    def literal(s): return json.dumps(s, ensure_ascii=False) + " ws"
    def key(k): return literal(json.dumps(k)) + " " + literal(":")
    def string_lit(s): return literal(json.dumps(s))
    def obj(*fields): return literal("{") + " " + (" " + literal(",") + " ").join(fields) + " " + literal("}")
    def array(item, lo, hi):
        contents = f'{item} ({literal(",")} {item}){{0,{hi-1}}}'
        if lo == 0: contents = f"({contents})?"
        return literal("[") + " " + contents + " " + literal("]")
    def quoted(inner): return r'"\"" ' + inner + r' "\"" ws'
    # Simple character classes plus JSON escapes. Restrict malformed punctuation
    # inside queries and justifications at generation time, not after sampling.
    rules = {
        "root": "ws (" + " | ".join(spec["actions"]) + ")",
        "ws": r'[ \t\r\n]{0,1}',
        "query-char": r'[^"\\{}\x00-\x1F\x7F]',
        "plain-char": r'[^"\\{}\x00-\x1F\x7F] | "\\" ["\\/bfnrt]',
        "prose-char": r'[^"\\\x00-\x1F\x7F] | "\\" ["\\/bfnrt]',
        "query": quoted(f"[A-Za-z0-9] query-char{{0,{QUERY_MAX-1}}}"),
        "justification": quoted(f"plain-char{{1,{JUSTIFICATION_MAX}}}"),
        "reason": quoted(f"plain-char{{1,{REASON_MAX}}}"),
        "claim-text": quoted(f"prose-char{{1,{CLAIM_MAX}}}"),
        "quote-text": quoted(f"prose-char{{1,{QUOTE_MAX}}}"),
        "chunk-id": quoted("[A-Za-z0-9_-]{1,48}"),
        "arxiv-id": quoted('[0-9]{4} "." [0-9]{4,5} ("v" [1-9] [0-9]{0,2})?'),
        "page": "[1-9] [0-9]{0,3} ws",
        "k": "[1-5] ws",
        "citation": obj(key("arxiv_id")+" arxiv-id", key("page")+" page", key("chunk_id")+" chunk-id", key("quote")+" quote-text"),
        "citations": array("citation", 0, MAX_CITATIONS),  # empty allowed: count as grounding failure
        "claims": array("claim", 1, MAX_CLAIMS),
        "answered": obj(key("status")+" "+string_lit("ANSWERED"), key("claims")+" claims"),
        "abstain": obj(key("status")+" "+string_lit("INSUFFICIENT EVIDENCE"), key("reason")+" reason"),
        "answer": "answered | abstain",
        "finish-args": obj(key("answer")+" answer"),
        "finish": obj(key("action")+" "+string_lit("finish"), key("justification")+" justification", key("args")+" finish-args"),
    }
    if spec["method"] == "direct":
        rules["claim"] = obj(key("text")+" claim-text")
    else:
        rules["claim"] = obj(key("text")+" claim-text", key("citations")+" citations")
    if "search" in spec["actions"]:
        rules["search-args"] = obj(key("query")+" query", key("k")+" k")
        rules["search"] = obj(key("action")+" "+string_lit("search"), key("justification")+" justification", key("args")+" search-args")
    if "read" in spec["actions"]:
        rules["legal-id"] = " | ".join(string_lit(cid) for cid in spec["legal_read_ids"])
        rules["read-args"] = obj(key("chunk_id")+" legal-id")
        rules["read"] = obj(key("action")+" "+string_lit("read"), key("justification")+" justification", key("args")+" read-args")
    return "\n".join(f"{name} ::= {expr}" for name, expr in rules.items())+"\n"

def grammar_sha(spec):
    return hashlib.sha256(grammar_for(spec).encode()).hexdigest()

def validate_output(obj, spec):
    """Independent strict JSON/shape/range check; no citation scoring here."""
    def require(ok, msg):
        if not ok: raise ValueError(msg)
    def fields(o, expected):
        require(isinstance(o, dict) and set(o) == set(expected), f"expected keys {expected}")
    def txt(v, n, *, plain=False):
        require(isinstance(v, str) and bool(v.strip()) and len(v) <= n, f"empty/overlong string (max {n})")
        if plain: require(not any(c in v for c in "{}"), "braces not allowed in this field")
    fields(obj, ("action","justification","args"))
    act, args = obj["action"], obj["args"]
    require(act in spec["actions"], "action outside current legal set")
    txt(obj["justification"], JUSTIFICATION_MAX, plain=True)
    if act == "search":
        fields(args, ("query","k"))
        q = args["query"]
        txt(q, QUERY_MAX, plain=True)
        require(re.fullmatch(r'[A-Za-z0-9][^"\\{}\x00-\x1f\x7f]*', q) is not None, "invalid query characters")
        require(type(args["k"]) is int and 1 <= args["k"] <= 5, "k outside 1..5")
    elif act == "read":
        fields(args, ("chunk_id",))
        require(args["chunk_id"] in spec["legal_read_ids"], "read ID outside legal set")
    else:
        fields(args, ("answer",))
        a = args["answer"]
        require(isinstance(a, dict), "answer not an object")
        if a.get("status") == "INSUFFICIENT EVIDENCE":
            fields(a, ("status","reason"))
            txt(a["reason"], REASON_MAX, plain=True)
        else:
            fields(a, ("status","claims"))
            require(a["status"] == "ANSWERED", "invalid answer status")
            require(isinstance(a["claims"], list) and 1 <= len(a["claims"]) <= MAX_CLAIMS, "invalid claims count")
            for c in a["claims"]:
                direct = spec["method"] == "direct"
                fields(c, ("text",) if direct else ("text","citations"))
                txt(c["text"], CLAIM_MAX)
                if direct: continue
                require(isinstance(c["citations"], list) and len(c["citations"]) <= MAX_CITATIONS, "invalid citation count")
                for cit in c["citations"]:
                    fields(cit, ("arxiv_id","page","chunk_id","quote"))
                    require(isinstance(cit["arxiv_id"],str) and re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}(v[1-9][0-9]{0,2})?",cit["arxiv_id"]), "invalid arXiv ID format")
                    require(type(cit["page"]) is int and 1 <= cit["page"] <= 9999, "invalid page")
                    require(isinstance(cit["chunk_id"],str) and re.fullmatch(r"[A-Za-z0-9_-]{1,48}",cit["chunk_id"]), "invalid citation ID format")
                    txt(cit["quote"], QUOTE_MAX)
    return obj

REJECT_PREFIX = "[TASK4_REJECTED:"
def rejected(reason): return REJECT_PREFIX + reason + "]"
def rejection_reason(raw):
    if isinstance(raw, str) and raw.startswith(REJECT_PREFIX) and raw.endswith("]"):
        return raw[len(REJECT_PREFIX):-1]
    return None
