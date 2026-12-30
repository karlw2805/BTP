"""Reference-answer preparation (instructor-side; the agent never reads questions/).

    python prepare_references.py                  # resolve evidence anchors -> pages, print for manual review
    python prepare_references.py --freeze         # write questions/eval_resolved.json + FROZEN sha256

Procedure
 1. The instructor reads the six PDFs and writes reference_answer / key_points / evidence_anchors (eval.json).
 2. This script finds every PDF page on which all keywords of an anchor co-occur (same normalisation as
    citation checking) and prints the page text around the keywords, so the instructor can confirm that the
    page really supports the reference answer, and delete wrong pages by hand if needed.
 3. For unsupported questions it greps the forbidden terms so the "not reported" justification is checked.
 4. --freeze stores the resolved file and its SHA-256; evaluate.py refuses to run on an unfrozen or modified
    evaluation set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

from agent import norm_for_match
from corpus import PAGES, load_pages

HERE = os.path.dirname(os.path.abspath(__file__))
QDIR = os.path.join(HERE, "questions")

UNSUPPORTED_PROBES = {
    "U1": ["kwh", "kilowatt", "energy consumption", "carbon"],
    "U2": ["MATH benchmark", "MATH dataset", "Hendrycks"],
    "U3": ["GSM8K", "GSM-8K"],
    "U4": ["GPT-4"],
}


def resolve(questions: list[dict], pages: list[dict], verbose: bool = True) -> list[dict]:
    by_paper = {}
    for p in pages:
        by_paper.setdefault(p["paper"], []).append(p)
    out = []
    for q in questions:
        q = dict(q)
        ev = {}
        for a in q.get("evidence_anchors", []):
            keys = [norm_for_match(k) for k in a["all_of"]]
            hits = [p["page"] for p in by_paper.get(a["paper"], []) if all(k in norm_for_match(p["text"]) for k in keys)]
            ev.setdefault(a["paper"], set()).update(hits)
            if verbose:
                flag = "" if hits else "   <-- NO PAGE FOUND: fix this anchor"
                print(f"  {q['qid']} {a['paper']:<10} {a['all_of']} -> pages {hits}{flag}")
                for pg in hits[:2]:
                    text = next(p["text"] for p in by_paper[a["paper"]] if p["page"] == pg)
                    i = text.lower().find(a["all_of"][0].lower())
                    excerpt = re.sub(r"\s+", " ", text[max(0, i - 150): i + 350]) if i >= 0 else ""
                    print(f"      p.{pg}: ...{excerpt}...")
        q["evidence_pages"] = {k: sorted(v) for k, v in ev.items()}
        if q["type"] == "unsupported" and verbose:
            for term in UNSUPPORTED_PROBES.get(q["qid"], []):
                rx = re.compile(r"\b" + re.escape(term).replace("\\ ", r"\s+") + r"\b", re.I)
                hits = [(p["paper"], p["page"]) for p in pages if rx.search(p["text"])]
                print(f"  {q['qid']} probe {term!r}: {hits[:12]}{' ...' if len(hits) > 12 else ''}")
        out.append(q)
    return out


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval", choices=["eval"])
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(PAGES):
        raise SystemExit("build the corpus first: python corpus.py all")
    src = json.load(open(os.path.join(QDIR, f"{a.set}.json")))
    resolved = resolve(src["questions"], load_pages())
    out_path = os.path.join(QDIR, f"{a.set}_resolved.json")
    json.dump({"source_sha256": file_sha(os.path.join(QDIR, f"{a.set}.json")), "questions": resolved},
              open(out_path, "w"), indent=2)
    print(f"wrote {out_path}")
    if a.freeze:
        open(os.path.join(QDIR, f"{a.set}.FROZEN"), "w").write(file_sha(out_path) + "\n")
        print(f"frozen: {a.set}_resolved.json sha256={file_sha(out_path)[:16]}...")
