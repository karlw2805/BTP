"""Corpus construction for Assignment 4.

    python corpus.py download      # resolve arXiv versions, download PDFs, record SHA-256
    python corpus.py build         # PyMuPDF extraction -> pages.jsonl -> chunks.jsonl (+ manifest)
    python corpus.py all           # both

Reproducibility contract
  * The first download resolves the *latest* arXiv version of each paper through the arXiv API and
    pins it in data/manifest.json. Later runs reuse the pinned version and refuse to continue if a
    file's SHA-256 changes. Pass --repin to deliberately re-resolve versions.
  * Extraction and chunking are pure functions of the PDF bytes + parameters below; the manifest
    stores the PyMuPDF version and a SHA-256 of chunks.jsonl so two machines can confirm they index
    the same corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PDF_DIR = os.path.join(DATA, "pdfs")
MANIFEST = os.path.join(DATA, "manifest.json")
PAGES = os.path.join(DATA, "pages.jsonl")
CHUNKS = os.path.join(DATA, "chunks.jsonl")

CHUNK_WORDS = 300
OVERLAP_WORDS = 50
UA = "IITR-BTP-AgenticSystems/1.0 (research use; mailto:you@example.com)"

PAPERS = [
    {"key": "react", "arxiv_id": "2210.03629", "alias": "ReAct",
     "title": "ReAct: Synergizing Reasoning and Acting in Language Models"},
    {"key": "toolformer", "arxiv_id": "2302.04761", "alias": "Toolformer",
     "title": "Toolformer: Language Models Can Teach Themselves to Use Tools"},
    {"key": "reflexion", "arxiv_id": "2303.11366", "alias": "Reflexion",
     "title": "Reflexion: Language Agents with Verbal Reinforcement Learning"},
    {"key": "selfrefine", "arxiv_id": "2303.17651", "alias": "Self-Refine",
     "title": "Self-Refine: Iterative Refinement with Self-Feedback"},
    {"key": "tot", "arxiv_id": "2305.10601", "alias": "Tree of Thoughts",
     "title": "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"},
    {"key": "genagents", "arxiv_id": "2304.03442", "alias": "Generative Agents",
     "title": "Generative Agents: Interactive Simulacra of Human Behavior"},
]
PAPER_BY_KEY = {p["key"]: p for p in PAPERS}


# ----------------------------------------------------------------------------------------- download
def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def resolve_latest_versions(ids: list[str]) -> dict:
    """arXiv Atom API -> {base_id: 'vN'}."""
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(ids) + f"&max_results={len(ids)}"
    root = ET.fromstring(_get(url))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = {}
    for e in root.findall("a:entry", ns):
        m = re.search(r"abs/(\d{4}\.\d{4,5})(v\d+)$", e.find("a:id", ns).text.strip())
        if m:
            out[m.group(1)] = m.group(2)
    missing = set(ids) - set(out)
    if missing:
        raise RuntimeError(f"arXiv API did not return versions for {missing}")
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict:
    if os.path.exists(MANIFEST):
        return json.load(open(MANIFEST))
    return {"papers": {}}


def save_manifest(m: dict):
    os.makedirs(DATA, exist_ok=True)
    json.dump(m, open(MANIFEST, "w"), indent=2)


def download(repin: bool = False):
    os.makedirs(PDF_DIR, exist_ok=True)
    man = load_manifest()
    pinned = {k: v.get("version") for k, v in man["papers"].items()}
    need_resolve = repin or any(not pinned.get(p["key"]) for p in PAPERS)
    latest = resolve_latest_versions([p["arxiv_id"] for p in PAPERS]) if need_resolve else {}
    for p in PAPERS:
        key = p["key"]
        entry = man["papers"].get(key, {})
        version = latest[p["arxiv_id"]] if (repin or not entry.get("version")) else entry["version"]
        vid = f"{p['arxiv_id']}{version}"
        path = os.path.join(PDF_DIR, f"{key}_{vid}.pdf")
        if not os.path.exists(path):
            url = f"https://arxiv.org/pdf/{vid}"
            print(f"downloading {url}")
            data = _get(url, timeout=120)
            if not data.startswith(b"%PDF"):
                raise RuntimeError(f"{url} did not return a PDF")
            open(path, "wb").write(data)
            time.sleep(3.0)  # arXiv asks for >=3 s between automated requests
        digest = sha256_file(path)
        if entry.get("sha256") and entry.get("version") == version and entry["sha256"] != digest:
            raise RuntimeError(f"SHA-256 mismatch for {key}: manifest {entry['sha256']} vs file {digest}")
        man["papers"][key] = {**p, "version": version, "versioned_id": vid,
                              "url": f"https://arxiv.org/pdf/{vid}", "file": os.path.relpath(path, HERE),
                              "sha256": digest, "bytes": os.path.getsize(path),
                              "downloaded_at": entry.get("downloaded_at")
                              or datetime.now(timezone.utc).isoformat(timespec="seconds")}
        print(f"  {key:<11} {vid:<14} sha256={digest[:16]}...")
    save_manifest(man)


# ----------------------------------------------------------------------------------------- extract
def clean_page_text(raw: str) -> str:
    t = unicodedata.normalize("NFKC", raw)          # also expands ligatures such as "ﬁ" -> "fi"
    t = t.replace("­", "")                     # soft hyphen
    t = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", t)    # de-hyphenate words split across lines
    return t


_REF_START = re.compile(r"^\s*(references|bibliography)\s*$", re.I)
_REF_END = re.compile(r"^\s*(appendix|appendices|supplementary material|[A-H](\.\d+)?|"
                      r"[A-H]\.?\d?\s+[A-Z][a-z]+(\s+[A-Za-z]+){0,6})\s*$", re.I)
# an appendix heading is often a lone letter ("A") on its own line followed by the title on the next line


def _is_appendix_heading(line: str, nxt: str) -> bool:
    l = line.strip()
    if not l[:1].isupper() or re.search(r"\d{4}", l) or not _REF_END.match(l):
        return False
    if re.fullmatch(r"[A-H](\.\d+)?", l):
        # lone letter: only a heading if the next line looks like a title (short, no comma/year/period end)
        n = nxt.strip()
        return bool(n) and n[:1].isupper() and len(n) < 60 and n.count(",") <= 3 and not re.search(r"\d{4}", n) \
            and not n.endswith((".", ",")) and " et al" not in n
    return True


def extract_pages(pdf_path: str) -> list[dict]:
    """[{page, text, in_refs_flags}] — page numbers are 1-based PDF page indices."""
    import pymupdf  # PyMuPDF >= 1.24
    out, in_refs = [], False
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = clean_page_text(page.get_text("text"))
            lines, flags = [], []
            raw_lines = text.split("\n")
            for j, line in enumerate(raw_lines):
                if _REF_START.match(line):
                    in_refs = True
                elif in_refs and _is_appendix_heading(line, raw_lines[j + 1] if j + 1 < len(raw_lines) else ""):
                    in_refs = False
                lines.append(line)
                flags.append(in_refs)
            out.append({"page": i + 1, "lines": lines, "ref_flags": flags})
    return out


def chunk_paper(key: str, arxiv_id: str, pages: list[dict], size: int = CHUNK_WORDS,
                overlap: int = OVERLAP_WORDS, drop_references: bool = True) -> tuple[list[dict], int]:
    words = []  # (word, page, in_refs)
    for p in pages:
        for line, flag in zip(p["lines"], p["ref_flags"]):
            for w in line.split():
                words.append((w, p["page"], flag))
    stride = size - overlap
    chunks, dropped, j, i = [], 0, 0, 0
    while i < len(words):
        win = words[i:i + size]
        ref_frac = sum(f for _, _, f in win) / len(win)
        if drop_references and ref_frac > 0.6:
            dropped += 1
        else:
            chunks.append({"chunk_id": f"{key}-{j:03d}", "paper": key, "arxiv_id": arxiv_id,
                           "page_start": win[0][1], "page_end": win[-1][1],
                           "word_start": i, "n_words": len(win),
                           "text": " ".join(w for w, _, _ in win)})
        j += 1  # ids stay stable whether or not reference chunks are dropped
        if i + size >= len(words):
            break
        i += stride
    return chunks, dropped


def build(drop_references: bool = True):
    import pymupdf
    man = load_manifest()
    if len(man["papers"]) != len(PAPERS):
        sys.exit("run `python corpus.py download` first")
    all_chunks, page_rows = [], []
    for p in PAPERS:
        e = man["papers"][p["key"]]
        path = os.path.join(HERE, e["file"])
        if sha256_file(path) != e["sha256"]:
            sys.exit(f"checksum mismatch for {path}")
        pages = extract_pages(path)
        for pg in pages:
            page_rows.append({"paper": p["key"], "arxiv_id": e["versioned_id"], "page": pg["page"],
                              "text": "\n".join(pg["lines"])})
        chunks, dropped = chunk_paper(p["key"], e["versioned_id"], pages, drop_references=drop_references)
        e.update({"n_pages": len(pages), "n_chunks": len(chunks), "n_reference_chunks_dropped": dropped})
        all_chunks.extend(chunks)
        print(f"  {p['key']:<11} pages={len(pages):>3} chunks={len(chunks):>3} ref_chunks_dropped={dropped}")
    with open(PAGES, "w") as f:
        for r in page_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(CHUNKS, "w") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    man["build"] = {"pymupdf_version": pymupdf.VersionBind, "chunk_words": CHUNK_WORDS,
                    "overlap_words": OVERLAP_WORDS, "drop_references": drop_references,
                    "n_chunks": len(all_chunks), "chunks_sha256": sha256_file(CHUNKS),
                    "pages_sha256": sha256_file(PAGES)}
    save_manifest(man)
    print(f"wrote {len(all_chunks)} chunks; chunks.jsonl sha256={man['build']['chunks_sha256'][:16]}...")


def load_chunks(path: str = CHUNKS) -> dict:
    return {c["chunk_id"]: c for c in map(json.loads, open(path))}


def attach_page_segments(chunks: dict, pages: list[dict]) -> dict:
    """Recover exact page boundaries from frozen word offsets, without rebuilding the corpus."""
    streams = {}
    for pg in sorted(pages, key=lambda p: (p['paper'], p['page'])):
        streams.setdefault(pg['paper'], []).extend((w, pg['page']) for w in pg['text'].split())
    for c in chunks.values():
        win = streams[c['paper']][c['word_start']:c['word_start'] + c['n_words']]
        if ' '.join(w for w, _ in win) != c['text'] or not win or (win[0][1], win[-1][1]) != (c['page_start'], c['page_end']):
            raise ValueError(f"Frozen page offsets do not match {c['chunk_id']}")
        seg = {}
        for w, page in win:
            seg.setdefault(page, []).append(w)
        c['page_segments'] = {str(page): ' '.join(ws) for page, ws in seg.items()}
    return chunks


def load_pages(path: str = PAGES) -> list[dict]:
    return [json.loads(l) for l in open(path)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "build", "all"])
    ap.add_argument("--repin", action="store_true", help="re-resolve latest arXiv versions")
    ap.add_argument("--keep-references", action="store_true", help="do not drop bibliography chunks")
    a = ap.parse_args()
    if a.cmd in ("download", "all"):
        download(a.repin)
    if a.cmd in ("build", "all"):
        build(drop_references=not a.keep_references)
