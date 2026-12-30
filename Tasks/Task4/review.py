"""Offline, reference-based evaluation. No API calls, model loads or credentials.

Export only review/packets.jsonl to a reviewer. Keep review/private_index.json
and episode paths separate until verdicts are locked. Import all validated
verdicts with a reviewer label; deterministic scoring is performed locally.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import evaluate as E
from audit import verify_episode
from corpus import CHUNKS, MANIFEST, PAGES, attach_page_segments, load_chunks, load_pages
from judge import review_packet, parse_verdict
from llm import atomic_json
from protocol import strict_object
from prepare_references import file_sha

HERE = Path(__file__).resolve().parent

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()

def raw_episode(res):
    return {k: v for k, v in res.items() if k not in ("score", "judge_error")}

def write_jsonl(path, rows):
    content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    if path.exists() and path.read_text() != content:
        raise RuntimeError(f"Existing file differs; preserve it: {path}")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)

def load(root):
    conf = json.loads((root/"config.json").read_text())
    cfg = conf["experiment"]
    for name, digest in cfg["code_hashes"].items():
        if file_sha(str(HERE/name)) != digest:
            raise RuntimeError(f"Code differs from experiment: {name}")
    args = cfg["args"]
    qs, qsha = E.load_questions(args["set"])
    if qsha != cfg["questions_sha256"]:
        raise RuntimeError("Frozen question hash differs")
    if args.get("limit"):
        qs = qs[:args["limit"]]
    man = json.loads(Path(MANIFEST).read_text())
    if man["build"] != cfg["corpus"]:
        raise RuntimeError("Frozen corpus manifest differs")
    current_papers = {k: {"versioned_id": v["versioned_id"], "sha256": v["sha256"]}
                      for k, v in man["papers"].items()}
    if current_papers != cfg["papers"]:
        raise RuntimeError("Frozen paper manifest differs")
    for path, expected in [(CHUNKS, man["build"]["chunks_sha256"]), (PAGES, man["build"]["pages_sha256"])] + [
            (HERE/p["file"], p["sha256"]) for p in man["papers"].values()]:
        if file_sha(str(path)) != expected:
            raise RuntimeError(f"Frozen corpus checksum mismatch: {path}")
    chunks = attach_page_segments(load_chunks(CHUNKS), load_pages(PAGES))
    jobs, episodes = [], {}
    for run in range(args["runs"]):
        for method in args["methods"]:
            for q in qs:
                path = root/method/f"run{run}"/f"{q['qid']}.json"
                if not path.is_file():
                    raise RuntimeError(f"Finish generation first: missing {path}")
                res = json.loads(path.read_text())
                if (res["method"], res["run"], res["qid"]) != (method, run, q["qid"]):
                    raise RuntimeError(f"Episode identity mismatch: {path}")
                verify_episode(res, chunks)
                jobs.append((run, method, q, str(path)))
                episodes[str(path)] = res
    packets, index = [], {}
    for run, method, q, path in jobs:
        res = episodes[path]
        ans = res["answer"]
        if q["type"] == "unsupported" or not ans or ans["status"] != "ANSWERED":
            continue   # deterministic outcome; no semantic rubric decision needed
        cits = [E.check_citation(c, res["read_ids"], chunks) for claim in ans["claims"] for c in claim["citations"]]
        payload, shape = review_packet(res, q, chunks, cits)
        digest = canonical_hash(raw_episode(res))
        blind_id = canonical_hash([canonical_hash(cfg), digest, method, run, q["qid"]])[:24]
        if blind_id in index:
            raise RuntimeError("Blind ID collision")
        packets.append({"blind_id": blind_id, "data": payload, "output_shape": shape})
        index[blind_id] = {"relative_path": str(Path(path).relative_to(root)),
                           "episode_sha256": digest}
    return conf, chunks, jobs, episodes, sorted(packets, key=lambda r: r["blind_id"]), index

def export(root, packets, index):
    folder = root/"review"
    folder.mkdir(exist_ok=True)
    write_jsonl(folder/"packets.jsonl", packets)
    path = folder/"private_index.json"
    if path.exists() and json.loads(path.read_text()) != index:
        raise RuntimeError("Saved review index does not match; preserve prior results.")
    if not path.exists():
        atomic_json(path, index)
    print(f"{len(packets)} answered, answerable cases require semantic review.")
    print(f"Share ONLY {folder/'packets.jsonl'} with your reviewer, not private_index.json.")

def apply(root, conf, chunks, jobs, episodes, packets, index, verdicts_path, reviewer):
    export(root, packets, index)
    expected = {p["blind_id"]: p for p in packets}
    submitted = {}
    for line_no, line in enumerate(verdicts_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = strict_object(line)
        if not isinstance(row, dict) or set(row) != {"blind_id", "verdict"}:
            raise ValueError(f"Line {line_no}: expected blind_id and verdict only")
        bid, verdict = row["blind_id"], row["verdict"]
        if not isinstance(bid, str) or bid not in expected or bid in submitted:
            raise ValueError(f"Line {line_no}: unknown/duplicate blind_id")
        data = expected[bid]["data"]
        # Validate actual excerpts and that support only points to valid citations.
        parse_verdict(json.dumps(verdict), data["key_points"], data["claims"])
        submitted[bid] = verdict
    if set(submitted) != set(expected):
        missing = sorted(set(expected)-set(submitted))
        raise ValueError(f"{len(missing)} missing semantic verdict(s): {missing[:10]}. No scores written.")
    by_path = {str(root / v["relative_path"]): (bid, submitted[bid])
               for bid, v in index.items()}
    pending = {}
    for run, method, q, path in jobs:
        res = episodes[path]
        review = by_path.get(path)
        sc = E.score(res, q, chunks, review[1] if review else None)
        # These were imported external reviews, not measured calls to a scoring endpoint.
        sc["judge_calls"] = 0
        sc["semantic_review"] = {"blind_id": review[0], "reviewer": reviewer} if review else None
        if sc["judge_verdict"]:
            sc["judge_verdict"].pop("attempts", None)
        if res.get("score") and res["score"] != sc:
            raise RuntimeError(f"Score already exists and differs: {path}; preserve before new adjudication.")
        pending[path] = sc
    receipt = {"reviewer": reviewer, "verdict_count": len(submitted),
               "verdict_sha256": canonical_hash(submitted), "packet_sha256": canonical_hash(packets),
               "note": "External reference-based judgments; reviewer label is user supplied. Not instructor or human verification unless independently established."}
    receipt_path = root/"review"/"receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
        raise RuntimeError("A different review is already recorded; do not overwrite.")
    write_jsonl(root/"review"/"accepted_verdicts.jsonl",
                [{"blind_id": bid, "verdict": submitted[bid]} for bid in sorted(submitted)])
    atomic_json(receipt_path, receipt)
    for path, sc in pending.items():
        res = episodes[path]
        res["score"] = sc
        E.atomic_json(path, res)
    generated, left = E.refresh_index(str(root), jobs)
    conf.update(generated=generated, scored=generated-left, review=receipt)
    atomic_json(root/"config.json", conf)
    print(f"Validated and scored {generated-left}/{generated} episodes; no inference calls.")

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "score"])
    ap.add_argument("result_dir", type=Path)
    ap.add_argument("--verdicts", type=Path)
    ap.add_argument("--reviewer", help="Actual model/person and protocol; not invented")
    a = ap.parse_args(argv)
    root = a.result_dir.resolve()
    if not (root/"config.json").is_file():
        ap.error("result directory lacks config.json")
    if a.action == "score" and (not a.verdicts or not (a.reviewer or "").strip()):
        ap.error("score requires --verdicts and --reviewer")
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        conf, chunks, jobs, episodes, packets, index = load(root)
        if a.action == "export":
            export(root, packets, index)
        else:
            apply(root, conf, chunks, jobs, episodes, packets, index, a.verdicts, a.reviewer.strip())

if __name__ == "__main__":
    main()
