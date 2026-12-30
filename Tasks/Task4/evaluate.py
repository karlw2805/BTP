"""Run the experiment and save results. No reports, no analysis.

    python evaluate.py --runs 3 --tag kaggle_v3  # six methods x 16 questions x 3 runs

Saved in results/<tag>/:
    config.json                      model/provider settings, corpus + question-set hashes, budgets
    <method>/run<k>/<qid>.json       full episode trace (every prompt, raw reply, proposal, validation, observation)
                                     + "score" (rubric correctness, citation validity, evidence support, J)
    results.jsonl                    one line per saved episode (including pending judgments)
    llm_logs/run<k>.jsonl            every LLM request and response
    llm_logs/cache_run<k>.json         response cache: rerunning resumes saved calls
"""
from __future__ import annotations

import argparse
import json
import os
import re
import fcntl
from local_llm import LlamaCppClient

from agent import MAX_LLM_CALLS, TOOL_BUDGET, Policy, citation_checks, run_episode
from protocol import METHODS
from llm import LoggingCachedClient, atomic_json
from corpus import CHUNKS, MANIFEST, PAGES, load_chunks, load_pages, attach_page_segments
from prepare_references import QDIR, file_sha
from prompts import ABSTAIN
from retrieval import BM25
from judge import review_packet, parse_verdict
from audit import verify_episode

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE_TOLERANCE = 1  # retrieval diagnostic only; never used to determine correctness or support


def resume_config(config_path, config):
    if not os.path.exists(config_path):
        atomic_json(config_path, {'experiment': config})
    elif json.load(open(config_path)).get('experiment') != config:
        raise SystemExit('Existing results use different settings/code. Preserve them and choose a new --tag.')


# ============================================================================================ scoring
def answer_text(ans) -> str:
    if not ans or ans["status"] == ABSTAIN:
        return ""
    return (" ".join(c["text"] for c in ans["claims"])).strip()


def match_key_points(text: str, q: dict) -> list[str]:
    hit = []
    for kp in q.get("key_points", []):
        if any(re.search(p, text, re.I) for p in kp["any"]):
            hit.append(kp["id"])
    return hit


def check_citation(cit: dict, read_ids: list, chunks: dict) -> dict:
    cid = str(cit.get("chunk_id", ""))
    c = chunks.get(cid)
    r = {"chunk_id": cid, "read": cid in read_ids, "exists": c is not None}
    r.update(citation_checks(cit, c))
    r["valid"] = all(r[k] for k in ("read", "exists", "arxiv_ok", "page_ok", "quote_ok", "quote_on_page"))
    r["page"] = cit.get("page")
    r["paper"] = c["paper"] if c else None
    r["pages"] = (c["page_start"], c["page_end"]) if c else None
    return r


def on_evidence_page(chunk: dict, pages: list[int]) -> bool:
    return any(chunk["page_start"] - PAGE_TOLERANCE <= p <= chunk["page_end"] + PAGE_TOLERANCE for p in pages)


def reference_page_covered(paper: str, valid_cits: list[dict], q: dict, chunks: dict) -> bool:
    pages = q.get("evidence_pages", {}).get(paper)
    for c in valid_cits:
        if c["paper"] != paper:
            continue
        ch = chunks[c["chunk_id"]]
        if pages:
            if c["page"] in pages:
                return True
        else:  # unresolved anchors: passage must itself contain one of this paper's key points
            if any(re.search(p, ch["text"], re.I) for kp in q.get("key_points", []) if kp["paper"] == paper
                   for p in kp["any"]):
                return True
    return False


def score(res: dict, q: dict, chunks: dict, submitted_verdict) -> dict:
    ans = res['answer']
    abstained = bool(ans) and ans['status'] == ABSTAIN
    answered = bool(ans) and ans['status'] == 'ANSWERED'
    answerable = q['type'] != 'unsupported'
    claims = ans['claims'] if answered else []
    regex_hits = match_key_points(answer_text(ans), q) if answered else []
    cits = [check_citation(cit, res['read_ids'], chunks) for c in claims for cit in c['citations']]
    uncited = sum(not c['citations'] for c in claims)
    valid_cits = [c for c in cits if c['valid']]
    citation_valid = bool(answered and cits and not uncited and all(c['valid'] for c in cits))
    page_coverage = {p: reference_page_covered(p, valid_cits, q, chunks) for p in q['papers']} if answerable else {}
    verdict, kps, supported_papers = None, [], set()
    if answerable and answered:
        if submitted_verdict is None:
            raise ValueError('Missing semantic review for answered answerable case')
        payload, _ = review_packet(res, q, chunks, cits)
        verdict = parse_verdict(json.dumps(submitted_verdict), payload['key_points'], payload['claims'])
        kps = verdict['key_points_met']
        papers_hit = {kp['paper'] for kp in q.get('key_points', []) if kp['id'] in kps}
        correct = (verdict['responsive'] and not verdict['material_error'] and len(kps) >= q['min_key_points']
                   and set(q['papers']) <= papers_hit)
        for claim, check in zip(claims, verdict['claim_checks']):
            if check['fully_supported']:
                supported_papers.update(chunks[claim['citations'][j]['chunk_id']]['paper'] for j in check['supporting_citations'])
        evidence_supported = bool(citation_valid and all(c['fully_supported'] for c in verdict['claim_checks'])
                                  and set(q['papers']) <= supported_papers)
    elif answerable:
        correct, evidence_supported = False, False
    else:
        correct, evidence_supported = abstained, None
    evidence_valid = evidence_supported if answerable else abstained
    def touched(ids, paper):
        pages = q.get('evidence_pages', {}).get(paper) or []
        return any(chunks[i]['paper'] == paper and (not pages or on_evidence_page(chunks[i], pages)) for i in ids)
    J = 10 * (not correct) + 5 * (not evidence_valid) + 0.1 * res['total_cost'] + 0.02 * res['n_llm_calls']
    return {'qid': q['qid'], 'type': q['type'], 'answered': answered, 'abstained': abstained,
            'no_answer': ans is None, 'correct': bool(correct), 'key_points_hit': kps, 'regex_key_points_hit': regex_hits,
            'judge_verdict': verdict, 'judge_calls': 0,
            'n_citations': len(cits), 'n_valid_citations': len(valid_cits), 'uncited_claims': uncited,
            'citation_valid': citation_valid, 'citations': cits, 'reference_page_coverage': page_coverage,
            'per_paper_supported': {p: p in supported_papers for p in q['papers']} if answerable else {},
            'evidence_supported': evidence_supported, 'evidence_valid': bool(evidence_valid),
            'ref_evidence_retrieved': {p: touched(res['retrieved_ids'], p) for p in q['papers']},
            'ref_evidence_read': {p: touched(res['read_ids'], p) for p in q['papers']},
            'papers_read': sorted({chunks[i]['paper'] for i in res['read_ids']}),
            'success': bool(correct and evidence_valid), 'J': round(J, 3)}


def load_questions(qset: str) -> tuple[list[dict], str]:
    path = os.path.join(QDIR, f"{qset}_resolved.json")
    sha = file_sha(path)
    frozen = os.path.join(QDIR, f"{qset}.FROZEN")
    if not os.path.exists(frozen) or open(frozen).read().strip() != sha:
        raise SystemExit(f"questions/{qset}_resolved.json changed since it was frozen; re-copy questions/ from the zip")
    return json.load(open(path))["questions"], sha


# ============================================================================================ driver
def make_policy(method, client, a):
    return Policy(method, client, temperature=a.temperature)


ROW_FIELDS = ("type", "correct", "answered", "abstained", "no_answer", "citation_valid", "evidence_supported",
              "evidence_valid", "success", "J", "n_citations", "n_valid_citations", "papers_read", "judge_calls")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval", choices=["eval"], help="single frozen Task 4 question set")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--runs", type=int, default=3, help="independent repeated runs (assignment: >= 3 on eval)")
    ap.add_argument("--seed", type=int, default=0, help="per-run seed = seed + run (sent if the provider supports it)")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--tag", default=None, help="results/<tag>/ (default: <set>)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    a = ap.parse_args(argv)
    if a.runs < 1 or (a.limit is not None and a.limit < 1):
        ap.error("runs and limit must be positive")

    tag = a.tag or a.set
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
        ap.error("tag must be a simple directory name")
    if len(set(a.methods)) != len(a.methods):
        ap.error("methods may not contain duplicates")
    out_dir = os.path.join(HERE, "results", tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ".lock"), "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is using tag {tag}")
        return execute(a, out_dir)


def refresh_index(out_dir, jobs):
    rows_path = os.path.join(out_dir, "results.jsonl")
    pending_path = os.path.join(out_dir, "pending_judgments.json")
    rows, pending = [], []
    for run, method, q, path in jobs:
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            res = json.load(f)
        sc = res.get("score") or {}
        row = {"method": method, "run": run, "qid": q["qid"], "type": q["type"],
               **{k: sc.get(k) for k in ROW_FIELDS if k != "type"},
               **{k: res[k] for k in ("total_cost", "n_search", "n_read", "n_llm_calls", "n_invalid", "invalid_by_category", "termination", "budget_exhausted")},
               "reflection_attempted": res.get("reflection_attempted",False),
               "reflection_fallback": res.get("reflection_fallback",False),
               "repeated_searches": res.get("repeated_searches"),
               "zero_new_searches": res.get("zero_new_searches"),
               "judgment_status": "scored" if sc else "pending"}
        if not sc:
            ans = res.get("answer")
            row.update(answered=bool(ans and ans["status"]=="ANSWERED"),
                       abstained=bool(ans and ans["status"]==ABSTAIN), no_answer=ans is None)
        rows.append(row)
        if not sc:
            pending.append({"method": method, "run": run, "qid": q["qid"], "error": res.get("judge_error")})
    tmp = rows_path + ".tmp"
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, rows_path)
    atomic_json(pending_path, pending)
    return len(rows), len(pending)


def execute(a, out_dir):
    chunks = attach_page_segments(load_chunks(CHUNKS), load_pages(PAGES))
    questions, qsha = load_questions(a.set)
    if a.limit:
        questions = questions[: a.limit]
    index = BM25(chunks)
    man = json.load(open(MANIFEST))
    clients = [LlamaCppClient(seed=a.seed + r) for r in range(a.runs)]
    for path, expected in [(CHUNKS, man['build']['chunks_sha256']), (PAGES, man['build']['pages_sha256'])] + [(os.path.join(HERE, p['file']), p['sha256']) for p in man['papers'].values()]:
        if file_sha(path) != expected:
            raise SystemExit(f"Frozen corpus checksum mismatch: {path}")
    def stable(c):
        return {k: v for k, v in c.settings().items() if k not in ('params_dropped_by_provider', 'pace_s')}
    config = {"args": vars(a), "questions_sha256": qsha, "corpus": man.get("build"),
              "papers": {k: {"versioned_id": v["versioned_id"], "sha256": v["sha256"]} for k, v in man["papers"].items()},
              "budget": TOOL_BUDGET, "max_llm_calls": MAX_LLM_CALLS,
              "reference_provenance": "Existing student-supplied frozen references; no instructor verification claimed",
              "semantic_evaluation": "offline blinded reference-based rubric review v1; human verification not implied",
              "generation_settings": [stable(c) for c in clients],
              "code_hashes": {f: file_sha(os.path.join(HERE, f)) for f in ('agent.py','evaluate.py','judge.py','prompts.py','retrieval.py','corpus.py','rubric.py','protocol.py','llm.py','local_llm.py','audit.py','prepare_models.py','preflight.py','preflight_replays.json','review.py','prepare_references.py','summarize.py')}}
    config_path = os.path.join(out_dir, 'config.json')
    resume_config(config_path, config)

    # A compact index of every saved episode, including pending judgments. Rebuild
    # atomically from the authoritative per-episode JSON files, never discard old rows.
    jobs = [(run, method, q, os.path.join(out_dir, method, f"run{run}", f"{q['qid']}.json"))
            for run in range(a.runs) for q in questions for method in a.methods]
    total = len(jobs)

    def log_client(inner, role, run):
        return LoggingCachedClient(inner, os.path.join(out_dir, f"{role}_logs", f"run{run}.jsonl"),
                                   os.path.join(out_dir, f"{role}_logs", f"cache_run{run}.json"), run)

    generated, pending = refresh_index(out_dir, jobs)
    if generated < total:
        for client in clients:
            client.check_model()
    try:
        gen_clients = [log_client(c, "llm", r) for r, c in enumerate(clients)]
        for i, (run, method, q, path) in enumerate(jobs, 1):
            if os.path.isfile(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            res = run_episode(make_policy(method, gen_clients[run], a), chunks, index, q['qid'], q['question'])
            res['run'] = run
            verify_episode(res, chunks)
            atomic_json(path, res)
            refresh_index(out_dir, jobs)
            print(f"[generate {i}/{total}] run{run} {method:<6} {q['qid']}: cost={res['total_cost']:2} llm={res['n_llm_calls']:2} invalid={res['n_invalid']} termination={res['termination']}", flush=True)
    finally:
        generated, pending = refresh_index(out_dir, jobs)
        atomic_json(config_path, {**json.load(open(config_path)), "experiment": config, "generated": generated, "scored": generated - pending,
                                  "last_generation_settings": [c.settings() for c in clients]})
        print(f"saved to {out_dir}; {generated}/{total} generated; {generated - pending} scored; {pending} pending", flush=True)
    return total - generated


if __name__ == "__main__":
    raise SystemExit(2 if main() else 0)
