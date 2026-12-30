"""Non-destructive summary of a completed or partial local experiment."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import statistics
import sys
from llm import atomic_json

METRICS = ("correct", "success", "citation_valid", "evidence_supported", "evidence_valid", "abstained",
           "no_answer", "J", "total_cost", "n_search", "n_read", "n_llm_calls", "n_invalid",
           "reflection_attempted", "reflection_fallback", "repeated_searches", "zero_new_searches")

def summarize(rows):
    scored = [r for r in rows if r["judgment_status"] == "scored"]
    stats = {"generated": len(rows), "scored": len(scored)}
    for metric in METRICS:
        # Never turn unscored episodes or unavailable metrics into failures.
        data = [r[metric] for r in (scored if metric in ("correct", "success", "citation_valid",
                "evidence_supported", "evidence_valid", "J") else rows) if r.get(metric) is not None]
        stats[metric + "_mean"] = round(statistics.mean(data), 4) if data else None
    answerable = [r for r in scored if r["type"] != "unsupported"]
    unsupported = [r for r in scored if r["type"] == "unsupported"]
    stats.update(answerable_n=len(answerable), unsupported_n=len(unsupported),
                 answerable_accuracy=sum(bool(r["correct"]) for r in answerable)/len(answerable) if answerable else None,
                 answerable_grounded_success=sum(bool(r["success"]) for r in answerable)/len(answerable) if answerable else None,
                 correct_abstention_rate=sum(bool(r["abstained"]) for r in unsupported)/len(unsupported) if unsupported else None,
                 incorrect_abstention_rate=sum(bool(r["abstained"]) for r in answerable)/len(answerable) if answerable else None)
    raw_unsupported = [r for r in rows if r["type"] == "unsupported"]
    raw_answerable = [r for r in rows if r["type"] != "unsupported"]
    stats["observed_unsupported_abstention_rate"] = sum(bool(r["abstained"]) for r in raw_unsupported)/len(raw_unsupported) if raw_unsupported else None
    stats["observed_answerable_abstention_rate"] = sum(bool(r["abstained"]) for r in raw_answerable)/len(raw_answerable) if raw_answerable else None
    stats["termination"] = dict(Counter(r["termination"] for r in rows))
    stats["rejections"] = dict(sum((Counter(r["invalid_by_category"]) for r in rows), Counter()))
    stats["citation_micro_validity"] = (sum(r["n_valid_citations"] for r in scored) /
        sum(r["n_citations"] for r in scored)) if sum(r["n_citations"] for r in scored) else None
    return stats

def log_summary(root, kind):
    stats = defaultdict(lambda: {"response_records": 0, "cache_hits": 0, "failed_requests": 0,
                   "http_attempts_observed": 0, "responses_with_usage": 0,
                   "prompt_tokens_observed": 0, "completion_tokens_observed": 0,
                   "successful_request_wall_s": 0.0, "local_schema_rejections": 0,
                   "local_rejection_reasons": {}})
    for path in sorted((root/kind).glob("run*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                # Runtime termination can leave a partial last log record.
                print(f"Warning: malformed log row in {path}; usage is incomplete.", file=sys.stderr)
                continue
            tag = row["tag"].split("/")
            method = tag[0]
            s = stats[method]
            if row.get("cached"):
                s["cache_hits"] += 1
                continue
            s["http_attempts_observed"] += len(row.get("http_attempts") or [])
            if "error" in row:
                s["failed_requests"] += 1
                continue
            s["response_records"] += 1
            meta = row.get("response_metadata") or {}
            usage = meta.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
                s["responses_with_usage"] += 1
                s["prompt_tokens_observed"] += usage["prompt_tokens"]
                s["completion_tokens_observed"] += usage["completion_tokens"]
            s["successful_request_wall_s"] += meta.get("wall_time_s", row.get("latency_s", 0))
            if meta.get("local_rejection"):
                s["local_schema_rejections"] += 1
                reason = meta["local_rejection"]
                s["local_rejection_reasons"][reason] = s["local_rejection_reasons"].get(reason, 0) + 1
    return dict(stats)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir", type=Path, help="e.g. results/qwen4_2507_eval_baseline_v1")
    a = ap.parse_args()
    root = a.result_dir
    with (root / "results.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    by_method = defaultdict(list); by_type = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
        by_type[(r["method"], r["type"])].append(r)
    output = {"by_method": {m: summarize(rs) for m, rs in sorted(by_method.items())},
              "by_method_type": {f"{m}/{t}": summarize(rs) for (m, t), rs in sorted(by_type.items())},
              "generation_requests": log_summary(root, "llm_logs"),
              "review": json.loads((root/"config.json").read_text()).get("review"),
              "notes": ["Means are descriptive; repeated runs share question IDs.",
                        "Missing scores omitted. Token counts are observed, not full physical compute.",
                        "Request wall time sums non-cached successful logical requests; excludes queue, model load and failed requests; interrupted or reissued calls may affect coverage.",
                        "Semantic reviews were imported; their compute/latency is not measured by this runner. No reference or corpus changes."]}
    atomic_json(root / "summary.json", output)
    print(json.dumps(output["by_method"], indent=2))
    print(f"Saved {root / 'summary.json'}")
if __name__ == "__main__":
    main()
