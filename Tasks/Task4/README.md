# Task 4 — Kaggle / Qwen3-4B / bounded GBNF v3

This is a fresh, Kaggle-only project. Upload this ZIP as a **private** Kaggle dataset, import the accompanying notebook, attach that dataset, enable Internet and select **GPU T4 x2** (only GPU 0 is used). Run the notebook cells in order, pausing after live preflight. No Param Ganga, Slurm, API key, external judge service or agent framework is required. Use the same frozen materials with permission from your course. Keep outputs private.

## What changed

- Exact previously tested Qwen3-4B-Instruct-2507 Q8_0 weight revision, bytes and SHA-256; exact historical llama.cpp engine commit. Fixed the GGUF filename, and record actual Kaggle runtime and binary hash rather than patching a V100 helper in the notebook.
- Explicit GBNF in protocol.py: action-specific branches; compact, bounded whitespace; search starts with a letter/digit, max 180 characters, **no braces, backslashes or quotes inside the query**, integer k=1..5; bounded justifications, claims, quote strings and array counts. Strict full-object parser and independent Python validation; no extracting an object from partial text, no silent repair or partial action execution.
- The grammar masks only **already-illegal** actions/read IDs using the current budget, unread search hits and remaining calls. It does not decide evidence sufficiency or search queries. Citations are not restricted to read IDs: invalid references and empty citation arrays are evaluated, not blocked. Mandatory tool-access and budget checks remain independently enforced. Last draft call permits finish only.
- The old optional citation/repeat gates, memory-mode ablation, evidence-note envelope and dev set are removed. The agent's memory is the complete already-read passages, search history and unread snippets. No rubric or reference ever enters generation. Exact repeat and zero-new-hit diagnostics are retained, not gates.
- Replies that are incomplete/malformed/shape-invalid are counted as failed logical calls; raw payload and specific rejection reason retained. Recovery feedback is bounded to the last two failures. Each final answer has a generous 4096-token safety cap; bounded search strings fix the specific observed in-string brace-loop opportunity, but **no grammar guarantees factual correctness or zero truncations**. Other degeneration, endpoint bugs, or long finishes can still fail. No raised repetition penalty or content-repair heuristic.
- Synthetic checks and four **historical state replays** are in preflight.py/preflight_replays.json (not scored: examples from old evaluated traces with the old protocol replaced). Check the actual server honors a literal grammar, exercise search/read/finish, test brace/k restrictions, attempt the old failure states. These are diagnostic tests, not an independent development benchmark. The old unscored development set has been omitted at the user's request; use fresh held-out questions for future research/tuning.
- No historical results, macOS files or cluster setup files. Six original source PDFs, checksums, page segments, chunk corpus and 16 frozen eval questions/references unchanged. The new protocol and reflection prompts differ from the historic run; do not silently combine or call differences a controlled decoding-only effect.

## Methods

| Method | Retrieval and finalisation | Calls / tool budget |
|---|---|---|
| direct | No documents; answer from model knowledge | 1 intended answer + up to 2 format retries, cost 0 |
| rag | One original-question BM25 search, read top 5 | 1 intended answer + up to 2 format retries, cost up to 11 |
| decomp | Deterministic named-paper filtered BM25, top 5 for one paper or top 2 each for comparative questions; fallback to original-query RAG if no names | 1 intended answer + up to 2 format retries; comparable tool costs |
| rag_reflect | Same retrieval as rag, one draft, one generic review of exact same evidence | Up to 3 draft attempts + exactly one review attempt after valid draft; cost up to 11 |
| agent | LLM chooses search/read/finish subject to budget | Up to 12 calls and tool cost 16 |
| agent_reflect | Same agent loop, reserve final call for a single generic review of draft using same evidence | At most 11 draft-loop calls + 1 review; tool cost 16 |

No retrieval during review. A valid reviewed answer replaces the draft regardless of its quality; if the single review attempt is structurally invalid, return the last valid draft, flag reflection_fallback, and count the rejected LLM call. A failed draft is a no-answer, not abstention. This is a transparent baseline, not an adaptive controller or guarantee of improvement. RAG+review costs an extra intended answer call; compare token/call/time costs as well as accuracy. The two agent methods share a 12-call ceiling but are not matched at exact wall time or tokens. Further research needs controlled compute-matched interventions.

Default full experiment: 16 questions × 6 methods × 3 seed runs = **288 episodes**. Same 6 single-paper, 6 comparative and 4 unsupported questions. Each run uses a seed (0,1,2) at temperature 0.2. Repeated questions are not independent samples. The historic 16-question benchmark is now exploratory, not an unseen research test.

## Run on Kaggle

The notebook handles extract/copy, verifies frozen project files, runs offline tests, builds pinned CUDA llama.cpp for one T4, downloads the fixed GGUF, seals the exact manifest, starts an authenticated localhost-only server and performs live preflight. The notebook then runs all methods and saves a result ZIP and a separate method-blind review packet bundle. If preflight fails, **stop and inspect the preflight JSON and server log**; do not bypass or modify the grammar during a sealed run. The exact revision build and actual GPU inference need verification on Kaggle (offline tests do not substitute).

The notebook uses the exact historical model and engine assumptions, but no actual Kaggle test was performed during preparation. Runtime or upstream package changes can affect build time/availability. Do not swap quantization, model revision, or engine if a build fails. Preserve source hashes. If an interrupted runtime has not reset, rerun the main cell with the same tag/settings. If the runtime or binary changes, use a new tag; never edit or suppress hash checks. Download output ZIPs while Kaggle files exist; abrupt runtime termination can prevent checkpoint ZIP creation, but episode JSONs and call cache are saved throughout.

Offline commands (in Task4):

    python selftest.py
    # Generation needs the Kaggle notebook's server + environment:
    python evaluate.py --runs 3 --tag kaggle_task4_gbnf_v3
    python review.py export results/kaggle_task4_gbnf_v3
    python summarize.py results/kaggle_task4_gbnf_v3

## Evaluate and interpret

1. Download the full result bundle and the blinded packets bundle from the notebook. The full bundle includes the raw episode traces, manifests, request/response logs, usage, and private mapping. **Do not upload the full bundle to the grading chat.**
2. Give the reviewer only review/packets.jsonl (or the numbered blind batches) and the supplied REVIEW_PROMPT.txt. Ask for a JSONL file per batch. Merge by concatenating; duplicates/missing entries fail closed. Unsupported and no-answer cases are scored deterministically; answered answerable cases need semantic review.
3. Keep reviewer identity and uncertainty notes. Check disputed judgments and frozen PDF references with a human reviewer/supervisor; they are student-supplied and not independently instructor-verified. Grader model name and actual human-adjudication status must be reported honestly.
4. Extract **full results ZIP** into this exact project root (not the historical project). Offline score, no GPU/network:

       python review.py score results/kaggle_task4_gbnf_v3 --verdicts /path/to/verdicts.jsonl --reviewer "Actual model/person; human review status"
       python summarize.py results/kaggle_task4_gbnf_v3

Run equivalent commands in the optional notebook scoring cell, or on your Mac. The scorer checks frozen question/corpus/PDF/code hashes, exact episode completeness, action legality, IDs, excerpt provenance and allowed indices. It does **not** prove semantic correctness.

AI-assisted external scoring is acceptable for preliminary task diagnostics; it should not replace the independent instructor reference preparation and human semantic verification required by Task4.pdf. Blindness is imperfect since lack of citations may reveal direct. Once verdicts are locked, share the scored bundle with ChatGPT/Codex to generate insights (not before grading). Report raw counts per type, accuracy on answerable questions, correct/incorrect abstention, strict grounded success, citation micro and answer-level validity, semantic support, retrieval cost, number of calls, completion and prompt tokens, malformed rate and measured successful request duration. All malformed attempts count; HTTP retry attempts are logged separately. Report latency for same runtime; cache replays excluded. Time is not GPU energy/total queue time. The 16-question benchmark cannot establish generalizable research claims.

## Files

- protocol.py, local_llm.py, llm.py: GBNF, strict validation, HTTP and caching.
- agent.py, retrieval.py, prompts.py, audit.py: plain Python policies, tools, memory, traces and deterministic replay.
- evaluate.py, review.py, judge.py, rubric.py, summarize.py: generation, offline blind review/score and descriptive metrics.
- prepare_models.py, preflight.py, selftest.py: pinned setup, real-model checks, CPU-only regression suite.
- corpus.py, prepare_references.py, data/, questions/, Task4.pdf: frozen reproducible source materials and assignment. Do not rebuild or re-freeze them for this rerun.
