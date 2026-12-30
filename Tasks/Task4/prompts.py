"""Common prompts. No reference answers, hidden key points or test labels."""
from corpus import PAPERS
from protocol import QUERY_MAX, JUSTIFICATION_MAX, REASON_MAX, CLAIM_MAX, QUOTE_MAX, MAX_CLAIMS, MAX_CITATIONS

ABSTAIN = "INSUFFICIENT EVIDENCE"
CORPUS_CARD = "CORPUS (titles only; contents accessible only through tools):\n" + "\n".join(
    f"- {p['alias']} (arXiv:{p['arxiv_id']}): {p['title']}" for p in PAPERS)

RULES = f"""RULES
- Only READ_PASSAGES are evidence, not search snippets or pretrained knowledge.
- Answer through individual factual claims. Copy a contiguous 4–40 word quote wholly from the stated PDF page, preferably 10–25 words. Use precise arxiv_id, page and chunk_id. Cite every factual claim.
- Compare the requested methods directly. For multi-paper questions, independently acquire evidence from each paper. Distinguish a method from its baselines, ablations and evaluation.
- If targeted searching cannot establish a requested fact, return {ABSTAIN}; never invent numbers or claims.
- Adapt to previous observations. Do not re-read a passage or repeat an unhelpful search.
"""
AGENT_ROLE = "You control a scientific literature agent. Choose one next action using only the current question, memory, observations, and budgets."
RAG_ROLE = "Answer the scientific question using only the supplied passages. You cannot retrieve anything else."
DIRECT_ROLE = "Answer the question from your own knowledge, with no corpus access. Abstain if uncertain about the requested information."
FORMAT = f"""Return compact JSON, with exactly three sibling keys in this order: action, justification, args.
Keep justification short (one sentence, max {JUSTIFICATION_MAX} characters). Do not produce markdown or native tool calls."""
ANSWER_SCHEMA = f"""The answer is EITHER:
{{"status":"ANSWERED","claims":[{{"text":"one factual claim","citations":[{{"arxiv_id":"2210.03629","page":1,"chunk_id":"react-001","quote":"verbatim span from that page"}}]}}]}}
OR:
{{"status":"{ABSTAIN}","reason":"what is not established"}}
Use actual evidence, not example values. Aim for a complete but concise answer (up to {MAX_CLAIMS} claims, each at most {CLAIM_MAX} characters; up to {MAX_CITATIONS} citations per claim, each quote at most {QUOTE_MAX} characters and 4–40 words). Abstention reason max {REASON_MAX} characters."""
AGENT_SCHEMA = FORMAT + f"""
Search: {{"action":"search","justification":"Find relevant passages.","args":{{"query":"paper topic keywords","k":5}}}}
Queries are short plain-text keywords starting with a letter or digit, no braces, backslashes or quotes, max {QUERY_MAX} characters; k=1..5.
Read: {{"action":"read","justification":"Inspect a hit.","args":{{"chunk_id":"react-001"}}}}
Finish: {{"action":"finish","justification":"Evidence is sufficient.","args":{{"answer":ANSWER}}}}
""" + ANSWER_SCHEMA
RAG_SCHEMA = FORMAT + '\nFinish: {"action":"finish","justification":"reason for ending","args":{"answer":ANSWER}}\n' + ANSWER_SCHEMA
DIRECT_SCHEMA = FORMAT + f"""
Finish: {{"action":"finish","justification":"reason for ending","args":{{"answer":{{"status":"ANSWERED","claims":[{{"text":"one factual claim"}}]}}}}}}
OR: {{"action":"finish","justification":"Not confident.","args":{{"answer":{{"status":"{ABSTAIN}","reason":"what is unknown"}}}}}}
Use at most {MAX_CLAIMS} claims, each <= {CLAIM_MAX} characters. Do not cite passage IDs or make up supporting references."""
REFLECTION_ROLE = """Review this draft answer once using exactly the already-read passages.
Look for missing parts of the question, incorrect comparisons, factual/method attribution mistakes, and unsupported claims or citations.
If needed, revise the answer; otherwise preserve it. Return the final answer itself, not a critique.
Do not search, read new passages, or use outside knowledge. If the evidence is insufficient, abstain.
"""
