"""Plain Python agent and deterministic baselines. No frameworks or optional gates."""
from __future__ import annotations
import json, re, unicodedata
from dataclasses import dataclass, field
from corpus import PAPER_BY_KEY
from retrieval import K_DEFAULT, ToolEnv, focused_query, papers_named
from protocol import (METHODS, AGENT_METHODS, REFLECT_METHODS, strict_object, validate_output,
                      make_spec, grammar_sha, rejection_reason)
from prompts import (ABSTAIN, AGENT_ROLE, AGENT_SCHEMA, CORPUS_CARD, DIRECT_ROLE, DIRECT_SCHEMA,
                     RAG_ROLE, RAG_SCHEMA, RULES, REFLECTION_ROLE)

TOOL_BUDGET = 16
MAX_LLM_CALLS = 12
SEARCH_COST, READ_COST = 1, 2
QUOTE_MIN_WORDS, QUOTE_MAX_WORDS = 4, 40
BASELINE_DRAFT_CALL_LIMIT = 3  # one generation + at most two counted format retries

def norm_for_match(s: str) -> str:
    """Normalisation used for quote matching: NFKC, lowercase, keep only [a-z0-9].
    Robust to PDF line breaks, hyphenation and spacing; applied identically to quote and passage."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def quote_in_passage(quote: str, passage: str) -> bool:
    n_words = len(str(quote).split())
    if not QUOTE_MIN_WORDS <= n_words <= QUOTE_MAX_WORDS:
        return False
    q = norm_for_match(quote)
    return len(q) >= 12 and q in norm_for_match(passage)


def base_arxiv(x) -> str:
    m = re.search(r"(\d{4}\.\d{4,5})", str(x))
    return m.group(1) if m else ""


def normalize_answer(ans):
    """Only canonical representation; never fill in or correct a citation."""
    if ans["status"] == ABSTAIN:
        return {"status": ABSTAIN, "reason": ans["reason"], "claims": []}
    return {"status": "ANSWERED", "claims": [
        {"text": c["text"], "citations": c.get("citations", [])} for c in ans["claims"]], "reason": ""}

def citation_checks(cit, passage):
    page = cit.get("page")
    page_text = passage.get("page_segments", {}).get(str(page), "") if passage else ""
    arxiv = cit.get("arxiv_id", "")
    expected = passage["arxiv_id"] if passage else ""
    return {"arxiv_ok": bool(expected) and arxiv in (expected, base_arxiv(expected)),
            "page_ok": bool(page_text),
            "quote_ok": bool(passage) and quote_in_passage(cit.get("quote", ""), passage["text"]),
            "quote_on_page": bool(page_text) and quote_in_passage(cit.get("quote", ""), page_text)}


@dataclass
class EpisodeState:
    qid: str
    question: str
    budget_remaining: int = TOOL_BUDGET
    n_search: int = 0
    n_read: int = 0
    llm_calls: int = 0
    queries: list = field(default_factory=list)
    seen: dict = field(default_factory=dict)
    read: dict = field(default_factory=dict)
    read_order: list = field(default_factory=list)
    last_observation: dict | None = None

@dataclass
class Policy:
    name: str
    client: object
    temperature: float = 0.2

    def __post_init__(self):
        if self.name not in METHODS: raise ValueError(self.name)

    @property
    def is_agent(self): return self.name in AGENT_METHODS
    @property
    def reflect(self): return self.name in REFLECT_METHODS
    @property
    def draft_limit(self):
        return MAX_LLM_CALLS - int(self.reflect) if self.is_agent else BASELINE_DRAFT_CALL_LIMIT
    @property
    def call_limit(self):
        return self.draft_limit + int(self.reflect)

def prompt_passage(p):
    return {k:p[k] for k in ("chunk_id","paper_title","arxiv_id","page_start","page_end","page_segments")}

def passages(state):
    return json.dumps([prompt_passage(state.read[c]) for c in state.read_order], ensure_ascii=False, separators=(",",":"))

def legal_spec(policy, state):
    # Reserve a valid finish opportunity. These masks do not judge evidence
    # sufficiency or recommend which of the remaining legal actions to take.
    reads = [cid for cid in state.seen if cid not in state.read]
    actions = ["finish"]
    if policy.is_agent and state.llm_calls + 1 < policy.draft_limit:
        if state.budget_remaining >= SEARCH_COST: actions.append("search")
        if state.budget_remaining >= READ_COST and reads: actions.append("read")
    return make_spec(policy.name, actions=actions, legal_read_ids=reads)

def compact_feedback(feedback):
    if not feedback: return ""
    return "\nCONTROLLER FEEDBACK (rejected actions were not executed):\n" + "\n".join(feedback[-2:])

def build_agent_prompt(state, feedback, policy, spec):
    unread = [{"chunk_id":cid, "paper":m["paper_title"], "page":m["page"], "snippet":m["snippet"]}
              for cid,m in state.seen.items() if cid not in state.read]
    history = [{"query":q["query"], "returned":[r["chunk_id"] for r in q["results"]]} for q in state.queries]
    papers = sorted({state.read[c]["paper_title"] for c in state.read})
    obs = state.last_observation
    if obs and "search_results" in obs: obs = {"search_result_ids":[r["chunk_id"] for r in obs["search_results"]]}
    parts = [AGENT_ROLE, CORPUS_CARD, RULES, f"QUESTION: {state.question}",
             f"TOOL_BUDGET_REMAINING: {state.budget_remaining} (search=1, read=2, finish=0).",
             f"LLM_CALLS_REMAINING before finalisation (including this call): {policy.draft_limit-state.llm_calls}",
             "SEARCH_HISTORY: "+json.dumps(history, ensure_ascii=False),
             "RETRIEVED_BUT_UNREAD: "+json.dumps(unread, ensure_ascii=False),
             "PAPERS_WITH_READ_PASSAGES: "+json.dumps(papers, ensure_ascii=False),
             "READ_PASSAGES: "+passages(state),
             "LAST_OBSERVATION: "+json.dumps(obs, ensure_ascii=False),
             compact_feedback(feedback), AGENT_SCHEMA,
             "CURRENT LEGAL ACTIONS: "+json.dumps(spec["actions"]),
             "LEGAL READ IDS: "+json.dumps(spec["legal_read_ids"]),
             "ALREADY READ: "+json.dumps(state.read_order),
             "Finish when evidence is sufficient. Otherwise choose a useful legal search or read."]
    if spec["actions"] == ["finish"]:
        parts.append("Only finish is available. Answer with current evidence or explicitly abstain.")
    return "\n".join(parts)

def build_answer_prompt(state, feedback, method):
    if method == "direct":
        return "\n".join([DIRECT_ROLE,CORPUS_CARD,f"QUESTION: {state.question}",compact_feedback(feedback),DIRECT_SCHEMA])
    return "\n".join([RAG_ROLE,CORPUS_CARD,RULES,f"QUESTION: {state.question}",
                      "READ_PASSAGES: "+passages(state),compact_feedback(feedback),RAG_SCHEMA])

def build_reflection_prompt(state, draft):
    visible = {"status":draft["status"], "claims":draft["claims"]} if draft["status"]=="ANSWERED" else {"status":ABSTAIN,"reason":draft["reason"]}
    return "\n".join([REFLECTION_ROLE, CORPUS_CARD, RULES, f"QUESTION: {state.question}",
                      "READ_PASSAGES: "+passages(state),
                      "DRAFT: "+json.dumps(visible, ensure_ascii=False,separators=(",",":")), RAG_SCHEMA])

def fixed_action(policy, state):
    """Fixed retrieval plans only. No LLM calls or rubric at this stage.
    Decomp uses one paper-filtered BM25 search per named paper and two reads
    per paper on comparisons, top five for a single named paper; fixed RAG and RAG-reflect use the same original-query top five.
    """
    if policy.name == "direct" or policy.is_agent: return None
    papers = papers_named(state.question) if policy.name == "decomp" else []
    plan = [(focused_query(state.question,p,papers), p) for p in papers] or [(state.question,None)]
    if state.n_search < len(plan) and state.budget_remaining >= SEARCH_COST:
        q, paper = plan[state.n_search]
        return {"action":"search","justification":"Fixed retrieval plan","args":{"query":q,"k":K_DEFAULT}, "_paper_filter":paper}
    per = 2 if len(papers) > 1 else 5
    for q in state.queries:
        for r in q["results"][:per]:
            cid=r["chunk_id"]
            if cid not in state.read and state.budget_remaining >= READ_COST:
                return {"action":"read","justification":"Fixed retrieval plan","args":{"chunk_id":cid}}
    return None

def validate_proposal(prop, state):
    """Defense in depth even when grammar and transport have enforced legality."""
    if not isinstance(prop,dict): return False,"invalid_json","No complete JSON action."
    act, args = prop.get("action"), prop.get("args")
    if not isinstance(args,dict): return False,"shape","Missing arguments."
    if act == "search":
        q,k=args.get("query"),args.get("k")
        if not isinstance(q,str) or not q.strip() or type(k) is not int or not 1<=k<=5:
            return False,"shape","Invalid search query or k."
        if state.budget_remaining < SEARCH_COST: return False,"over_budget","Search is unaffordable."
    elif act == "read":
        cid=args.get("chunk_id")
        if cid not in state.seen: return False,"unauthorized_read","Read ID was never returned by a search."
        if cid in state.read: return False,"repeated_read","Passage was already read."
        if state.budget_remaining < READ_COST: return False,"over_budget","Read is unaffordable."
    elif act != "finish": return False,"shape","Unknown action."
    return True,"ok",""

RECOVERY = {
    "truncated":"Previous response hit its token limit. Use a concise complete JSON object. Keep search and justification short; for finish use concise atomic claims and short contiguous quotes.",
    "invalid_json":"Previous response was not a complete strict JSON object. Return only one compact JSON object.",
    "shape":"Previous response violated the action/argument constraints. Follow the current legal actions and exact JSON format.",
    "native_tool":"Native tool calls are disabled. Return ordinary JSON only.",
}

def run_episode(policy, chunks, index, qid, question, keep_prompts=True):
    state=EpisodeState(qid,question)
    env=ToolEnv(chunks,index)
    trace,feedback=[],[]
    answer=draft=None
    invalid={}
    repeated=zero_new=0
    termination=None
    for step in range(1,100):
        phase="review" if draft is not None and policy.reflect else "draft" if policy.reflect else "main"
        reviewing=phase=="review"
        if state.llm_calls >= (policy.call_limit if reviewing else policy.draft_limit):
            termination="reflection_fallback" if reviewing else "llm_call_limit"
            answer=draft if reviewing else None
            break
        raw=None; prompt=None; spec=None
        prop=None if reviewing else fixed_action(policy,state)
        if prop is None:
            spec=make_spec(policy.name) if reviewing else legal_spec(policy,state)
            prompt=(build_reflection_prompt(state,draft) if reviewing else
                    build_agent_prompt(state,feedback,policy,spec) if policy.is_agent else
                    build_answer_prompt(state,feedback,policy.name))
            state.llm_calls+=1
            raw=policy.client.complete(prompt,temperature=policy.temperature,
                    tag=f"{policy.name}/{qid}#call{state.llm_calls}/{phase}",spec=spec)
            reason=rejection_reason(raw)
            if reason:
                ok,cat,msg=False,reason,RECOVERY.get(reason,"Return a complete legal action.")
            else:
                try:
                    prop=strict_object(raw)
                    validate_output(prop,spec)
                except (ValueError,TypeError,RecursionError) as exc:
                    ok,cat,msg=False,"shape","Invalid strict action: "+str(exc)[:200]
                else:
                    ok,cat,msg=validate_proposal(prop,state)
        else:
            ok,cat,msg=validate_proposal(prop,state)
            if not ok: raise AssertionError("Invalid deterministic plan: "+msg)
        entry={"step":step,"phase":phase,"llm_calls":state.llm_calls,"budget_before":state.budget_remaining,
               "raw":raw,"proposal":prop,"valid":ok,"category":cat}
        if spec:
            entry["constraints"]=spec
            entry["grammar_sha256"]=grammar_sha(spec)
        if keep_prompts and prompt is not None: entry["prompt"]=prompt
        if not ok:
            invalid[cat]=invalid.get(cat,0)+1
            entry["message"]=msg
            trace.append(entry)
            if reviewing:
                # One review attempt for each reflective method. No extra hidden
                # sampling or gold-answer selection. Keep the already-valid draft.
                answer,termination=draft,"reflection_fallback"
                break
            feedback.append(f"{cat}: {msg}")
            continue
        feedback=[]
        act,args=prop["action"],prop["args"]
        if act=="finish":
            a=normalize_answer(args["answer"])
            if policy.reflect and not reviewing:
                draft=a
                entry["draft_saved"]=True
                trace.append(entry)
                continue
            answer,termination=a,"finish"
            trace.append(entry)
            break
        if act=="search":
            key=(" ".join(args["query"].lower().split()),args["k"],prop.get("_paper_filter"))
            is_repeated=any((" ".join(q["query"].lower().split()),q["k"],q.get("paper_filter"))==key for q in state.queries)
            obs=env.search(args["query"],args["k"],paper=prop.get("_paper_filter"))
            new_ids=[r["chunk_id"] for r in obs if r["chunk_id"] not in state.seen]
            repeated+=is_repeated; zero_new+=not new_ids
            entry["search_diagnostics"]={"repeated":is_repeated,"new_chunk_ids":new_ids}
            state.budget_remaining-=SEARCH_COST
            state.n_search+=1
            state.queries.append({"query":args["query"],"k":args["k"],"paper_filter":prop.get("_paper_filter"),"results":obs})
            for r in obs: state.seen.setdefault(r["chunk_id"],r)
            state.last_observation={"search_results":obs}
        else:
            p=env.read(args["chunk_id"])
            state.budget_remaining-=READ_COST; state.n_read+=1
            state.read[p["chunk_id"]]=p; state.read_order.append(p["chunk_id"])
            state.last_observation={"read":p["chunk_id"],"note":"full text is now in READ_PASSAGES"}
        entry["observation"]=state.last_observation
        entry["budget_after"]=state.budget_remaining
        trace.append(entry)
    else:
        termination="step_limit"
    return {"method":policy.name,"qid":qid,"question":question,"answer":answer,"draft_answer":draft,
            "termination":termination,"total_cost":TOOL_BUDGET-state.budget_remaining,
            "n_search":state.n_search,"n_read":state.n_read,"n_llm_calls":state.llm_calls,
            "budget_remaining":state.budget_remaining,"budget_exhausted":state.budget_remaining<SEARCH_COST,
            "n_invalid":sum(invalid.values()),"invalid_by_category":invalid,
            "repeated_searches":repeated,"zero_new_searches":zero_new,
            "reflection_attempted":any(s["phase"]=="review" for s in trace),
            "reflection_fallback":termination=="reflection_fallback",
            "queries":[q["query"] for q in state.queries],"retrieved_ids":list(state.seen),
            "read_ids":list(env.read_ids),"read_passages":{c:state.read[c] for c in state.read_order},"trace":trace}
