"""Replay tool/budget/trace invariants separately from semantic scoring."""
from collections import Counter
from agent import (TOOL_BUDGET, SEARCH_COST, READ_COST, EpisodeState, Policy,
                   legal_spec, fixed_action, validate_proposal, normalize_answer)
from protocol import strict_object, validate_output, make_spec, grammar_sha, rejection_reason
from retrieval import BM25, ToolEnv

def verify_episode(res, chunks):
    def require(condition,message):
        if not condition: raise ValueError(f"{res['method']}/{res['qid']}: {message}")
    state=EpisodeState(res["qid"],res["question"])
    policy=Policy(res["method"],None)
    env=ToolEnv(chunks,BM25(chunks))
    invalid=Counter()
    repeated=zero_new=0
    draft=final=None
    review_attempted=False
    finished=False
    for i,step in enumerate(res["trace"],1):
        require(not finished,"action after terminal finish")
        require(step["step"]==i and step["budget_before"]==state.budget_remaining,"step/budget mismatch")
        phase="review" if draft is not None and policy.reflect else "draft" if policy.reflect else "main"
        require(step["phase"]==phase,"phase mismatch")
        review_attempted |= phase=="review"
        prop=step["proposal"]
        raw=step["raw"]
        expected_fixed=None if phase=="review" else fixed_action(policy,state)
        if raw is not None:
            require(expected_fixed is None,"LLM skipped deterministic retrieval")
            spec=make_spec(policy.name) if phase=="review" else legal_spec(policy,state)
            require(step["constraints"]==spec and step["grammar_sha256"]==grammar_sha(spec),"constraint mismatch")
            state.llm_calls+=1
            require(state.llm_calls <= (policy.call_limit if phase=="review" else policy.draft_limit),"call cap exceeded")
            if step["valid"]:
                require(rejection_reason(raw) is None,"accepted rejection marker")
                parsed=strict_object(raw)
                validate_output(parsed,spec)
                require(parsed==prop,"accepted proposal differs from raw")
        else:
            require(expected_fixed==prop and step["valid"] and expected_fixed is not None,"invalid fixed policy step")
        require(step["llm_calls"]==state.llm_calls,"call count mismatch")
        if not step["valid"]:
            invalid[step["category"]]+=1
            require(raw is not None and "observation" not in step,"rejected action executed")
            if phase=="review":
                final=draft; finished=True
                require(res["termination"]=="reflection_fallback","review fallback termination")
            continue
        ok,_,_=validate_proposal(prop,state)
        require(ok,"illegal accepted action")
        action,args=prop["action"],prop["args"]
        if action=="finish":
            normalized=normalize_answer(args["answer"])
            if policy.reflect and phase=="draft":
                require(step.get("draft_saved") is True and draft is None,"missing/duplicate draft")
                draft=normalized
            else:
                final=normalized; finished=True
                require(res["termination"]=="finish","terminal finish mismatch")
            require("observation" not in step,"finish used a tool")
            continue
        require(phase!="review","review acquired new evidence")
        if action=="search":
            state.n_search+=1; state.budget_remaining-=SEARCH_COST
            paper=prop.get("_paper_filter")
            key=(" ".join(args["query"].lower().split()),args["k"],paper)
            is_repeated=any((" ".join(q["query"].lower().split()),q["k"],q.get("paper_filter"))==key for q in state.queries)
            hits=env.search(args["query"],args["k"],paper=paper)
            require(step["observation"]["search_results"]==hits,"search outcome differs from frozen BM25")
            new_ids=[hit["chunk_id"] for hit in hits if hit["chunk_id"] not in state.seen]
            require(step["search_diagnostics"]=={"repeated":is_repeated,"new_chunk_ids":new_ids},"search diagnostic mismatch")
            repeated+=is_repeated; zero_new+=not new_ids
            state.queries.append({"query":args["query"],"k":args["k"],"paper_filter":paper,"results":hits})
            for h in hits: state.seen.setdefault(h["chunk_id"],h)
        elif action=="read":
            p=env.read(args["chunk_id"])
            state.read[p["chunk_id"]]=p
            state.read_order.append(p["chunk_id"])
            state.n_read+=1; state.budget_remaining-=READ_COST
            require(step["observation"]["read"]==p["chunk_id"],"read mismatch")
        else: raise ValueError("Unknown action")
        require(state.budget_remaining>=0 and step["budget_after"]==state.budget_remaining,"budget violation")
    require(res["n_llm_calls"]==state.llm_calls and res["n_search"]==state.n_search and res["n_read"]==state.n_read,"counts differ")
    require(res["total_cost"]==TOOL_BUDGET-state.budget_remaining and res["budget_remaining"]==state.budget_remaining,"cost differs")
    require(res["invalid_by_category"]==dict(invalid) and res["n_invalid"]==sum(invalid.values()),"invalid counts differ")
    require(res["read_ids"]==env.read_ids and res["retrieved_ids"]==list(state.seen),"memory differs")
    require(res["read_passages"]==state.read,"frozen evidence mismatch")
    require(res["repeated_searches"]==repeated and res["zero_new_searches"]==zero_new,"diagnostics differ")
    require(res["draft_answer"]==draft and res["reflection_attempted"]==review_attempted,"reflection metadata differs")
    require(res["reflection_fallback"]==(res["termination"]=="reflection_fallback"),"fallback flag differs")
    require(res["answer"]==final,"answer not derived from accepted finish")
    if policy.reflect and draft is not None:
        require(review_attempted,"valid draft not reviewed")
    if not finished:
        require(final is None and res["termination"]=="llm_call_limit","episode stopped without a counted reason")
    if policy.name in ("rag","rag_reflect"):
        require(state.n_search==1 and state.n_read==len(state.seen),"fixed RAG did not read all hits")
    if policy.name=="direct":
        require(state.n_search==state.n_read==0,"direct used tools")
