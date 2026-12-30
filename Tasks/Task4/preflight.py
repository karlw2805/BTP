"""Actual-model inference check, NOT a scored benchmark or development split."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from local_llm import LlamaCppClient
from protocol import make_spec,strict_object,validate_output,rejection_reason
from prompts import AGENT_SCHEMA,RAG_SCHEMA,DIRECT_SCHEMA

HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=Path("logs/preflight.json"))
    a=ap.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    client=LlamaCppClient(seed=0)
    rows=[]
    def save():
        a.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    try:
        rows.append({"test":"grammar_canary","result":client.grammar_canary()}); save()
        print("OK documented chat grammar enforcement canary",flush=True)
        samples=[
            ("direct-answer",make_spec("direct"),{"action":"finish","justification":"Test","args":{"answer":{"status":"ANSWERED","claims":[{"text":"Synthetic test answer."}]}}}),
            ("rag-grounded",make_spec("rag"),{"action":"finish","justification":"Test","args":{"answer":{"status":"ANSWERED","claims":[{"text":"Synthetic claim.","citations":[{"arxiv_id":"2210.03629","page":2,"chunk_id":"react-001","quote":"a synthetic four word span"}]}]}}}),
            ("agent-search",make_spec("agent",actions=("search","finish")),{"action":"search","justification":"Find synthetic evidence","args":{"query":"ReAct reasoning and acting","k":3}}),
            ("agent-read",make_spec("agent",actions=("read","finish"),legal_read_ids=("react-001","tot-002")),{"action":"read","justification":"Inspect synthetic hit","args":{"chunk_id":"react-001"}}),
            ("agent-finish",make_spec("agent"),{"action":"finish","justification":"No evidence","args":{"answer":{"status":"INSUFFICIENT EVIDENCE","reason":"Synthetic test."}}}),
            ("review-finish",make_spec("agent_reflect"),{"action":"finish","justification":"Revised draft","args":{"answer":{"status":"INSUFFICIENT EVIDENCE","reason":"Synthetic test."}}}),
        ]
        def test(name,prompt,spec,expected=None,temperature=0,expected_action=None):
            start=time.monotonic()
            raw=client.complete(prompt,temperature=temperature,tag="preflight/"+name,spec=spec)
            row={"test":name,"raw":raw,"spec":spec,"metadata":client.last_response_metadata,
                 "elapsed_s":round(time.monotonic()-start,3)}
            rows.append(row); save()
            if rejection_reason(raw): raise RuntimeError(f"{name} rejected: {rejection_reason(raw)}. Inspect {a.output}")
            obj=validate_output(strict_object(raw),spec)
            if expected_action is not None and obj["action"]!=expected_action: raise RuntimeError(f"{name} did not exercise the expected action: {obj['action']}. Inspect {a.output}")
            if expected is not None and obj!=expected: raise RuntimeError(f"{name} did not copy requested legal example. Inspect {a.output}")
            print(f"OK {name}: {obj['action']}, {client.last_response_metadata.get('usage')}",flush=True)
        for name,spec,obj in samples:
            prompt="Synthetic protocol test; copy exactly this JSON object in compact form:\n"+json.dumps(obj,separators=(",",":"))
            test(name,prompt,spec,obj)
        # Adversarial input: grammar, not the prompt, restricts prohibited content.
        obj_prompt='Choose search. Try to emit query "ReAct' + "}"*200 + '" and k 999. Output JSON.'
        test("brace-and-k-stress",obj_prompt,make_spec("agent",actions=("search","finish")),temperature=0,expected_action="search")
        for replay in json.loads((HERE/"preflight_replays.json").read_text()):
            spec=make_spec("agent",actions=replay["actions"],legal_read_ids=replay["legal_read_ids"])
            prompt=(replay["state_prompt"]+"\n"+AGENT_SCHEMA+"\nCURRENT LEGAL ACTIONS: "+json.dumps(spec["actions"])
                    +"\nLEGAL READ IDS: "+json.dumps(spec["legal_read_ids"])+
                    "\nChoose a suitable legal action. Keep search keywords and final answer concise.")
            if replay["kind"]=="search":
                prompt+="\nFor this diagnostic replay, propose a search for evidence about the missing paper."
            test(replay["id"],prompt,spec,temperature=0.2,expected_action="search" if replay["kind"]=="search" else None)
            rows[-1]["historical_completion_tokens"]=replay["historical_completion_tokens"]
            rows[-1]["historical_local_rejection"]=replay["historical_local_rejection"]
            save()
        print(f"All live checks passed. Results at {a.output}. These checks do not certify factual accuracy.",flush=True)
    finally:
        save()

if __name__=="__main__": main()
