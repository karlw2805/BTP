"""Offline tests: no GPU, weights, external API, or real generation.

Includes a finite-grammar regex equivalence check for this particular acyclic
GBNF, controller/audit integrity, HTTP transport failure modes, all six methods,
resume and blinded offline scoring. Live GBNF enforcement is tested separately.
"""
from __future__ import annotations
import json, os, re, tempfile, threading, shutil
from pathlib import Path
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from protocol import *
from local_llm import LlamaCppClient
from agent import Policy, run_episode
from retrieval import BM25
from corpus import CHUNKS,PAGES,load_chunks,load_pages,attach_page_segments
from audit import verify_episode
import evaluate, review, summarize

HERE=Path(__file__).resolve().parent

def finite_regex(spec):
    """Translate only the emitted acyclic grammar subset into Python regex for
    model-free accepted/rejected fixtures, not a substitute for llama.cpp tests."""
    rules=dict(line.split(" ::= ",1) for line in grammar_for(spec).splitlines())
    lexer=re.compile(r'"(?:\\.|[^"\\])*"|\[(?:\\.|[^\]\\])*\]|[A-Za-z][A-Za-z0-9-]*|\{\d+(?:,\d*)?\}|[()|?*+]|\s+')
    @lru_cache(None)
    def expand(name):
        expr=rules[name]; tokens=[]; pos=0
        while pos<len(expr):
            m=lexer.match(expr,pos)
            assert m,(name,expr[pos:])
            t=m.group(0); pos=m.end()
            if t.isspace(): continue
            if t.startswith('"'): tokens.append("(?:"+re.escape(json.loads(t))+")")
            elif t.startswith("["): tokens.append(t)
            elif t[0].isalpha(): tokens.append("(?:"+expand(t)+")")
            elif t=="(": tokens.append("(?:")
            else: tokens.append(t)
        return "".join(tokens)
    return re.compile(expand("root"))

def compact(o): return json.dumps(o,ensure_ascii=False,separators=(",",":"))
def finish(method,status="ANSWERED"):
    if status=="INSUFFICIENT EVIDENCE":
        a={"status":status,"reason":"No supported fact."}
    else:
        c={"text":"Reasoning and actions are interleaved."}
        if method!="direct": c["citations"]=[]
        a={"status":status,"claims":[c]}
    return {"action":"finish","justification":"Complete.","args":{"answer":a}}

def expect_error(fn):
    try: fn()
    except (ValueError,RuntimeError,AssertionError): return
    raise AssertionError("Expected failure")

def test_grammar():
    spec=make_spec("agent",actions=("search","read","finish"),legal_read_ids=("react-001","tot-002"))
    rx=finite_regex(spec)
    search={"action":"search","justification":"Find details.","args":{"query":"ReAct tool use","k":5}}
    read={"action":"read","justification":"Inspect passage.","args":{"chunk_id":"react-001"}}
    answered=finish("agent")
    answered["args"]["answer"]["claims"][0]["citations"]=[{"arxiv_id":"2210.03629v3","page":12,
        "chunk_id":"react-999","quote":'a "quote" from {another} page'}]  # intentionally ungrounded; grammar must not fix citations
    cases=[search,read,answered,finish("agent","INSUFFICIENT EVIDENCE")]
    for obj in cases:
        assert rx.fullmatch(compact(obj)),compact(obj)
        validate_output(strict_object(compact(obj)),spec)
    for query in ["X"+"}"*3970,"X"+ "a"*QUERY_MAX, 'X"foo', " "]:
        bad={**search,"args":{"query":query,"k":5}}
        assert not rx.fullmatch(compact(bad))
        expect_error(lambda:validate_output(bad,spec))
    for bad in [{**search,"args":{"query":"ReAct","k":6}},
                {**search,"args":{"chunk_id":"react-001"}},
                {**read,"args":{"chunk_id":"react-002"}},
                {**read,"args":{"chunk_id":"react-001"},"extra":1}]:
        assert not rx.fullmatch(compact(bad))
        expect_error(lambda:validate_output(bad,spec))
    direct=make_spec("direct")
    assert finite_regex(direct).fullmatch(compact(finish("direct")))
    assert not finite_regex(direct).fullmatch(compact(answered))
    assert not finite_regex(make_spec("agent")).fullmatch(compact(search))
    expect_error(lambda:strict_object('{"action":"search","action":"finish"}'))
    expect_error(lambda:strict_object('not JSON '+compact(search)))
    print("OK grammar bounds, action-specific args, legal IDs, strict JSON, citations not gated")

class Scripted:
    def __init__(self,fallback=False): self.calls=0; self.fallback=fallback
    def complete(self,prompt,temperature,tag,spec):
        self.calls+=1
        if "/review" in tag:
            return rejected("truncated") if self.fallback else compact(finish(spec["method"]))
        if self.calls==1: return rejected("truncated")
        if self.calls==2 and "search" in spec["actions"]:
            return compact({"action":"search","justification":"Find ReAct.","args":{"query":"ReAct reasoning acting","k":3}})
        if "read" in spec["actions"] and self.calls==3:
            return compact({"action":"read","justification":"Read hit.","args":{"chunk_id":spec["legal_read_ids"][0]}})
        return compact(finish(spec["method"]))

def test_controller():
    chunks=attach_page_segments(load_chunks(CHUNKS),load_pages(PAGES)); index=BM25(chunks)
    q=evaluate.load_questions("eval")[0][0]
    for method in METHODS:
        p=Policy(method,Scripted(fallback=True))
        res=run_episode(p,chunks,index,q["qid"],q["question"])
        verify_episode(res,chunks)
        assert res["answer"] is not None and res["invalid_by_category"]["truncated"]>=1
        if method in REFLECT_METHODS:
            assert res["reflection_attempted"] and res["reflection_fallback"]
            assert res["answer"]==res["draft_answer"]
        if method in ("rag","rag_reflect"): assert res["n_search"]==1 and res["n_read"]==5
        if method in AGENT_METHODS: assert res["n_search"]==res["n_read"]==1
    r=run_episode(Policy("agent_reflect",Scripted()),chunks,index,q["qid"],q["question"])
    verify_episode(r,chunks); assert r["reflection_attempted"] and not r["reflection_fallback"]
    # Last-call mask and no silently synthesized abstention.
    class AlwaysInvalid:
        def complete(self,*args,**kwargs):return rejected("truncated")
    r=run_episode(Policy("agent",AlwaysInvalid()),chunks,index,q["qid"],q["question"])
    verify_episode(r,chunks); assert r["answer"] is None and r["n_llm_calls"]==12 and r["n_invalid"]==12
    print("OK all six policies, counted failures, review fallback, fixed evidence and audit")

class Mock(BaseHTTPRequestHandler):
    mode="normal"; calls=0; model="mock-generation"
    def log_message(self,*a): pass
    def send_json(self,body):
        data=json.dumps(body).encode(); self.send_response(200); self.send_header("Content-Length",str(len(data)))
        self.send_header("Content-Type","application/json");self.end_headers();self.wfile.write(data)
    def do_GET(self):
        self.send_json({"data":[{"id":self.model}]})
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls+=1
        grammar=body["grammar"]
        assert "response_format" not in body
        if grammar.startswith('root ::= "GBNF_ENFORCED_79"'):
            raw="GBNF_ENFORCED_79"
        else:
            assert "max_tokens" in body
            direct='claim ::= "{" ws "\\"text\\"" ws ":" ws claim-text "}" ws' in grammar
            raw=compact(finish("direct" if direct else "rag"))
        reason="stop"; msg={"content":raw}
        if self.mode=="duplicate": msg["content"]='{"action":"finish","action":"finish"}'
        if self.mode=="length": reason="length"
        if self.mode=="shape": msg["content"]=compact({"action":"search","justification":"Bad","args":{"query":"x}"*100,"k":999}})
        if self.mode=="native": reason="tool_calls";msg["tool_calls"]=[{"id":"bad"}]
        self.send_json({"model":self.model,"choices":[{"message":msg,"finish_reason":reason}],
                        "usage":{"prompt_tokens":12,"completion_tokens":10,"total_tokens":22}})

def test_integration():
    server=ThreadingHTTPServer(("127.0.0.1",0),Mock)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    tag=f"mock_integration_{os.getpid()}"; result=HERE/"results"/tag
    try:
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); manifest=d/"manifest.json"
            manifest.write_text(json.dumps({"models":{"generation":{"alias":Mock.model,"sha256":"mock"}},
                "engine":{"commit":"mock"},"runtime":{"context":16384,"gpus":1}}))
            with patch.dict(os.environ,{"TASK4_MODEL_MANIFEST":str(manifest),
                     "TASK4_LOCAL_BASE_URL":f"http://127.0.0.1:{server.server_port}/v1","TASK4_LOCAL_API_KEY":"mock-secret"}):
                c=LlamaCppClient(seed=0); assert c.grammar_canary()["content"]=="GBNF_ENFORCED_79"
                assert strict_object(c.complete("test",spec=make_spec("direct")))["action"]=="finish"
                for mode,reason in [("duplicate","invalid_json"),("length","truncated"),("shape","shape"),("native","native_tool")]:
                    Mock.mode=mode
                    assert c.complete("test",spec=make_spec("direct"))==rejected(reason)
                    assert c.last_response_metadata["local_rejection"]==reason
                    assert "failed_generation" in c.last_response_metadata
                Mock.mode="normal"
                args=["--runs","1","--limit","1","--tag",tag]
                assert evaluate.main(args)==0
                n=Mock.calls; assert evaluate.main(args)==0 and Mock.calls==n
                review.main(["export",str(result)])
                packets=[json.loads(l) for l in (result/"review/packets.jsonl").read_text().splitlines()]
                assert len(packets)==6
                assert all(set(p)=={"blind_id","data","output_shape"} for p in packets)
                p=d/"verdicts.jsonl"
                p.write_text("")
                expect_error(lambda:review.main(["score",str(result),"--verdicts",str(p),"--reviewer","mock"]))
                assert not (result/"review/receipt.json").exists()
                rows=[]
                for packet in packets:
                    v=packet["output_shape"];v["reason"]="Synthetic review only."
                    rows.append({"blind_id":packet["blind_id"],"verdict":v})
                rows[0]["verdict"]["key_points"][0]="invented excerpt"
                p.write_text("".join(compact(r)+"\n" for r in rows))
                expect_error(lambda:review.main(["score",str(result),"--verdicts",str(p),"--reviewer","mock"]))
                rows[0]["verdict"]["key_points"][0]=None
                p.write_text("".join(compact(r)+"\n" for r in rows))
                manifest.unlink()
                review.main(["score",str(result),"--verdicts",str(p),"--reviewer","mock"])
                results=[json.loads(l) for l in (result/"results.jsonl").read_text().splitlines()]
                assert len(results)==6 and all(r["judgment_status"]=="scored" for r in results)
                assert Mock.calls==n
                assert summarize.summarize(results)["scored"]==6
                assert sum(s["response_records"] for s in summarize.log_summary(result,"llm_logs").values())==8
    finally:
        Mock.mode="normal";server.shutdown();server.server_close();thread.join();shutil.rmtree(result,ignore_errors=True)
    print("OK real localhost HTTP mock, resume, strict blind review import and summary")

if __name__=="__main__":
    test_grammar();test_controller();test_integration();print("ALL OFFLINE TESTS PASSED")
