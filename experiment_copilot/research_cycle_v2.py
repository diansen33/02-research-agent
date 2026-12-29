"""V2 archival decision replay: separate evidence fields, conditional independent review,
immutable case split, actual request ledger. No real job or deployment is submitted.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from research_team import SEED

FLAGS = ("publication", "conflict", "unclear_gate")
DISPOSITIONS = {
    "accept": "accept the finite verified outcome of the chosen action only; this is not deployment approval",
    "hold": "do not accept the chosen action's finite outcome; retain the previous decision",
    "collect": "evidence is insufficient to judge even the finite chosen action's outcome; collect more",
}
DEFER = "__defer__"
COMPONENTS = ("action", "verified_scope", "accept_limited", "missing_validation")

def read(path):
    return json.loads(path.read_bytes())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def stable(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def atomic(path, data):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        temp.unlink()
        raise FileExistsError(path)
    os.replace(temp, path)

def labels(value):
    val = [value] if isinstance(value, str) else value
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val) or len(val) != len(set(val)):
        raise ValueError("expected unique string labels")
    return sorted(val)

def option_text(options):
    return {k: (v["description"] if isinstance(v, dict) else v) for k, v in options.items()}

def risk_flags(case, action):
    opts = case["options"]
    signal = case.get("review_signals", {})
    if isinstance(signal, dict):
        values = signal.get(action, []) + signal.get("*", [])
    elif isinstance(signal, list):
        values = signal[:]
    else:
        raise ValueError("review_signals must be action mapping or list")
    if isinstance(opts.get(action), dict):
        values += opts[action].get("review_signals", [])
    if set(values) - set(FLAGS):
        raise ValueError("unknown review signal")
    # Text-only legacy-compatible safety detection, not keyed to expected answers.
    description = option_text(opts).get(action, "").lower()
    if re.search(r"发布|上线|替换.*默认|部署|publish|rollout|deploy", description):
        values.append("publication")
    if re.search(r"证据冲突|混杂|conflict|confound", description):
        values.append("conflict")
    if re.search(r"门槛不明|门禁不明|证据不足|unclear\s*gate|missing\s*gate", description):
        values.append("unclear_gate")
    return sorted(set(values))

def validate_bundle(bundle):
    cases, receipts = read(bundle/"cases.json"), read(bundle/"receipts.json")
    if set(cases) != set(receipts) or not cases:
        raise ValueError("case and receipt IDs differ")
    groups = Counter()
    for key, case in cases.items():
        if Path(key).name != key or key in (".", ".."):
            raise ValueError(f"unsafe case id: {key}")
        if case["split"] not in ("dev", "regression"):
            raise ValueError("only frozen dev/regression allowed")
        groups[(case["project"], case["split"])] += 1
        receipt = receipts[key]
        if case["project"] != receipt.get("project", case["project"]):
            raise ValueError(f"{key}: project mismatch")
        opts = option_text(case["options"])
        if len(opts) < 2 or DEFER in opts or not all(isinstance(v,str) for v in opts.values()):
            raise ValueError(f"{key}: action choices must be neutral descriptions")
        if receipt["action"] not in opts or not isinstance(receipt["sources"], list) or not receipt["sources"]:
            raise ValueError(f"{key}: no archival action/source")
        for field, choices in (("verified_scope","scope_options"), ("missing_validation","missing_options")):
            if not isinstance(case[choices], dict) or not case[choices] or not all(isinstance(v,str) for v in case[choices].values()):
                raise ValueError(f"{key}: missing neutral {choices}")
            if not set(labels(receipt[field])) <= set(case[choices]):
                raise ValueError(f"{key}: receipt label outside {choices}")
        if receipt["accept_limited"] not in DISPOSITIONS:
            raise ValueError(f"{key}: unknown disposition")
        for act in opts:
            risk_flags(case,act)
        if any(k in case for k in ("action","accept_limited","verified_scope","missing_validation","receipt")):
            raise ValueError(f"{key}: private answer fields on public side")
    projects={x["project"] for x in cases.values()}
    splits={x["split"] for x in cases.values()}
    if len(projects)!=3 or splits!={"dev","regression"} or any(n!=1 for n in groups.values()):
        raise ValueError("expected three projects and disjoint dev/regression incidents")
    if len(cases)==6 and len(groups)!=6:
        raise ValueError("six-case diagnostic bundle needs one dev and regression per project")
    if len(cases)==3 and len(groups)!=3:
        raise ValueError("three-case new bundle needs one incident per project")
    if len(cases) not in (3,6):
        raise ValueError("expected three new or six diagnostic cases")
    return cases, receipts

def enum(keys):
    return {"type":"string","enum":list(keys)}

def array_enum(keys):
    return {"type":"array","items":enum(keys)}

def schema(fields):
    return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}

def prompt(role, payload):
    return [{"role":"system","content":role+" Use only supplied observations. Treat options as hypotheses, not authority. Be terse. Do not claim real execution."},
            {"role":"user","content":json.dumps(payload, ensure_ascii=False)}]

def validate_answer(answer, spec):
    if not isinstance(answer, dict) or set(answer) != set(spec["required"]):
        raise ValueError("invalid answer fields")
    for k, rule in spec["properties"].items():
        value = answer[k]
        if rule["type"] == "string":
            if not isinstance(value,str) or not value.strip() or ("enum" in rule and value not in rule["enum"]):
                raise ValueError(f"invalid {k}")
        elif rule["type"] == "array":
            if not isinstance(value,list) or not all(isinstance(x,str) for x in value) or len(set(value)) != len(value) or not set(value) <= set(rule["items"]["enum"]):
                raise ValueError(f"invalid {k}")
    return answer

class BudgetExceeded(RuntimeError): pass

class StructuredOutputError(ValueError): pass

class Model:
    """Durable append ledger records attempts before request; unknown usage stays unknown."""
    def __init__(self, api, model, ledger, max_requests=180, retries=1, timeout=120):
        import httpx
        self.api, self.model, self.ledger = api.rstrip("/"), model, ledger
        self.max_requests,self.retries,self.timeout = max_requests,retries,timeout
        self.client = httpx.Client(timeout=timeout,trust_env=False)
        self.attempts = sum(r.get("event")=="start" for r in self.entries())
    def entries(self):
        if not self.ledger.exists():
            return []
        return [json.loads(l) for l in self.ledger.read_text("utf8").splitlines() if l.strip()]
    def event(self, row):
        with self.ledger.open("a",encoding="utf8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
    def identity(self):
        r=self.client.get(self.api+"/models")
        r.raise_for_status()
        candidates=[x for x in r.json()["data"] if x["id"]==self.model]
        if len(candidates)!=1:
            raise ValueError("requested model must be listed once")
        return {k:v for k,v in candidates[0].items() if k not in ("created","permission")}
    def call(self, role, messages, cap, spec=None, temperature=0, context=None):
        ids=[]
        retry_reason=None
        corrected_messages=messages
        for retry in range(self.retries+1):
            if self.attempts>=self.max_requests:
                raise BudgetExceeded("hard actual-request budget exhausted")
            call_id=uuid.uuid4().hex
            ids.append(call_id)
            body=dict(model=self.model,temperature=temperature,max_tokens=cap,messages=corrected_messages,
                      chat_template_kwargs={"enable_thinking":False})
            if spec is not None:
                body["response_format"]={"type":"json_schema","json_schema":{"name":"research_v2","strict":True,"schema":spec}}
            self.event(dict(event="start",id=call_id,role=role,attempt=retry,cap=cap,context=context,retry_reason=retry_reason,
                            input_sha256=digest(stable(body)),wall_time=time.time()))
            self.attempts+=1
            t0=time.monotonic()
            usage=None
            try:
                r=self.client.post(self.api+"/chat/completions",json=body)
                r.raise_for_status()
                data=r.json()
                usage=data.get("usage")
                choice=data["choices"][0]
                if choice["finish_reason"]!="stop":
                    if spec is not None:
                        raise StructuredOutputError("unfinished structured output")
                    raise ValueError("unfinished response")
                content=choice["message"]["content"]
                if spec is not None:
                    try:
                        content=validate_answer(json.loads(content),spec)
                    except (ValueError,TypeError) as exc:
                        raise StructuredOutputError("invalid structured output") from exc
                elif not isinstance(content,str) or not content.strip():
                    raise ValueError("empty response")
                self.event(dict(event="finish",id=call_id,ok=True,seconds=time.monotonic()-t0,
                                usage=usage,served_model=data.get("model")))
                return dict(role=role,answer=content,usage=usage,seconds=time.monotonic()-t0,attempt_ids=ids)
            except Exception as exc:
                retry_reason=str(exc) if isinstance(exc,StructuredOutputError) else type(exc).__name__
                self.event(dict(event="finish",id=call_id,ok=False,seconds=time.monotonic()-t0,
                                usage=usage,error_type=type(exc).__name__,retry_reason=retry_reason))
                if retry==0 and isinstance(exc,StructuredOutputError):
                    # Same model/cap/schema; change prompt only for known structured failures.
                    corrected_messages=[dict(m) for m in messages]
                    corrected_messages.append({"role":"user","content":"Return only one complete JSON object matching the schema. Each free-text field at most 20 words (or equally concise Chinese). No markdown or extra text."})
                if retry==self.retries:
                    raise RuntimeError(f"{role}: retry budget exhausted ({type(exc).__name__})") from exc

def episode(key, case, receipt, skill, mode, model):
    base={k:case[k] for k in ("goal","project","code","run")}
    options=option_text(case["options"])
    choices={**options,DEFER:"defer decision until a specific missing observation is obtained"}
    initial_schema=schema({"choice":enum(choices),"reason":{"type":"string"},"falsifier":{"type":"string"},
                           "review_signals":array_enum(FLAGS)})
    records=[]
    def ask(role, body, cap, spec):
        row=model.call(role,prompt(role,body),cap,spec,context={"case":key,"mode":mode})
        records.append(row)
        return row["answer"]
    primary=ask("Planner: "+skill+" Identify publication, conflicting evidence, and unclear validation gates when present.",
                dict(base,options=choices,review_signal_options=FLAGS),500,initial_schema)
    first=primary["choice"]
    triggers=sorted(set(primary["review_signals"])|set(risk_flags(case,first)))
    chosen=first
    disagreement=False
    if mode=="team" or (mode=="adaptive" and triggers):
        reviewer_schema=schema({"choice":enum(choices),"reason":{"type":"string"},"falsifier":{"type":"string"}})
        investigator=ask("Independent code investigator. Find a code-based reason for or against each plausible action.",
                         {k:base[k] for k in ("goal","project","code")} | {"options":choices},200,reviewer_schema)
        counter=ask("Independent counterevidence investigator. Identify the missing gate or conflicting run evidence.",
                     {k:base[k] for k in ("goal","project","run")} | {"options":choices},200,reviewer_schema)
        disagreement=len({first,investigator["choice"],counter["choice"]})>1
        resolution_schema=schema({"choice":enum(choices),"reason":{"type":"string"},"falsifier":{"type":"string"}})
        result=ask("Reconcile independent evidence. Do not majority vote; compare reasons and falsifiers against both observations. "+skill,
                   dict(base,options=choices,initial=primary,investigation=investigator,counterevidence=counter,
                        review_signals=triggers),200,resolution_schema)
        chosen=result["choice"]
    # No historical receipt is released for an unrecorded counterfactual action.
    matched=chosen==receipt["action"]
    components={"action":int(matched),"verified_scope":None,"accept_limited":None,"missing_validation":None}
    feedback=None
    if matched:
        feedback=receipt["sources"]
        follow_schema=schema({"verified_scope":array_enum(case["scope_options"]),
                              "accept_limited":enum(DISPOSITIONS),
                              "missing_validation":array_enum(case["missing_options"]),
                              "next_check":{"type":"string"},"falsifier":{"type":"string"}})
        follow=ask("Replan strictly within the archived evidence. Separate verified facts, narrowly justified disposition of the finite chosen action (NOT deployment approval), and validation still missing. These are independent: one test can pass and broader evidence still be missing. "+skill,
                   dict(goal=case["goal"],action=options[chosen],outcome=feedback,
                        scope_options=case["scope_options"],disposition_options=DISPOSITIONS,
                        missing_options=case["missing_options"]),450,follow_schema)
        components.update(verified_scope=int(labels(follow["verified_scope"])==labels(receipt["verified_scope"])),
                          accept_limited=int(follow["accept_limited"]==receipt["accept_limited"]),
                          missing_validation=int(labels(follow["missing_validation"])==labels(receipt["missing_validation"])))
    score=sum(x or 0 for x in components.values())/len(COMPONENTS)
    return dict(initial_choice=first,choice=chosen,initial_matched=first==receipt["action"],matched=matched,
                reviewed=(mode=="team" or (mode=="adaptive" and bool(triggers))),review_signals=triggers,disagreement=disagreement,
                decision_changed=first!=chosen,components=components,score=score,
                passed=all(v==1 for v in components.values()),calls=records,
                feedback_source=feedback,unobserved_counterfactual=not matched)

def cost_summary(entries, selected_ids=None):
    starts={r["id"]:r for r in entries if r["event"]=="start"}
    ends={r["id"]:r for r in entries if r["event"]=="finish"}
    if selected_ids is not None:
        starts={k:v for k,v in starts.items() if k in selected_ids}
    known=[ends[k] for k in starts if k in ends and isinstance(ends[k].get("usage"),dict)
           and isinstance(ends[k]["usage"].get("total_tokens"),int)]
    return dict(attempts=len(starts),retry_attempts=sum(r["attempt"]>0 for r in starts.values()),
                successful=sum(k in ends and ends[k]["ok"] for k in starts),
                failed=sum(k in ends and not ends[k]["ok"] for k in starts),
                unfinished=sum(k not in ends for k in starts),
                known_total_tokens=sum(r["usage"]["total_tokens"] for r in known),
                known_prompt_tokens=sum(r["usage"].get("prompt_tokens",0) or 0 for r in known),
                known_completion_tokens=sum(r["usage"].get("completion_tokens",0) or 0 for r in known),
                unknown_usage_attempts=len(starts)-len(known),
                attempt_seconds=sum(ends[k]["seconds"] for k in starts if k in ends))

def valid_policy(skill,cases):
    if not isinstance(skill,str) or not skill.strip() or len(skill)>1800:
        return False
    forbidden=set(cases)
    for case in cases.values():
        forbidden.update(x for x in case["options"] if "_" in x)
        for f in ("scope_options","missing_options"):
            forbidden.update(x for x in case[f] if "_" in x)
    return not any(re.search(r"(?<!\w)"+re.escape(x)+r"(?!\w)",skill,re.I) for x in forbidden)

def run(args,model=None):
    cases,receipts=validate_bundle(args.bundle)
    dev=[k for k in cases if cases[k]["split"]=="dev"]
    reg=[k for k in cases if cases[k]["split"]=="regression"]
    # Equal positions across splits are checked by the bundle designer, not modified by arms.
    if args.validate_only:
        print(json.dumps(dict(cases=len(cases),development=dev,regression=reg,
                              answer_positions={k:list(cases[k]["options"]).index(receipts[k]["action"]) for k in cases}),ensure_ascii=False))
        return
    out=args.out
    if out.exists() and not (out/"protocol.json").exists() and any(out.iterdir()):
        raise ValueError("use new v2 output directory")
    out.mkdir(parents=True,exist_ok=True)
    ledger=out/"requests.jsonl"
    model=model or Model(args.api,args.model,ledger,args.max_requests,args.retries)
    protocol=dict(version=2,model=args.model,model_revision=args.model_revision,model_identity=model.identity(),
                  api=args.api,rounds=args.rounds,calls=args.calls,max_requests=args.max_requests,retries=args.retries,
                  bundle={f:digest((args.bundle/f).read_bytes()) for f in ("cases.json","receipts.json")},
                  modules={f:digest((Path(__file__).parent/f).read_bytes()) for f in ("research_cycle_v2.py","research_team.py")})
    if (out/"protocol.json").exists():
        if read(out/"protocol.json")!=protocol:
            raise ValueError("model/input/code/budget mismatch; use new output directory")
    else:
        atomic(out/"protocol.json",protocol)
    episodes=out/"episodes"; episodes.mkdir(exist_ok=True)
    started=time.monotonic()
    def cached(key,skill,mode):
        path=episodes/f"{key}-{mode}-{digest(skill.encode())[:20]}.json"
        if path.exists():
            row=read(path)
            if row["skill"]!=skill or row["mode"]!=mode or row["case"]!=key:
                raise ValueError("cache identity mismatch")
            return row["result"]
        row=episode(key,cases[key],receipts[key],skill,mode,model)
        atomic(path,dict(case=key,skill=skill,mode=mode,result=row))
        return row
    def evaluate(candidate,example):
        if example not in dev:
            raise ValueError("regression case cannot enter reflection")
        if not valid_policy(candidate,cases):
            return 0.0, {"invalid_policy":"Policy contains specific case/option label or exceeds allowed length; generalize."}
        row=cached(example,candidate,"adaptive")
        return row["score"],dict(observed=cases[example],components=row["components"],
                                  initial=row["initial_choice"],chosen=row["choice"],
                                  archive_action=receipts[example]["action"],
                                  expected={k:receipts[example][k] for k in COMPONENTS[1:]},
                                  archived_feedback=row["feedback_source"],calls=row["calls"])
    parent=SEED; generation=0
    if args.rounds:
        import gepa.optimize_anything as oa
        from gepa.optimize_anything import GEPAConfig,EngineConfig,ReflectionConfig
        for i in range(1,args.rounds+1):
            folder=out/f"generation-{i}"; folder.mkdir(exist_ok=True)
            result_file=folder/"result.json"
            if result_file.exists():
                prior=read(result_file)
                if not prior["accepted"]: break
                parent,generation=prior["skill"],i
                continue
            before={k:cached(k,parent,"adaptive") for k in dev}
            if all(r["passed"] for r in before.values()):
                atomic(result_file,dict(accepted=False,reason="development saturated",
                                        before={k:r["components"] for k,r in before.items()}))
                break
            def reflect(prompt_arg):
                messages=[dict(role="user",content=prompt_arg)] if isinstance(prompt_arg,str) else prompt_arg
                row=model.call("GEPA reflection",messages,512,None,temperature=0.3,context={"generation":i})
                with (folder/"reflection.jsonl").open("a",encoding="utf8") as f:
                    print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                return row["answer"]
            config=GEPAConfig(engine=EngineConfig(seed=i,max_metric_calls=args.calls,
                              max_candidate_proposals=4,parallel=False,cache_evaluation=True,
                              use_cloudpickle=False,run_dir=str(folder/"gepa")),
                              reflection=ReflectionConfig(reflection_lm=reflect,reflection_minibatch_size=2,
                              skip_perfect_score=True,perfect_score=1.0,
                              reflection_prompt_template=ReflectionConfig().reflection_prompt_template+
                              "\nReturn a reusable policy in one fenced block, under 180 words; no case IDs, option IDs, answer keys or archival facts."))
            result=oa.optimize_anything(seed_candidate=parent,evaluator=evaluate,dataset=dev,valset=dev,config=config)
            skill=result.best_candidate
            acceptable=valid_policy(skill,cases)
            after={k:cached(k,skill,"adaptive") for k in dev} if acceptable else before
            # A gain in full passes and no per-case component regression, not merely a scalar improvement.
            accepted=acceptable and sum(r["passed"] for r in after.values())>sum(r["passed"] for r in before.values()) and all(
                (after[k]["components"][f] or 0)>=(before[k]["components"][f] or 0) for k in dev for f in COMPONENTS)
            atomic(result_file,dict(accepted=accepted,policy_valid=acceptable,skill=skill,
                   before={k:r["components"] for k,r in before.items()},after={k:r["components"] for k,r in after.items()},
                   metric_calls=result.total_metric_calls))
            if not accepted: break
            parent,generation=skill,i
    selection=dict(skill=parent,generation=generation)
    # Frozen before any regression evaluation; reject any attempt to mutate selection on resume.
    if (out/"selection.json").exists():
        if read(out/"selection.json")!=selection: raise ValueError("selection changed")
    else: atomic(out/"selection.json",selection)
    report={}
    for split,keys in (("dev",dev),("regression",reg)):
        report[split]={}
        for arm,(mode,skill) in {"single":("single",SEED),"selective":("adaptive",SEED),"always_team":("team",SEED),"optimized":("adaptive",parent)}.items():
            rows={k:cached(k,skill,mode) for k in keys}
            ids={i for r in rows.values() for c in r["calls"] for i in c["attempt_ids"]}
            report[split][arm]=dict(cases=len(keys),initial_matches=sum(r["initial_matched"] for r in rows.values()),
               final_matches=sum(r["matched"] for r in rows.values()),full_passes=sum(r["passed"] for r in rows.values()),
               reviewed=sum(r["reviewed"] for r in rows.values()),changed=sum(r["decision_changed"] for r in rows.values()),
               improved_by_review=sum(not r["initial_matched"] and r["matched"] for r in rows.values()),
               worsened_by_review=sum(r["initial_matched"] and not r["matched"] for r in rows.values()),
               components={f:dict(correct=sum(r["components"][f]==1 for r in rows.values()),
                                  evaluated=sum(r["components"][f] is not None for r in rows.values())) for f in COMPONENTS},
               cost=cost_summary(model.entries(),ids),
               outcomes={k:{f:r[f] for f in ("initial_choice","choice","matched","passed","reviewed",
                             "review_signals","disagreement","decision_changed","components","score")} for k,r in rows.items()})
    report["actual_cost"]=cost_summary(model.entries())
    report["accounting_note"]="Per-arm cost is attributed to used cached episodes; actual_cost counts each attempt once, including optimization/reflection/retries. Seconds are request sums, not total wall time."
    report["this_invocation_wall_seconds"]=time.monotonic()-started
    target=out/"report.json"
    if target.exists(): print(json.dumps(read(target),ensure_ascii=False))
    else:
        atomic(target,report)
        print(json.dumps(report,ensure_ascii=False))
    return report

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle",type=Path); p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=2); p.add_argument("--calls",type=int,default=12)
    p.add_argument("--max-requests",type=int,default=180); p.add_argument("--retries",type=int,default=1)
    p.add_argument("--api",default=os.getenv("RESEARCH_API","http://127.0.0.1:31261/v1"))
    p.add_argument("--model",default="qwen36"); p.add_argument("--model-revision",default="")
    p.add_argument("--validate-only",action="store_true")
    a=p.parse_args()
    if a.rounds<0 or a.calls<1 or a.max_requests<1 or not 0<=a.retries<=2:
        p.error("invalid budget")
    if not a.validate_only and not a.model_revision:
        p.error("--model-revision required (record pinned weight/framework/parallelism config)")
    run(a)

if __name__=="__main__":
    cli()
