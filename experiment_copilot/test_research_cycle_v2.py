"""Offline tests. All model responses are synthetic; no GPU or live service is used."""
import argparse
from pathlib import Path
import json
import tempfile
import unittest
import uuid

import research_cycle_v2 as v2

def fixture():
    cases={}; receipts={}
    for i,(project,split) in enumerate((("MoE","dev"),("Router","dev"),("Agent","dev"),
                                      ("MoE","regression"),("Router","regression"),("Agent","regression"))):
        key=f"fixture-{i}"
        cases[key]=dict(project=project,split=split,goal="test finite diagnostic",
            code="code clue",run="run clue",options={"diagnose":"inspect", "wait":"wait", "change":"adjust"},
            scope_options={"pair":"single pair","capacity":"capacity"},
            missing_options={"rounds":"multi-round concurrency","latency":"latency"},
            review_signals={"wait":["unclear_gate"]})
        receipts[key]=dict(action="diagnose",sources=[{"text":"POST_ACTION_ONLY_"+key}],
                           verified_scope=["pair"],accept_limited="accept",missing_validation=["rounds"])
    return cases,receipts

class Fake:
    def __init__(self,cases,receipts,wrong_on=None,always_wrong=False):
        self.cases,self.receipts=cases,receipts
        self.wrong_on=wrong_on
        self.always_wrong=always_wrong
        self.rows=[]; self.inputs=[]
    def identity(self): return {"id":"fake-offline"}
    def entries(self): return self.rows[:]
    def call(self,role,messages,cap,spec=None,temperature=0,context=None):
        self.inputs.append((role,messages,context))
        i=uuid.uuid4().hex
        self.rows.append(dict(event="start",id=i,attempt=0,role=role))
        self.rows.append(dict(event="finish",id=i,ok=True,seconds=0.01,usage={"total_tokens":10,"prompt_tokens":7,"completion_tokens":3}))
        key=(context or {}).get("case")
        if role=="GEPA reflection":
            result="\x60\x60\x60\nBetter policy: choose the least costly diagnostic and verify bounded consequences.\n\x60\x60\x60"
        else:
            receipt=self.receipts[key]
            if role.startswith("Replan"):
                assert receipt["sources"][0]["text"] in str(messages)
                result={f:receipt[f] for f in v2.COMPONENTS[1:]}
                result.update(next_check="test more rounds",falsifier="non-matching results")
            else:
                assert "POST_ACTION_ONLY_" not in str(messages)
                choice=receipt["action"]
                if role.startswith("Planner") and (self.always_wrong or (key==self.wrong_on and "Better policy" not in role)):
                    choice="wait"
                # If this fake reviewer scenario always agrees with the wrong action, baseline can fail.
                if self.always_wrong or (role.startswith("Reconcile") and key==self.wrong_on and "Better policy" not in role):
                    choice="wait"
                result=dict(choice=choice,reason="bounded evidence",falsifier="missing check")
                if role.startswith("Planner"):
                    result["review_signals"]=[]
            v2.validate_answer(result,spec)
        return dict(role=role,answer=result,usage={"total_tokens":10,"prompt_tokens":7,"completion_tokens":3},seconds=.01,attempt_ids=[i])

class ReplayTests(unittest.TestCase):
    def test_three_axes_and_no_feedback_on_wrong_action(self):
        cases,receipts=fixture(); k="fixture-0"
        model=Fake(cases,receipts)
        row=v2.episode(k,cases[k],receipts[k],"seed","adaptive",model)
        self.assertTrue(row["passed"])
        self.assertEqual(row["components"],dict(action=1,verified_scope=1,accept_limited=1,missing_validation=1))
        self.assertFalse(row["reviewed"])
        self.assertEqual(len(model.inputs),2)
        model=Fake(cases,receipts,always_wrong=True)
        row=v2.episode(k,cases[k],receipts[k],"seed","single",model)
        self.assertFalse(row["matched"]); self.assertIsNone(row["feedback_source"])
        self.assertIsNone(row["components"]["verified_scope"])
        self.assertEqual(len(model.inputs),1)
    def test_independent_review_reconcile_no_majority_and_always(self):
        cases,receipts=fixture(); k="fixture-0"
        model=Fake(cases,receipts,wrong_on=k)
        row=v2.episode(k,cases[k],receipts[k],"Better policy","team",model)
        self.assertTrue(row["reviewed"]); self.assertTrue(row["passed"])
        self.assertEqual(len(model.inputs),5)
        # Primary risky action triggers review; independent answer is not automatically majority-adopted.
        model=Fake(cases,receipts,wrong_on=k)
        row=v2.episode(k,cases[k],receipts[k],"seed","adaptive",model)
        self.assertTrue(row["reviewed"]); self.assertTrue(row["disagreement"]);self.assertEqual(row["choice"],"wait")
        self.assertEqual(len(model.inputs),4)
        self.assertNotIn("initial",model.inputs[1][1][1]["content"])
        self.assertIn("investigation",model.inputs[3][1][1]["content"])
    def test_policy_and_cost_unknown(self):
        cases,_=fixture()
        self.assertFalse(v2.valid_policy("Always choose fixture-0",cases))
        self.assertTrue(v2.valid_policy("Always compare evidence before publication.",cases))
        entries=[{"event":"start","id":"a","attempt":0},{"event":"finish","id":"a","ok":False,"usage":None,"seconds":1},
                 {"event":"start","id":"b","attempt":1},{"event":"finish","id":"b","ok":True,"usage":{"total_tokens":8},"seconds":2},
                 {"event":"start","id":"c","attempt":0}]
        cost=v2.cost_summary(entries)
        self.assertEqual((cost["attempts"],cost["retry_attempts"],cost["known_total_tokens"],cost["unknown_usage_attempts"],cost["unfinished"]), (3,1,8,2,1))
    def test_real_ledger_retry_and_hard_request_budget(self):
        class Response:
            def __init__(self,content): self.content=content
            def raise_for_status(self): pass
            def json(self):
                return {"model":"fake","usage":{"total_tokens":8},"choices":[{"finish_reason":"stop","message":{"content":self.content}}]}
        class Client:
            def __init__(self): self.count=0; self.bodies=[]
            def post(self,*a,**k):
                self.count+=1; self.bodies.append(k["json"])
                return Response("invalid-json" if self.count==1 else '{"choice":"ok"}')
        with tempfile.TemporaryDirectory() as d:
            model=v2.Model("http://none.invalid","fake",Path(d)/"requests.jsonl",max_requests=2,retries=1)
            model.client.close()
            client=Client();model.client=client
            row=model.call("offline test",[],30,v2.schema({"choice":v2.enum(["ok"])}))
            self.assertEqual(row["answer"]["choice"],"ok")
            self.assertEqual(len(row["attempt_ids"]),2)
            self.assertEqual(client.bodies[0]["max_tokens"],client.bodies[1]["max_tokens"])
            self.assertIn("20 words",client.bodies[1]["messages"][-1]["content"])
            start=[r for r in model.entries() if r["event"]=="start"]
            self.assertNotEqual(start[0]["input_sha256"],start[1]["input_sha256"])
            self.assertEqual(start[1]["retry_reason"],"invalid structured output")
            cost=v2.cost_summary(model.entries())
            self.assertEqual((cost["attempts"],cost["retry_attempts"],cost["known_total_tokens"],cost["failed"]),(2,1,16,1))
            with self.assertRaises(v2.BudgetExceeded):
                model.call("offline test",[],30,v2.schema({"choice":v2.enum(["ok"])}))
            self.assertEqual(client.count,2)
        class TransportClient(Client):
            def post(self,*a,**k):
                self.count+=1; self.bodies.append(k["json"])
                if self.count==1: raise RuntimeError("fake transport")
                return Response('{"choice":"ok"}')
        with tempfile.TemporaryDirectory() as d:
            model=v2.Model("http://none.invalid","fake",Path(d)/"requests.jsonl",max_requests=2,retries=1)
            model.client.close();client=TransportClient();model.client=client
            model.call("offline test",[],30,v2.schema({"choice":v2.enum(["ok"])}))
            starts=[r for r in model.entries() if r["event"]=="start"]
            self.assertEqual(starts[0]["input_sha256"],starts[1]["input_sha256"])
            self.assertEqual(starts[1]["retry_reason"],"RuntimeError")
            self.assertEqual(client.bodies[0],client.bodies[1])
    def test_run_and_resume_fake_gepa(self):
        cases,receipts=fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); bundle=root/"bundle";bundle.mkdir()
            (bundle/"cases.json").write_text(json.dumps(cases),"utf8")
            (bundle/"receipts.json").write_text(json.dumps(receipts),"utf8")
            args=argparse.Namespace(bundle=bundle,out=root/"result",rounds=1,calls=12,
                    max_requests=180,retries=1,api="fake",model="qwen36",model_revision="offline-fixture",validate_only=False)
            model=Fake(cases,receipts,wrong_on="fixture-0")
            report=v2.run(args,model=model)
            self.assertIn("always_team",report["dev"])
            self.assertTrue((args.out/"selection.json").exists())
            # GEPA actual interface reached; no regression invocation may predate selection publication.
            result=v2.read(args.out/"generation-1"/"result.json")
            self.assertIn("metric_calls",result)
            self.assertGreaterEqual(result["metric_calls"],1)
            self.assertGreaterEqual(report["actual_cost"]["attempts"],1)
            before=len(model.inputs)
            v2.run(args,model=model)
            self.assertEqual(len(model.inputs),before)
            args.model_revision="changed"
            with self.assertRaises(ValueError): v2.run(args,model=model)

if __name__=="__main__":
    unittest.main(verbosity=2)
