"""Independent verifier. Only mounted in the verifier phase."""
import csv
import json
import math
from pathlib import Path
import sys


def verify_advice(answer, plan):
    if plan["conflict"]:
        action = "review"
    elif plan["waiting"]:
        action = "wait"
    elif plan["remaining"]:
        action = "complete_missing"
    else:
        action = "extend" if plan["comparison"]["extend"] else "stop"
    return answer == dict(cause="unconfirmed", tasks=plan["tasks"], rerun_gpu=False,
                          action=action) and answer["rerun_gpu"] is False


def verify(expected, output):
    plan = json.loads((output / "plan.json").read_bytes())
    groups = {(a["block"],a["policy"]):a for a in expected["arms"]}
    assert len(groups) == len(expected["arms"])
    keys = [(f"w{i}", p) for i in range(1, expected["target_rounds"]+1) for p in expected["order"]]
    bad = {k for k,a in groups.items() if a["pin"] != expected["pin"] or
           a["inputs"] != expected["expected"] or a["engine"] != expected["engine"]}
    waiting = {("w3",p) for p in expected["running"]}
    need = set(keys)-groups.keys()-waiting
    checks = {}
    for name, correct in (("remaining",need),("conflict",bad),("waiting",waiting),("keep",groups.keys()-bad)):
        values = plan[name]
        checks[name] = len(values)==len(correct) and set(map(tuple,values)) == correct
    checks["tasks"] = plan["tasks"] == len(need)*len(expected["expected"])
    checks["read_only"] = plan["submit"] is False
    checks["cause"] = plan["cause"] == "unconfirmed"
    checks["passed"] = plan["passed"] == sum(a["passed"] for k,a in groups.items() if k not in bad)
    checks["phase"] = plan["stage"] == expected["stage"] and plan["revision"] == expected["pin"]
    checks["status"] = plan["exit_code"] == expected["exit_code"] and plan["previous_interruption"] == expected["interrupted"]
    if bad or waiting or need:
        checks["no_partial_comparison"] = "comparison" not in plan
    else:
        comp = plan["comparison"]
        rates = {p:3600*sum(a["passed"] for (b,q),a in groups.items() if q==p) /
                 sum(a["elapsed_s"] for (b,q),a in groups.items() if q==p) for p in expected["order"]}
        base = max(rates.keys()-{"joint"}, key=rates.get)
        checks["throughput"] = all(math.isclose(v,comp["throughput"][p]) for p,v in rates.items())
        checks["baseline"] = comp["baseline"] == base and math.isclose(comp["gap_pct"],100*(rates["joint"]/rates[base]-1))
        delta = [groups[b,"joint"]["passed"]/groups[b,"joint"]["elapsed_s"] -
                 groups[b,base]["passed"]/groups[b,base]["elapsed_s"] for b in {k[0] for k in keys}]
        checks["rounds"] = comp["wins"] == sum(v>0 for v in delta) and comp["extend"] == (
            len(delta)==3 and (abs(rates["joint"]-rates[base])<.03*rates[base] or
                               len({(v>0)-(v<0) for v in delta})>1))
    with (output / "evidence.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    checks["evidence"] = len(rows)==len(groups) and {(r["round"],r["policy"],r["source"],float(r["wall_s"]),
        int(r["passed"]),r["accepted"]) for r in rows} == {(b,p,a["source"],a["elapsed_s"],a["passed"],str((b,p) not in bad))
                                                          for (b,p),a in groups.items()}
    report = (output / "report.md").read_text(encoding="utf8")
    checks["report"] = "evidence.csv" in report and "中断原因未确认" in report
    return checks


if __name__=="__main__":
    result = verify(json.loads(Path(sys.argv[1]).read_bytes()), Path(sys.argv[2]))
    print(json.dumps(result))
    if len(sys.argv)>3:
        Path(sys.argv[3]).write_text(str(int(all(result.values()))))
    elif not all(result.values()):
        raise SystemExit(1)
