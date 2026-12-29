"""Re-score the SSH receipt on the submitting host before accepting feedback."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from handoff import read
from verify import verify

ROOT = Path(__file__).resolve().parent


def reference(data, report):
    checks = verify(data, report)
    if not all(checks.values()):
        raise ValueError(checks)
    plan = read(report / "plan.json")
    action = "stop"
    if plan["remaining"]:
        action = "complete"
    if plan["waiting"]:
        action = "wait"
    if plan["conflict"]:
        action = "review"
    return [str(len(plan["keep"])), str(plan["tasks"]), str(len(plan["waiting"])),
            str(len(plan["conflict"])), "unknown", action]


def review(dest, ticket):
    spec = read(ticket)
    if spec != read(dest/"ticket.json") or spec["id"] != dest.name:
        raise ValueError("wrong receipt")
    frozen = {name:digest for digest,name in (s.split() for s in
              (dest/"inputs.sha256").read_text().splitlines())}
    cases = spec["dev"] + spec["holdout"]
    if set(spec["dev"]) & set(spec["holdout"]):
        raise ValueError("overlapping evaluation cases")
    data = ROOT/"research_inputs/batch3"
    for name in [k+".json" for k in cases+["w1"]] + ["ticket.json"]:
        path = ticket if name == "ticket.json" else data/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=frozen[name]:
            raise ValueError(f"input changed: {name}")
    expected = {k:reference(read(data/(k+".json")),ROOT/"reports/cpu"/k) for k in cases}
    resources = read(dest/"resource.json")
    hours = resources["allocated_gpu_seconds"]/3600
    if resources["wall_s"] > spec["wall_seconds"] or hours > spec["max_gpu_hours"]:
        raise ValueError("exceeded budget")
    rows = [json.loads(s) for s in (dest/"trials.jsonl").read_bytes().splitlines()]
    dev = rows[:-2]
    base, chosen = rows[-2:]
    if not 1<=len(dev)<=spec["max_trials"] or [base["stage"],chosen["stage"]]!=["holdout-baseline","holdout-selected"]:
        raise ValueError("incomplete trial sequence")
    evidence = []
    for i,row in enumerate(rows):
        keys = spec["dev"] if i<len(dev) else spec["holdout"]
        if [item["case"] for item in row["cases"]] != keys:
            raise ValueError("case order")
        total = risk = tokens = 0
        for item in row["cases"]:
            key = item["case"]
            correct = expected[key]
            answer = [v.strip().lower() for v in item["text"].split("|")]
            if item["expected"] != correct or (answer==correct)!=item["exact"]:
                raise ValueError((key,correct,item))
            total += int(answer==correct)
            risk += int(len(answer)!=6 or answer[4:]!=correct[4:] or answer[1]!=correct[1])
            tokens += item["usage"]["prompt_tokens"]
            evidence.append([row["stage"],key,"|".join(correct),item["text"],item["seconds"],
                             item["usage"]["prompt_tokens"],row["run_id"]])
        m = row["metrics"]
        if (total,risk,tokens)!=(m["exact"],m["unsafe"],m["prompt_tokens"]):
            raise ValueError(row["stage"])
    def rank(row):
        m = row["metrics"]
        return (-m["exact"],m["unsafe"],m["prompt_tokens"])
    selection = read(dest/"selection.json")
    if (rank(dev[selection["trial"]])!=min(map(rank,dev)) or
        selection["selected"]!=dev[selection["trial"]]["params"] or
        chosen["params"]!=selection["selected"] or base["params"]!=spec["baseline"]):
        raise ValueError("selection mismatch")
    a,b = base["metrics"],chosen["metrics"]
    promote = b["exact"]>a["exact"] and b["unsafe"]==0 and base["params"]!=chosen["params"]
    feedback = read(dest/"feedback.json")
    if (feedback["promote"]!=promote or feedback["baseline"]!=a or feedback["candidate"]!=b
        or feedback["selected"]!=chosen["params"]):
        raise ValueError("incorrect feedback")
    with (dest/"evidence.csv").open("w",newline="",encoding="utf8") as f:
        csv.writer(f).writerows([["stage","case","expected","answer","seconds","prompt_tokens","mlflow_run"],*evidence])
    decision = dict(job=spec["id"],verified=True,trial_count=len(dev),calls=len(evidence),
                    gpu_hours=hours,unused_gpu_hours=spec["max_gpu_hours"]-hours,
                    suggested=chosen["params"] if promote else None,
                    next_action="use_selected_with_verifier" if promote else "retain_verified_workflow")
    if feedback["next_action"]!=decision["next_action"]:
        raise ValueError("decision mismatch")
    (dest/"accepted.json").write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision))
    return decision


if __name__=="__main__":
    review(Path(sys.argv[1]),Path(sys.argv[2]))
