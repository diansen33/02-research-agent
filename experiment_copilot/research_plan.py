"""Autonomous proposal and feedback loop. Only verified inputs can advance a revision."""

import argparse
import json
from pathlib import Path
import sqlite3
import re

import optuna
from optuna.distributions import CategoricalDistribution
from research_team import decide, SEED

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def key(name):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", name):
        raise ValueError(name)
    return name


def history(goal):
    root = ROOT / "reports" / key(goal["parent"])
    plan = read(root / "plan.json")
    receipt = read(root / "accepted.json")
    t = plan["ticket"]
    if (
        plan["pending"] is not None
        or receipt["verified"] != len(plan["completed"])
        or receipt["decision"] != plan["decision"]
        or t["id"] != goal["parent"]
        or t["devices"] != goal["devices"]
        or t["threshold"] != goal["min_attainment"]
        or goal["dataset"] != "mixed-test-400"
        or goal["scope"] != "proposal_only"
        or goal["metric"] != "goodput"
    ):
        raise ValueError("Unverified or incompatible parent")
    evidence = {}
    for r in plan["completed"]:
        if r["requests"] != 400:
            raise ValueError("A short window is not steady evidence")
        evidence[r["job"]] = dict(
            params=dict(rate=r["source"]["rate"], slots=t["slots"], warmup="original"),
            source=r["source"],
            **{
                k: r[k]
                for k in (
                    "compiles",
                    "queue_growth",
                    "verdict",
                    "goodput",
                    "ttft_p95_ms",
                    "attainment",
                    "wall_s",
                )
            },
        )
    return (
        dict(
            parent_run=receipt["run_id"],
            dataset=goal["dataset"],
            model=t["model"],
            routing=t["routing"],
            replicas=t["replicas"],
            requests=400,
        ),
        evidence,
    )


def feasible(goal, row):
    return (
        row["verdict"] == "pass"
        and row["attainment"] >= goal["min_attainment"]
        and row["ttft_p95_ms"] <= goal["tail_limit_ms"]
        and not any(row["compiles"])
    )


def proposals(goal, evidence, remaining):
    # Generate single-factor comparisons, excluding already observed configurations.
    controls = [
        x
        for x in evidence.values()
        if feasible(goal, x) and all(x["params"][k] in vs for k, vs in goal["space"].items())
    ]
    control = max(controls, key=lambda x: x["goodput"])["params"] if controls else goal["baseline"]
    space = goal["space"]
    trials = {}
    for row in evidence.values():
        p = row["params"]
        if all(p[k] in v for k, v in space.items()):
            trials[tuple(p[k] for k in space)] = row
    # A matched control is necessary for an unconfirmed baseline. Never claim an
    # old contaminated point as a clean control or schedule it as a duplicate.
    reserve = max(goal["reserve_per_arm_s"], max(x["wall_s"] for x in evidence.values()))
    options = {"stop": dict(reason="Evidence exhausted or further work is not justified.")}
    if remaining < reserve:
        return options
    distributions = {k: CategoricalDistribution(v) for k, v in space.items()}
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=2)
    )
    for row in trials.values():
        if row["verdict"] != "uncertain":
            study.add_trial(
                optuna.trial.create_trial(
                    params=row["params"],
                    distributions=distributions,
                    value=row["goodput"] if feasible(goal, row) else 0.0,
                )
            )
    # With only rejected measurements there is no positive objective signal.
    suggestion = study.ask(fixed_distributions=distributions).params if controls else None
    for k, values in space.items():
        for v in values:
            params = {**control, k: v}
            if params == control or tuple(params[key] for key in space) in trials:
                continue
            options[f"{k}={v}"] = dict(
                params=params,
                contrast=k,
                reference=control,
                confirmed_reference=bool(controls),
                reserve_s=reserve,
                tpe_axis_match=suggestion[k] == v if suggestion else None,
            )
    return options


def connect(folder):
    db = sqlite3.connect(folder / "program.db", timeout=15, isolation_level=None)
    db.execute(
        "CREATE TABLE IF NOT EXISTS turns (revision INTEGER PRIMARY KEY, proposal TEXT, receipt TEXT)"
    )
    return db


def state(folder):
    goal = read(folder / "goal.json")
    identity, observed = history(goal)
    remaining = min(goal["wall_budget_s"], 3600 * goal["gpu_hours"] / goal["devices"])
    remaining -= goal["startup_s"] + goal["cleanup_s"]
    db = connect(folder)
    turns = list(db.execute("SELECT revision,proposal,receipt FROM turns ORDER BY revision"))
    db.close()
    for revision, proposal, receipt in turns:
        old = json.loads(proposal)
        if old["identity"] != identity or old["goal"] != goal or old["evidence"] != observed:
            raise ValueError("Parent or goal changed; replan under a new program")
        if not receipt:
            return old
        r = json.loads(receipt)
        observed[r["job"]] = r
        remaining -= r["wall_s"]
    options = (
        proposals(goal, observed, remaining)
        if len(turns) < goal["limit"]
        else {"stop": {"reason": "round limit"}}
    )
    viable = [job for job, row in observed.items() if feasible(goal, row)]
    best = max(viable, key=lambda job: observed[job]["goodput"]) if viable else None
    return dict(
        identity=identity,
        goal=goal,
        revision=len(turns),
        remaining_s=remaining,
        best_observed_job=best,
        next_gpu_hours=max(0, remaining) * goal["devices"] / 3600,
        evidence=observed,
        options=options,
    )


def plan(folder, mode, policy):
    s = state(folder)
    if "status" in s:
        return s
    options = s["options"]
    if len(options) == 1:
        result = dict(status="stopped", choice="stop", roles=[])
    else:
        brief = dict(
            goal=s["goal"]["goal"],
            identity=s["identity"],
            remaining_s=s["remaining_s"],
            best_observed_job=s["best_observed_job"],
            constraints={k: s["goal"][k] for k in ("metric", "min_attainment", "tail_limit_ms")},
            evidence=s["evidence"],
            options=options,
            allowed=list(options),
            sensitive=list(options),
            experience=policy["experience"],
            output="Select one discriminating treatment or stop. State competing explanations, a measurable falsifier and the evidence ID. A TPE suggestion is not a measurement. Never infer a causal improvement from a contaminated reference. Stop if the decision is already supported or no option would change it.",
        )
        result = decide(brief, policy["skill"], mode)
        if result["choice"] == "stop":
            result["status"] = "stopped"
        elif result["choice"]:
            result["status"] = "approval_required"
    ticket = dict(**s, **result, live_jobs=0, mode=mode, policy=policy)
    db = connect(folder)
    # Only one proposal can be recorded per revision. Execution claims live elsewhere.
    db.execute("INSERT INTO turns(revision,proposal) VALUES (?,?)", (s["revision"], json.dumps(ticket)))
    db.close()
    return ticket


def resolve_dispute(folder, revision, choice):
    s = state(folder)
    if (
        s.get("status") != "review_required"
        or s["revision"] != revision
        or choice not in ("stop", s["primary"], s["reviewer"])
        or choice not in s["options"]
    ):
        raise ValueError("Resolve only the current dispute or stop")
    old = json.dumps(s)
    s.update(
        choice=choice,
        human_resolution=True,
        status="stopped" if choice == "stop" else "approval_required",
    )
    db = connect(folder)
    cur = db.execute(
        "UPDATE turns SET proposal=? WHERE revision=? AND proposal=? AND receipt IS NULL",
        (json.dumps(s), revision, old),
    )
    db.close()
    if cur.rowcount != 1:
        raise RuntimeError("Stale dispute")
    return s


def accept(folder, job):
    receipt = read(ROOT / "reports" / key(job) / "accepted.json")
    s = state(folder)
    if (
        s.get("status") != "approval_required"
        or receipt["revision"] != s["revision"]
        or receipt["identity"] != s["identity"]
        or receipt["program"] != s["goal"]["id"]
        or receipt["params"] != s["options"][s["choice"]]["params"]
        or receipt["job"] != job
        or job in s["evidence"]
        or receipt["wall_s"] <= 0
        or receipt["verified"] is not True
        or not receipt["review_run_id"]
        or len(receipt["compiles"]) != s["identity"]["replicas"]
        or not 0 <= receipt["attainment"] <= 1
        or min(receipt["goodput"], receipt["ttft_p95_ms"]) < 0
        or receipt["verdict"] == "pass"
        and (receipt["attainment"] < s["goal"]["min_attainment"] or receipt["queue_growth"])
        or receipt["verdict"] not in ("fail", "uncertain", "pass")
        or any(receipt["compiles"])
        and receipt["verdict"] != "uncertain"
    ):
        raise ValueError("Unapproved, stale, mismatched or unverified result")
    db = connect(folder)
    cur = db.execute(
        "UPDATE turns SET receipt=? WHERE revision=? AND receipt IS NULL",
        (json.dumps(receipt), s["revision"]),
    )
    db.close()
    if cur.rowcount != 1:
        raise RuntimeError("Already accepted")
    return state(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("goal", type=Path)
    parser.add_argument("action", choices=["inspect", "plan", "resolve", "accept"])
    parser.add_argument("--mode", choices=["single", "selective", "team"], default="selective")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--revision", type=int)
    parser.add_argument("--choice")
    parser.add_argument("--job")
    args = parser.parse_args()
    goal = read(args.goal)
    folder = ROOT / "runs" / key(goal["id"])
    if not folder.exists():
        folder.mkdir(parents=True)
        (folder / "goal.json").write_bytes(args.goal.read_bytes())
    if read(folder / "goal.json") != goal:
        raise ValueError("Use a new program ID for a new goal")
    if args.action == "accept":
        result = accept(folder, args.job)
    elif args.action == "resolve":
        result = resolve_dispute(folder, args.revision, args.choice)
    elif args.action == "plan":
        result = plan(
            folder, args.mode, read(args.policy) if args.policy else dict(skill=SEED, experience="")
        )
    else:
        result = state(folder)
    print(json.dumps(result, ensure_ascii=False, indent=2))
