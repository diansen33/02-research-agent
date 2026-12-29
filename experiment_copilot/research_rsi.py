"""Develop a versioned planning skill on verified Harbor failures. Holdout grading stays external."""

import argparse
import asyncio
from difflib import unified_diff
import json
from pathlib import Path

from research_team import SEED, infer
from research_tasks import solve, render

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "research_inputs" / "harbor-capacity"
HISTORY = ROOT / "reports" / "workflow-hosts-01"


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def tasks(groups):
    return [case for cases in groups.values() for case in cases]


def failures(cases):
    notes = []
    for case in cases:
        for path in sorted(HISTORY.glob(case + "-*-verifier.json")):
            row = read(path)
            if row["reward"]:
                continue
            log = read(path.with_name(path.name.replace("-verifier", "-local")))
            if row["checks"] != log["checks"] or row["task"] != case:
                raise ValueError(path)
            decisions = [{k: s["answer"].get(k) for k in ("action", "window")} for s in log["steps"]]
            notes.append(
                dict(
                    task=case,
                    arm=row["arm"],
                    decisions=decisions,
                    wrong=[k for k, v in row["checks"].items() if not v],
                )
            )
    return notes


async def experience():
    from tools_mcp import search_rules

    return await search_rules(
        "Steady-state evidence, archive reuse, independent verification and stop rules"
    )


def run_case(case, skill, notes, mode):
    task = TASKS / case
    snapshot = read(task / "environment" / "snapshot.json")
    answer, trace = solve((task / "instruction.md").read_text("utf8"), snapshot, skill, mode, notes)
    return dict(
        task=case,
        steps=trace["roles"] + [dict(role="host", answer=answer)],
        primary=render(snapshot, trace["primary"]),
        tokens=trace["tokens"],
        seconds=trace["seconds"],
    )


def grade(row):
    want = read(TASKS / row["task"] / "tests" / "expected.json")
    got = row["steps"][-1]["answer"]
    checks = {k: k in got and got[k] == v for k, v in want.items()}
    primary = all(row["primary"][k] == want[k] for k in ("action", "window"))
    return dict(checks=checks, passed=all(checks.values()), primary_correct=primary)


def develop(out, split, rounds, calls):
    import gepa.optimize_anything as oa
    from gepa.optimize_anything import GEPAConfig, EngineConfig, ReflectionConfig

    groups = [g for part in split.values() for g in part]
    cases = [c for part in split.values() for c in tasks(part)]
    dev = tasks(split["development"])
    known = read(ROOT / "research_split.json")
    seen_groups = set(known["development"]) | set(known["regression"])
    seen_cases = set(tasks(known["development"]) + tasks(known["regression"]))
    if (
        not dev
        or rounds < 1
        or calls < len(dev) + 3
        or len(groups) != len(set(groups))
        or len(cases) != len(set(cases))
        or any(Path(c).name != c or c in (".", "..") for c in cases)
        or set(split["holdout"]) & seen_groups
        or set(tasks(split["holdout"])) & seen_cases
    ):
        raise ValueError(
            "Keep independent source groups and cases disjoint. Never retest a seen case as blind."
        )
    out.mkdir(parents=True)
    save(out / "split.json", split)
    notes = asyncio.run(experience())
    if not notes.strip():
        raise ValueError("Empty ReMe result")
    (out / "experience.md").write_text(notes, encoding="utf8")
    history = failures(dev)
    save(out / "history.json", history)
    baseline = out / "gen-0"
    baseline.mkdir()
    (baseline / "skill.md").write_text(SEED, encoding="utf8")
    parent = SEED
    chosen = 0
    cache = {}
    for n in range(1, rounds + 1):
        folder = out / f"gen-{n}"
        folder.mkdir()

        def evaluate(candidate, example):
            key = (candidate, example)
            if key not in cache:
                row = run_case(example, candidate, notes, "selective")
                row.update(grade(row))
                cache[key] = row
                with (folder / "evaluations.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(dict(skill=candidate, **row), ensure_ascii=False), file=f)
            r = cache[key]
            # No partial reward for mechanically rendered fields.
            return 0.75 * int(r["passed"]) + 0.25 * int(r["primary_correct"]), dict(
                instruction=(TASKS / example / "instruction.md").read_text("utf8"),
                visible_snapshot=read(TASKS / example / "environment" / "snapshot.json"),
                wrong_fields=[k for k, v in r["checks"].items() if not v],
                primary_correct=r["primary_correct"],
                trajectory=r["steps"],
                earlier_failures=[h for h in history if h["task"] == example],
            )

        def scores(skill):
            return {c: evaluate(skill, c)[0] for c in dev}

        before = scores(parent)
        if min(before.values()) == 1:
            save(
                folder / "result.json",
                dict(parent=chosen, reason="development saturated", before=before),
            )
            break

        def reflect(prompt):
            messages = [dict(role="user", content=prompt)] if isinstance(prompt, str) else prompt
            text, usage, seconds = infer(messages, 512, temperature=0.3)
            with (folder / "reflection.jsonl").open("a", encoding="utf8") as f:
                print(json.dumps(dict(text=text, usage=usage, seconds=seconds)), file=f)
            return text

        config = GEPAConfig(
            engine=EngineConfig(
                max_metric_calls=calls,
                max_candidate_proposals=4,
                seed=n,
                parallel=False,
                cache_evaluation=True,
                use_cloudpickle=False,
                run_dir=str(folder / "gepa"),
            ),
            reflection=ReflectionConfig(
                reflection_lm=reflect,
                reflection_minibatch_size=min(2, len(dev)),
                skip_perfect_score=True,
                perfect_score=1.0,
                reflection_prompt_template=ReflectionConfig().reflection_prompt_template
                + "\nReturn only one fenced code block containing a reusable experiment planning policy under 180 words. Never include case IDs, specific rates, answers or change the protocol.",
            ),
        )
        result = oa.optimize_anything(
            seed_candidate=parent, evaluator=evaluate, dataset=dev, valset=dev, config=config
        )
        child = result.best_candidate
        after = scores(child)
        # A gain on the first vote alone cannot promote a generation.
        improve = sum(v >= 0.75 for v in after.values()) > sum(
            v >= 0.75 for v in before.values()
        ) and all(after[k] >= v for k, v in before.items())
        (folder / "skill.md").write_text(child, encoding="utf8")
        (folder / "change.diff").write_text(
            "".join(unified_diff(parent.splitlines(True), child.splitlines(True))), encoding="utf8"
        )
        save(
            folder / "result.json",
            dict(
                parent=chosen,
                selected=improve,
                before=before,
                after=after,
                metric_calls=result.total_metric_calls,
                candidates=result.num_candidates,
            ),
        )
        if not improve:
            break
        chosen, parent = n, child
    save(
        out / "selection.json",
        dict(
            generation=chosen,
            skill=parent,
            seed=SEED,
            experience=notes,
            rounds=rounds,
            calls_per_round=calls,
        ),
    )
    # Keep the original development outputs for comparing generations without new calls.
    for case in dev:
        for arm, skill in [("experience", SEED), ("candidate", parent)]:
            row = dict(arm=arm, **cache[skill, case])
            if arm == "candidate" and chosen == 0:
                row["reused_from"] = "experience"
            save(out / f"{case}-{arm}-local.json", row)


def compare(out, part):
    selected = read(out / "selection.json")
    cases = tasks(read(out / "split.json")[part])
    if not cases or (part == "holdout" and not selected["generation"]):
        raise ValueError("No independent holdout or no improved development skill")
    if part == "holdout" and not all(
        read(out / p / "report.json")["no_regression"] for p in ("development", "regression")
    ):
        raise ValueError("Do not spend holdout cases on a regressed policy")
    folder = out / part
    folder.mkdir()
    seed = selected["seed"]
    for case in cases:
        arms = {
            "seed": (seed, "", "selective"),
            "experience": (seed, selected["experience"], "selective"),
            "candidate": (selected["skill"], selected["experience"], "selective"),
        }
        if part != "holdout":
            arms.update(single=(seed, "", "single"), team=(seed, "", "team"))
        done = {}
        for arm, args in arms.items():
            if part == "development" and arm in ("candidate", "experience"):
                row = read(out / f"{case}-{arm}-local.json")
            elif args in done:
                row = dict(done[args], reused_from=done[args]["arm"])
            else:
                row = run_case(case, *args)
            row["arm"] = arm
            save(folder / f"{case}-{arm}-local.json", row)
            done[args] = row


def report(out, part):
    folder = out / part
    arms = ["seed", "experience", "candidate"]
    if part != "holdout":
        arms += ["single", "team"]
    rows = {a: {} for a in arms}
    for case in tasks(read(out / "split.json")[part]):
        for arm in arms:
            base = folder / f"{case}-{arm}"
            r = read(Path(str(base) + "-local.json"))
            v = read(Path(str(base) + "-verifier.json"))
            if (
                v["arm"] != arm
                or v["task"] != case
                or v["reward"] != int(all(v["checks"].values()))
                or v["answer"] != r["steps"][-1]["answer"]
            ):
                raise ValueError(base)
            rows[arm][case] = dict(
                reward=v["reward"],
                tokens=r["tokens"],
                seconds=r["seconds"],
                primary_correct=v["primary_correct"],
                interventions=int(r["steps"][-1]["answer"]["action"] == "review_required"),
                reviews=int(len(r["steps"]) == 3),
                reused_from=r.get("reused_from"),
                wrong=[k for k, b in v["checks"].items() if not b],
            )
    wins = {a: {c for c, r in cases.items() if r["reward"]} for a, cases in rows.items()}
    totals = {
        a: {
            k: sum(r[k] for r in cases.values())
            for k in ("reward", "tokens", "seconds", "primary_correct", "interventions", "reviews")
        }
        for a, cases in rows.items()
    }
    summary = dict(
        rows=rows,
        totals=totals,
        new_inference={
            k: sum(
                r[k]
                for arm, results in rows.items()
                for r in results.values()
                if not r["reused_from"]
                and not (part == "development" and arm in ("candidate", "experience"))
            )
            for k in ("tokens", "seconds")
        },
        no_regression=all(wins[a] <= wins["candidate"] for a in arms[:2]),
        dominates=all(wins[a] < wins["candidate"] for a in arms[:2]),
    )
    save(folder / "report.json", summary)
    return totals


def release(out, rollback):
    selection = read(out / "selection.json")
    if not rollback:
        if (
            not selection["generation"]
            or not read(out / "holdout" / "report.json")["dominates"]
            or not all(
                read(out / p / "report.json")["no_regression"] for p in ["development", "regression"]
            )
        ):
            raise ValueError("Retain seed. No verified improvement without regressions.")
    version = 0 if rollback else selection["generation"]
    skill = selection["seed"] if rollback else selection["skill"]
    policy = dict(
        skill=skill, experience="" if rollback else selection["experience"], generation=version
    )
    (out / "active.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf8")
    with (out / "releases.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(dict(generation=version, rollback=rollback)), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["develop", "compare", "report", "promote", "rollback"])
    p.add_argument("out", type=Path)
    p.add_argument("--part", choices=["development", "regression", "holdout"])
    p.add_argument("--split", type=Path, default=ROOT / "research_split.json")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--calls", type=int, default=18)
    args = p.parse_args()
    if args.action == "develop":
        develop(args.out, read(args.split), args.rounds, args.calls)
    elif args.action == "compare":
        compare(args.out, args.part)
    elif args.action == "report":
        print(json.dumps(report(args.out, args.part), indent=2))
    else:
        release(args.out, args.action == "rollback")
