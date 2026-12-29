"""AutoResearch loop for Agent Cache. One isolated Git repository per research run."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx

from cache_eval import HERE, M5, archive, measure

SOURCES = [
    HERE / "lab.py",
    HERE / "program.md",
    HERE / "cache_eval.py",
    HERE / "policy.py",
    M5 / "state_cache.py",
    M5 / "replay_multisession.py",
    M5 / "p0_offline.py",
]
UPSTREAM = "228791fb499afffb54b46200aca536f79142f117"


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(out, *args, data=None):
    return (
        subprocess.run(
            [
                "git",
                "--git-dir",
                str(out / "history.git"),
                "-c",
                "user.name=Cache Lab",
                "-c",
                "user.email=cache-lab@localhost",
                *args,
            ],
            input=data.encode("utf8") if data else None,
            stdout=subprocess.PIPE,
            check=True,
        )
        .stdout.decode("utf8")
        .rstrip("\n")
    )


def commit(out, folder, parent):
    # No checkout or reset in the user's tree. Every trial keeps a permanent ref.
    ref = "refs/heads/trials/" + folder.name
    blob = git(out, "hash-object", "-w", "--no-filters", str(folder / "policy.py"))
    if (folder / "commit").exists():
        rev = (folder / "commit").read_text().strip()
        if git(out, "rev-parse", rev + ":policy.py") != blob:
            raise ValueError("Committed code changed")
        return rev
    tree = git(out, "mktree", "-z", data=f"100644 blob {blob}\tpolicy.py\0")
    args = ["-p", parent] if parent else []
    rev = git(out, "commit-tree", tree, *args, "-m", folder.name)
    git(out, "update-ref", ref, rev)
    (folder / "commit").write_text(rev)
    if parent:
        (folder / "change.diff").write_text(git(out, "diff", parent, rev) + "\n", encoding="utf8")
    return rev


def checkout(out, rev):
    git(out, "update-ref", "refs/heads/autoresearch/best", rev)
    source = subprocess.check_output(
        ["git", "--git-dir", str(out / "history.git"), "show", rev + ":policy.py"]
    ).decode("utf8")
    (out / "best.py").write_bytes(source.encode("utf8"))
    return source


def snapshot(root, group, path):
    data = archive(root, group)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf8")
    return data


def baselines(data, folder):
    totals = {}
    for policy in ("lru", "gds"):
        path = folder / (policy + ".json")
        if path.exists():
            result = read(path)
        else:
            result = measure(data, policy)
            save(path, result)
        totals[policy] = result["summary"]
    return totals


def execute(snapshot_path, folder, limit):
    # Only the trusted evaluator reads the snapshot. No model credentials in worker env.
    start = time.monotonic()
    with (folder / "run.log").open("wb") as log:
        try:
            r = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "cache_eval.py"),
                    str(snapshot_path),
                    str(folder / "policy.py"),
                    str(folder / "result.json"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=limit,
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k
                    in (
                        "PATH",
                        "SYSTEMROOT",
                        "TEMP",
                        "TMP",
                        "HOME",
                        "LD_LIBRARY_PATH",
                        "VIRTUAL_ENV",
                        "PYTHONUTF8",
                    )
                },
            )
            status = r.returncode
        except subprocess.TimeoutExpired as exc:
            print(str(exc), file=sys.stderr)
            log.write(str(exc).encode())
            status = "timeout"
    receipt = dict(seconds=time.monotonic() - start, exit_code=status)
    if status == 0:
        receipt["metrics"] = read(folder / "result.json")["summary"]
    else:
        receipt["error"] = (folder / "run.log").read_bytes()[-2500:].decode("utf8", errors="replace")
    save(folder / "execution.json", receipt)
    return receipt


def ask(config, folder, stage, context, fields, cap):
    file = folder / (stage + ".json")
    if file.exists():
        return read(file)["answer"]
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    thinking = {
        "off": {"enable_thinking": False},
        "on": {"enable_thinking": True},
        "high": {"reasoning_effort": "high"},
    }[config["effort"]]
    body = dict(
        model=config["model"],
        max_tokens=cap,
        temperature=0.6,
        chat_template_kwargs=thinking,
        response_format=dict(type="json_schema", json_schema=dict(name=stage, strict=True, schema=schema)),
        messages=[
            dict(role="system", content=(HERE / "program.md").read_text("utf8")),
            dict(role="user", content=json.dumps(context, ensure_ascii=False)),
        ],
    )
    save(folder / (stage + "-input.json"), body)
    t = time.time()
    response = httpx.post(
        os.environ["RESEARCH_API"].rstrip("/") + "/chat/completions",
        json=body,
        timeout=min(config["request_s"], max(1, config["deadline"] - t)),
        trust_env=False,
    )
    response.raise_for_status()
    raw = response.json()
    save(folder / (stage + "-response.json"), raw)
    choice = raw["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(stage, choice["finish_reason"], folder)
    answer = json.loads(choice["message"]["content"])
    if set(answer) != set(fields) or any(
        not isinstance(answer[k], str) or ("enum" in rule and answer[k] not in rule["enum"])
        for k, rule in fields.items()
    ):
        raise ValueError(stage, answer)
    save(file, dict(answer=answer, usage=raw["usage"], seconds=time.time() - t))
    return answer


TEXT = dict(type="string")


def options(*labels):
    return dict(type="string", enum=list(labels))


def propose(cfg, folder, incumbent, source, history):
    if cfg["model"] == "optuna":
        return numeric_proposal(folder, history)
    context = dict(
        task="Design and implement a new experiment or explain why to stop. Supply complete code.",
        baseline=cfg["baseline"],
        current=incumbent,
        policy=source,
        previous_trials=history,
        last_attempt=(folder.parent / f"{len(history):03d}" / "policy.py").read_text("utf8"),
        evaluator={
            p.name: p.read_text("utf8")
            for p in [M5 / "state_cache.py", M5 / "replay_multisession.py", HERE / "cache_eval.py"]
        },
    )
    return ask(
        cfg,
        folder,
        "proposal",
        context,
        dict(action=options("experiment", "stop"), hypothesis=TEXT, falsifier=TEXT, code=TEXT),
        8192,
    )


def numeric_proposal(folder, history):
    import optuna

    if (folder / "proposal.json").exists():
        return read(folder / "proposal.json")["answer"]
    # Same traces, trial cap and verifier. Fixed family, no access to model trials.
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=len(history), n_startup_trials=3)
    )
    ranges = {
        k: optuna.distributions.FloatDistribution(-2.0, 2.0) for k in ("hit", "cost", "size", "reuse")
    }
    for row in history:
        prev = read(folder.parent / row["trial"] / "params.json")
        if row["status"] != "crash":
            study.add_trial(optuna.trial.create_trial(params=prev, distributions=ranges, value=row["rows"]))
    weights = study.ask(fixed_distributions=ranges).params
    save(folder / "params.json", weights)
    code = f"""def decide(new, residents, space):
    def priority(i):
        u = residents[i]
        size = u["kv"]/space["kv"]["limit"] + u["state"]/space["state"]["limit"]
        return ({weights["hit"]}*u["hits"] + {weights["cost"]}*u["rebuild_ms"]/1000
                + {weights["size"]}*size + {weights["reuse"]}*int(u["same_session"]) - u["idle"]/100)
    return sorted(range(len(residents)), key=priority)
"""
    result = dict(
        action="experiment", hypothesis="TPE weighted eviction", falsifier="No row reduction", code=code
    )
    save(folder / "proposal.json", dict(answer=result))
    return result


def decide(cfg, folder, proposal, receipt, incumbent):
    if receipt["exit_code"] != 0:
        return dict(vote="discard", interpretation=receipt["error"], next_step="continue")
    if cfg["model"] == "optuna":
        return dict(vote="keep", interpretation="Use strict measured improvement", next_step="continue")
    return ask(
        cfg,
        folder,
        "review",
        dict(
            task="Compare with the incumbent. Explain per-root effects, vote and decide whether to continue.",
            proposal=proposal,
            prior=incumbent,
            measured=receipt["metrics"],
            baseline=cfg["baseline"],
        ),
        dict(vote=options("keep", "discard"), interpretation=TEXT, next_step=options("continue", "stop")),
        4096,
    )


def record(folder, parent, revision, proposal, receipt, review, incumbent):
    crash = receipt["exit_code"] != 0
    metrics = None if crash else receipt["metrics"]
    keep = not crash and review["vote"] == "keep" and metrics["rows"] < incumbent["rows"]
    row = dict(
        trial=folder.name,
        parent=parent,
        commit=revision,
        hypothesis=proposal["hypothesis"],
        reused_from=receipt.get("reused_from"),
        falsifier=proposal["falsifier"],
        status="crash" if crash else "keep" if keep else "discard",
        rows=None if crash else metrics["rows"],
        seconds=receipt["seconds"],
        review=review,
        root_savings={} if crash else {k: v - metrics["roots"][k] for k, v in incumbent["roots"].items()},
        best=revision if keep else parent,
    )
    save(folder / "decision.json", row)
    return row


def table(out, seed, history):
    with (out / "results.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["commit", "rows", "seconds", "status", "description"])
        writer.writerow([seed["commit"][:12], seed["metrics"]["rows"], seed["seconds"], "keep", "LRU"])
        for r in history:
            writer.writerow(
                [r["commit"][:12], r["rows"], r["seconds"], r["status"], " ".join(r["hypothesis"].split())]
            )


def setup(out, args):
    subprocess.run(
        ["git", "init", "--bare", "--initial-branch=autoresearch/best", str(out / "history.git")],
        check=True,
    )
    code = {p.name: fingerprint(p) for p in SOURCES}
    data = snapshot(args.root, 1, out / "dev.json")
    baseline = baselines(data, out)
    folder = out / "000"
    folder.mkdir()
    (folder / "policy.py").write_bytes((HERE / "policy.py").read_bytes())
    rev = commit(out, folder, None)
    checkout(out, rev)
    initial = execute(out / "dev.json", folder, args.trial_s)
    if initial["exit_code"] != 0:
        raise RuntimeError(initial["error"])
    result = read(folder / "result.json")
    lru = read(out / "lru.json")
    if any(result[k] != lru[k] for k in ("decisions", "victims", "rows")):
        raise ValueError("Policy boundary failed to reproduce original LRU")
    save(out / "start.json", dict(commit=rev, **initial))
    save(
        out / "protocol.json",
        dict(
            model=args.model,
            effort=args.effort,
            rounds=args.rounds,
            archive_root=str(args.root.resolve()),
            capacity=data["capacity"],
            cost=fingerprint(args.root / "multisession-inputs/cost.json"),
            request_s=args.request_s,
            trial_s=args.trial_s,
            seconds=args.seconds,
            deadline=time.time() + args.seconds,
            source=code,
            baseline=baseline,
            dev=fingerprint(out / "dev.json"),
            upstream=UPSTREAM,
        ),
    )


def check(out):
    cfg = read(out / "protocol.json")
    if cfg["source"] != {p.name: fingerprint(p) for p in SOURCES} or cfg["dev"] != fingerprint(
        out / "dev.json"
    ):
        raise ValueError("Frozen evaluator or input changed")
    return cfg


def search(out):
    cfg = check(out)
    if (out / "frozen.json").exists():
        return read(out / "frozen.json")
    seed = read(out / "start.json")
    best, incumbent = seed["commit"], seed["metrics"]
    evaluated = {(out / "000/policy.py").read_text("utf8").strip(): "000"}
    history = []
    reason = "round limit"
    table(out, seed, history)
    for i in range(1, cfg["rounds"] + 1):
        folder = out / f"{i:03d}"
        if (folder / "decision.json").exists():
            row = read(folder / "decision.json")
            if row["parent"] != best:
                raise ValueError("Branch history diverged")
        else:
            source = checkout(out, best)
            if time.time() >= cfg["deadline"]:
                reason = "budget"
                break
            folder.mkdir(exist_ok=True)
            proposal = propose(cfg, folder, incumbent, source, history)
            if proposal["action"] == "stop":
                reason = proposal["hypothesis"]
                break
            if not proposal["code"].strip():
                raise ValueError("Empty experiment")
            (folder / "policy.py").write_text(proposal["code"], encoding="utf8")
            rev = commit(out, folder, best)
            repeated = evaluated.get(proposal["code"].strip())
            if (folder / "execution.json").exists():
                receipt = read(folder / "execution.json")
            elif repeated is not None:
                receipt = dict(read(out / repeated / "execution.json"), seconds=0, reused_from=repeated)
                save(folder / "execution.json", receipt)
            else:
                remaining = cfg["deadline"] - time.time()
                if remaining <= 0:
                    reason = "budget after proposal"
                    break
                receipt = execute(out / "dev.json", folder, min(cfg["trial_s"], remaining))
            if repeated is not None:
                review = dict(
                    vote="discard",
                    interpretation="Identical to " + repeated + ". Propose a different policy.",
                    next_step="continue",
                )
            elif time.time() >= cfg["deadline"] and receipt["exit_code"] == 0:
                review = dict(vote="discard", interpretation="No time for review", next_step="stop")
            else:
                review = decide(cfg, folder, proposal, receipt, incumbent)
            row = record(folder, best, rev, proposal, receipt, review, incumbent)
        history.append(row)
        evaluated.setdefault((folder / "policy.py").read_text("utf8").strip(), folder.name)
        best = row["best"]
        if row["status"] == "keep":
            incumbent = read(folder / "execution.json")["metrics"]
        checkout(out, best)
        table(out, seed, history)
        print(i, row["status"], row["rows"], best[:12], flush=True)
        if row["review"]["next_step"] == "stop":
            reason = "researcher stopped"
            break
    checkout(out, best)
    if not history:
        print("No trial completed. This run cannot establish autonomous research.")
    usage = [read(p) for stage in ("proposal", "review") for p in out.glob("*/" + stage + ".json")]
    frozen = dict(
        commit=best,
        metrics=incumbent,
        reason=reason,
        trials=len(history),
        selected=next((r["trial"] for r in reversed(history) if r["status"] == "keep"), "000"),
        completed=sum(r["status"] != "crash" and r["reused_from"] is None for r in history),
        tokens=sum(x["usage"]["total_tokens"] for x in usage if "usage" in x),
        model_seconds=sum(x["seconds"] for x in usage if "seconds" in x),
        elapsed_s=time.time() - cfg["deadline"] + cfg["seconds"],
    )
    save(out / "frozen.json", frozen)
    return frozen


def verify(out, root):
    cfg = check(out)
    frozen = read(out / "frozen.json")
    if not frozen["completed"]:
        raise ValueError("No completed experiment")
    if (
        str(root.resolve()) != cfg["archive_root"]
        or fingerprint(root / "multisession-inputs/cost.json") != cfg["cost"]
    ):
        raise ValueError("Archive or cost calibration changed")
    final = out / "verification"
    final.mkdir(exist_ok=True)
    rev = frozen["commit"]
    policy = subprocess.check_output(["git", "--git-dir", str(out / "history.git"), "show", rev + ":policy.py"])
    lock = final / "inputs.json"
    test_path = final / "test.json"
    if lock.exists():
        if read(lock) != dict(commit=rev, test=fingerprint(test_path)) or (final / "policy.py").read_bytes() != policy:
            raise ValueError("Frozen verification inputs changed")
        test = read(test_path)
    else:
        (final / "policy.py").write_bytes(policy)
        test = snapshot(root, 2, test_path)
        save(lock, dict(commit=rev, test=fingerprint(test_path)))
    if test["capacity"] != cfg["capacity"] or fingerprint(test_path) == cfg["dev"]:
        raise ValueError("Unexpected verification trace or capacity")
    if (final / "report.json").exists():
        return read(final / "report.json")

    dev_dir = final / "dev"
    dev_dir.mkdir(exist_ok=True)
    (dev_dir / "policy.py").write_bytes(policy)
    repeat = verification_trial(out / "dev.json", dev_dir, cfg["trial_s"])
    if repeat["exit_code"] != 0:
        raise RuntimeError(repeat["error"])
    if repeat["metrics"] != frozen["metrics"] or read(dev_dir / "result.json") != read(
        out / frozen["selected"] / "result.json"
    ):
        raise ValueError("Frozen policy did not reproduce")
    baseline = baselines(test, final)
    receipt = verification_trial(test_path, final, cfg["trial_s"])
    if receipt["exit_code"] != 0:
        raise RuntimeError(receipt["error"])

    def comparison(bases, metrics):
        return {
            k: dict(
                rows_saved=v["rows"] - metrics["rows"],
                by_root={r: n - metrics["roots"][r] for r, n in v["roots"].items()},
            )
            for k, v in bases.items()
        }

    dev = comparison(cfg["baseline"], frozen["metrics"])
    held = comparison(baseline, receipt["metrics"])
    report = dict(
        commit=rev,
        development=dev,
        held_out=held,
        metrics=receipt["metrics"],
        test=fingerprint(final / "test.json"),
        beats_both=all(v["rows_saved"] > 0 for group in (dev, held) for v in group.values()),
        scope="Fixed offer and native replay only. No online deployment.",
    )
    save(final / "report.json", report)
    return report


def verification_trial(snapshot_path, folder, limit):
    path = folder / "execution.json"
    if path.exists():
        return read(path)
    return execute(snapshot_path, folder, limit)


@contextmanager
def exclusive(out):
    lock = out / "owner"
    lock.mkdir()
    try:
        yield
    finally:
        lock.rmdir()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["start", "resume", "verify"])
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=M5 / "results")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--effort", choices=["off", "on", "high"], default="high")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--trial-s", type=int, default=180)
    p.add_argument("--request-s", type=int, default=600)
    args = p.parse_args()
    if args.action == "start":
        args.out.mkdir(parents=True)
    with exclusive(args.out):
        if args.action == "start":
            setup(args.out, args)
        result = verify(args.out, args.root) if args.action == "verify" else search(args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
