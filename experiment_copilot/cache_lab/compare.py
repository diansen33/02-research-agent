"""Compare independently verified AutoResearch and Optuna runs."""

import argparse
import json
from pathlib import Path

from lab import check, fingerprint, git, read


def verified_run(folder):
    config = check(folder)
    selected = read(folder / "frozen.json")
    final = folder / "verification"
    report = read(final / "report.json")
    receipt = read(final / "execution.json")
    commit = selected["commit"]
    if (
        commit != report["commit"]
        or commit != git(folder, "rev-parse", "refs/heads/autoresearch/best")
        or report["test"] != fingerprint(final / "test.json")
        or receipt["exit_code"] != 0
        or report["metrics"] != receipt["metrics"]
    ):
        raise ValueError("Verification does not match the retained Git commit", folder)
    rows = [read(path) for path in sorted(folder.glob("*/decision.json"))]
    if len(rows) != selected["trials"]:
        raise ValueError("Trial ledger is incomplete", folder)
    return config, report, dict(
        commit=commit,
        selected_trial=selected["selected"],
        stop=selected["reason"],
        completed=selected["completed"],
        trials=selected["trials"],
        keeps=sum(row["status"] == "keep" for row in rows),
        crashes=sum(row["status"] == "crash" for row in rows),
        duplicate_proposals=sum(row["reused_from"] is not None for row in rows),
        development_rows=selected["metrics"]["rows"],
        held_out_rows=report["metrics"]["rows"],
        tokens=selected["tokens"],
        model_seconds=selected["model_seconds"],
        elapsed_s=selected["elapsed_s"],
        held_out_baselines=report["held_out"],
    )


def compare(model_run, optuna_run):
    model, m_report, m = verified_run(model_run)
    optuna, o_report, o = verified_run(optuna_run)
    if model["model"] == "optuna" or optuna["model"] != "optuna":
        raise ValueError("Pass the model run followed by the Optuna run")
    keys = ("source", "upstream", "dev", "cost", "capacity", "baseline", "rounds", "seconds", "trial_s")
    if any(model[k] != optuna[k] for k in keys) or m_report["test"] != o_report["test"]:
        raise ValueError("Runs use different replay inputs, limits or evaluator")
    return dict(
        model=model["model"],
        effort=model["effort"],
        max_trials=model["rounds"],
        max_search_seconds=model["seconds"],
        held_out_sha256=m_report["test"],
        autoresearch=m,
        optuna=o,
        held_out_rows_saved_vs_optuna=o["held_out_rows"] - m["held_out_rows"],
        held_out_by_root={
            k: n - m_report["metrics"]["roots"][k]
            for k, n in o_report["metrics"]["roots"].items()
        },
        advances_to_review=m_report["beats_both"] and m["held_out_rows"] < o["held_out_rows"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("optuna", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.model, args.optuna), ensure_ascii=False, indent=2))
