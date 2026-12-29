"""Adapt the pinned AutoResearch notebook locally and register verified runs in MLflow."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from lab import UPSTREAM, HERE, read, save


def notebook(repo, out):
    source = subprocess.check_output(["git", "-C", str(repo), "show", UPSTREAM + ":analysis.ipynb"])
    nb = json.loads(source)
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        for old, new in [
            ("val_bpb", "rows"),
            ("memory_gb", "seconds"),
            ("Validation BPB", "Recomputed rows"),
            ("Val BPB", "Recomputed rows"),
            ("mem=", "time="),
            ("}GB", "}s"),
            ("Kept Improvements", "Kept versions (incl. seed)"),
            ("BPB", "Rows"),
            ("bpb", "rows"),
            ('below = valid[valid["rows"] <= baseline_rows + 0.0005]', "below = valid"),
            (
                "margin = (baseline_rows - best_rows) * 0.15",
                'margin = max(1, (valid["rows"].max() - best_rows) * 0.15)',
            ),
            ("baseline_rows + margin", 'valid["rows"].max() + margin'),
        ]:
            text = text.replace(old, new)
        cell["source"] = text.splitlines(True)
    save(out / "analysis.ipynb", nb)


def publish(out):
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + (HERE.parent / "runs/workflow-mlflow.db").as_posix())
    mlflow.set_experiment("agent-cache-autoresearch")
    config = read(out / "protocol.json")
    frozen = read(out / "frozen.json")
    verified = read(out / "verification/report.json")
    if verified["commit"] != frozen["commit"] or (out / "tracking.json").exists():
        raise ValueError("Different frozen version or already registered")
    with mlflow.start_run(run_name=out.name) as run:
        mlflow.log_params(
            {k: config[k] for k in ("model", "effort", "rounds", "seconds", "dev", "upstream")}
        )
        mlflow.log_param("commit", frozen["commit"])
        mlflow.log_metrics({k: frozen[k] for k in ("tokens", "elapsed_s", "model_seconds", "completed")})
        for part in ("development", "held_out"):
            for base, comparison in verified[part].items():
                mlflow.log_metric(part + "_saved_vs_" + base, comparison["rows_saved"])
        for path in sorted(out.glob("*/decision.json")):
            row = read(path)
            if row["rows"] is not None:
                mlflow.log_metric("trial_rows", row["rows"], step=int(row["trial"]))
            mlflow.log_artifact(str(path), artifact_path=row["trial"])
        for name in (
            "protocol.json",
            "results.tsv",
            "frozen.json",
            "verification/report.json",
            "verification/policy.py",
            "analysis.ipynb",
        ):
            mlflow.log_artifact(str(out / name))
    save(out / "tracking.json", dict(run_id=run.info.run_id, commit=frozen["commit"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("upstream", type=Path)
    a = p.parse_args()
    notebook(a.upstream, a.out)
    publish(a.out)
