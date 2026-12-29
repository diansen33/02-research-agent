"""Offline contract tests. No model, archive, network, or GPU."""

import json
from argparse import Namespace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cache_eval import HERE, evaluate, measure
from lab import checkout, commit, execute, git, record, save, setup, verify


def fixture():
    # A and B occupy two slots. C arrives before A is reused.
    events = []
    for i in range(3):
        events.append(
            dict(
                event="multi_offer_blocks",
                rid=f"m5-multi-{i}-0-consume",
                unit=[f"m5-multi-{i}-0", 2, 0],
                tokens=[1, 2],
                blocks=[dict(pool=k, allocation=i, bytes=1) for k in ("kv", "state")],
            )
        )
    rid = "m5-multi-0-1-consume"
    events.append(dict(event="extend", rid=rid))
    return dict(
        events=events,
        requests={rid: [1, 2, 3]},
        native={rid: 0},
        capacity={"kv": 2, "state": 2},
        fit={"linear_ms_per_token": 1, "quadratic_ms_per_token2": 0},
    )


class Contract(unittest.TestCase):
    def test_real_cache_and_git(self):
        data = fixture()
        seed = (HERE / "policy.py").read_text("utf8")
        ref = measure(data, "lru")
        result = evaluate(data, seed)
        self.assertEqual(ref["victims"], result["victims"])
        self.assertEqual(ref["decisions"], result["decisions"])
        self.assertEqual(ref["rows"], 3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            git(out, "init", "--bare")
            snapshot = out / "data.json"
            snapshot.write_text(json.dumps(data))
            initial = out / "000"
            initial.mkdir()
            (initial / "policy.py").write_bytes(seed.encode())
            best = commit(out, initial, None)
            incumbent = ref["summary"]
            better = (
                "def decide(new, residents, space):\n    return list(reversed(range(len(residents))))\n"
            )
            for i, (source, expected) in enumerate(
                [
                    (better, "keep"),
                    (seed, "discard"),
                    ("def decide(new, residents, space):\n    return [999]", "crash"),
                ],
                1,
            ):
                folder = out / f"{i:03d}"
                folder.mkdir()
                (folder / "policy.py").write_bytes(source.encode())
                rev = commit(out, folder, best)
                receipt = execute(snapshot, folder, 30)
                row = record(
                    folder,
                    best,
                    rev,
                    dict(hypothesis="test eviction", falsifier="rows"),
                    receipt,
                    dict(vote="keep"),
                    incumbent,
                )
                self.assertEqual(row["status"], expected, receipt)
                if expected == "keep":
                    incumbent = receipt["metrics"]
                    self.assertEqual(incumbent["rows"], 1)
                best = row["best"]
                self.assertEqual(checkout(out, best), better)
                self.assertEqual(git(out, "rev-parse", "refs/heads/autoresearch/best"), best)
            self.assertIn("full permutation", (folder / "run.log").read_text())

    def test_verification_reuses_completed_development_receipt(self):
        dev, held = fixture(), fixture()
        next(iter(held["requests"].values())).append(4)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calibration = out / "multisession-inputs"
            calibration.mkdir()
            save(calibration / "cost.json", dev["fit"])
            args = Namespace(root=out, model="optuna", effort="off", rounds=1,
                             request_s=30, trial_s=30, seconds=90)
            with patch("lab.archive", side_effect=[dev, held]):
                setup(out, args)
                seed = json.loads((out / "start.json").read_bytes())
                save(out / "frozen.json", dict(seed, completed=1, selected="000"))
                def interrupted(path, folder, limit):
                    if folder.name == "verification":
                        raise InterruptedError("stopped before the holdout evaluation")
                    return execute(path, folder, limit)
                with patch("lab.execute", side_effect=interrupted):
                    with self.assertRaises(InterruptedError):
                        verify(out, out)
                with patch("lab.execute", wraps=execute) as replay:
                    report = verify(out, out)
                    self.assertEqual(replay.call_count, 1)
                    self.assertEqual(replay.call_args.args[1].name, "verification")
                    self.assertNotEqual(report["metrics"]["rows"], seed["metrics"]["rows"])
                    self.assertEqual(verify(out, out), report)
                    self.assertEqual(replay.call_count, 1)


if __name__ == "__main__":
    unittest.main()
