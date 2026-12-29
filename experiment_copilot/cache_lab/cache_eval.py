"""Trusted M5 replay. The model's only executable artifact runs in Monty, never CPython."""

import json
import sys
from collections import Counter
from pathlib import Path

from pydantic_monty import Monty

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
M5 = PROJECT / "experiments/m5"
sys.path[:0] = [str(PROJECT), str(M5)]
from p0_offline import norm_rid, read_arm
from replay_multisession import counterfactual
from experiments.m5.state_cache import StateCache


def archive(root, group):
    prefix = "20261211-160909-multi-16-holdout" + str(group)
    native, managed = (root / f"{prefix}-{arm}" / "data" for arm in ("A", "C"))
    for directory in (native, managed):
        if int((directory.parent / "exit_code").read_text()) != 0:
            raise ValueError(directory)
    requests, records, stats = read_arm(native)
    if stats["unknown"] or stats["ranks"] != list(range(8)) or len(records) != 384:
        raise ValueError("Incomplete native reference", native)
    capacity = json.loads((managed / "m5_config.json").read_bytes())["capacity"]
    fit = json.loads((root / "multisession-inputs/cost.json").read_bytes())
    inputs = {}
    for line in (managed / "requests.jsonl").open("rb"):
        r = json.loads(line)
        if r["event"] == "replay_turn":
            rid = norm_rid(r["rid"])
            if rid in inputs or requests[rid]["input_ids"] != r["input_ids"]:
                raise ValueError("Unpaired input", rid)
            inputs[rid] = r["input_ids"]
    if inputs.keys() != records.keys():
        raise ValueError("A/C request sets differ")
    events = []
    seen = set()
    # Keep only first extends, with the same physical offer order as replay_multisession.
    for line in (managed / "cache-rank-0.jsonl").open("rb"):
        if not line.startswith((b'{"event": "multi_offer_blocks"', b'{"event": "extend"')):
            continue
        e = json.loads(line)
        rid = norm_rid(e["rid"])
        if not rid.startswith("m5-multi-"):
            continue
        if rid not in inputs:
            raise ValueError("Unpaired event", rid)
        if e["event"] == "extend":
            if rid in seen:
                continue
            seen.add(rid)
            events.append(dict(event="extend", rid=rid))
        else:
            events.append({k: e[k] for k in ("event", "rid", "unit", "tokens", "blocks")})
    if seen != inputs.keys() or len(events) == len(seen):
        raise ValueError("Incomplete replay", managed)
    return dict(
        events=events,
        requests=inputs,
        native={k: r["endpoint"] for k, r in records.items()},
        capacity=capacity,
        fit=fit,
    )


class PolicyCache(StateCache):
    """The policy can reject or order legal victims. StateCache owns all mutation."""

    def __init__(self, capacity, rebuild, session):
        super().__init__(capacity, policy="lru")
        self.session = session
        self.rebuild = rebuild
        self.hits = Counter()
        self.admissions = 0
        self.offers = 0

    def _touch(self, entry):
        self.hits[entry.unit.key] += 1
        super()._touch(entry)

    def _eviction_order(self, entry):
        return self.order[entry.unit.key], entry.last_access

    def admit(self, unit, *, preview=False):
        from experiments.m5.state_cache import Change

        self.offers += 1
        if self.retained(unit.key):
            return super().admit(unit, preview=preview)
        incoming = {b.identity for b in unit.blocks}
        space = {p.kind: dict(limit=n, used=self._used[p]) for p, n in self.capacity.items()}

        def features(u, entry):
            sizes = Counter()
            for b in u.blocks:
                if (entry is None and not self._refs[b.identity]) or (
                    entry is not None and self._refs[b.identity] == 1 and b.identity not in incoming
                ):
                    sizes[b.pool.kind] += b.bytes
            return dict(
                end=u.key[1],
                hits=self.hits[u.key],
                idle=self._clock - entry.last_access if entry else 0,
                age=self._clock - entry.published_at if entry else 0,
                same_session=u.key[0].split("-")[2] == unit.key[0].split("-")[2],
                kv=sizes["kv"],
                state=sizes["state"],
                rebuild_ms=self.rebuild(u.key, self._entries),
            )

        entries = [e for e in self._entries.values() if not e.retired and not e.pins]
        args = dict(new=features(unit, None), residents=[features(e.unit, e) for e in entries], space=space)
        order = self.session.feed_run("decide(new, residents, space)", inputs=args)
        if order is None:
            return Change(False, "declined")
        if (
            type(order) is not list
            or not all(type(i) is int for i in order)
            or sorted(order) != list(range(len(entries)))
        ):
            raise ValueError("decide must return None or a full permutation", order)
        self.order = {entries[i].unit.key: rank for rank, i in enumerate(order)}
        change = super().admit(unit, preview=preview)
        self.admissions += int(change.admitted)
        if any(n < 0 or n > self.capacity[p] for p, n in self.used_bytes().items()):
            raise AssertionError("Pool budget violated")
        return change


def measure(data, policy):
    result = counterfactual(**data, policy=policy)
    roots = Counter()
    seen = set()
    for d in result["decisions"]:
        rid = d["rid"]
        n = len(data["requests"][rid])
        if (
            rid in seen
            or not 0 <= data["native"][rid] <= d["restored"] < n
            or d["recompute_rows"] != n - d["restored"]
        ):
            raise ValueError("Invalid restoration", rid)
        seen.add(rid)
        roots[rid.split("-")[2]] += d["recompute_rows"]
    if seen != data["requests"].keys() or sum(roots.values()) != result["rows"]:
        raise ValueError("Lost requests")
    result["summary"] = dict(
        rows=result["rows"],
        roots=dict(roots),
        requests=len(seen),
        evictions=sum(len(x["victims"]) for x in result["victims"]),
    )
    return result


def evaluate(data, source):
    with Monty(max_processes=1) as pool:
        with pool.checkout(
            script_name="policy.py", limits=dict(max_feed_duration_secs=0.25, max_memory=16 * 1024 * 1024)
        ) as session:
            session.feed_run(source)

            def factory(capacity, rebuild):
                nonlocal cache
                cache = PolicyCache(capacity, rebuild, session)
                return cache

            cache = None
            result = measure(data, factory)
            result["summary"].update(offers=cache.offers, admissions=cache.admissions)
            return result


if __name__ == "__main__":
    snapshot, source, output = map(Path, sys.argv[1:])
    result = evaluate(json.loads(snapshot.read_bytes()), source.read_text("utf8"))
    output.write_text(json.dumps(result), encoding="utf8")
