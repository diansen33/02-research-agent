"""Compare M5 decisions on a measured offer sequence and a fixed native reference."""
import argparse
import json
from pathlib import Path

from p0_offline import read_arm, norm_rid
from experiments.m5.state_cache import Benefit, Block, Pool, StateCache, Unit


def counterfactual(events, requests, native, capacity, fit, policy):
    pools = {kind: Pool(0, kind) for kind in capacity}
    units = {}

    def cost(begin, end):
        return fit["linear_ms_per_token"]*(end-begin) + fit["quadratic_ms_per_token2"]*(end**2-begin**2)

    def best(root, tokens, keys, limit):
        return max((key for key in keys if units[key][0] == root and key[1] <= limit
                    and units[key][1] == tokens[:key[1]]), key=lambda k: k[1], default=None)

    def rebuild(key, residents):
        root, tokens = units[key]
        parent = best(root, tokens, residents, key[1]-1)
        return cost(parent[1] if parent else 0, key[1])

    budgets = {pools[k]: size for k, size in capacity.items()}
    cache = (policy(budgets, rebuild) if callable(policy) else
             StateCache(budgets, policy=policy, cost_for=rebuild if policy == "gds" else None))
    seen, decisions, victim_log = set(), [], []
    for event in events:
        rid = event.get("rid", "").removesuffix("_0")
        if not rid.startswith("m5-multi-"):
            continue
        root = rid.split("-")[2]
        if event["event"] == "multi_offer_blocks":
            key = tuple(event["unit"])
            units[key] = (root, event["tokens"][:key[1]])
            blocks = tuple(Block(pools[b["pool"]], json.dumps(b["allocation"]), b["bytes"]) for b in event["blocks"])
            benefit = Benefit(rebuild(key, (k for k in units if cache.retained(k))), 0, 0, 0, 1)
            change = cache.admit(Unit(key, blocks, benefit))
            if change.unpublish:
                victim_log.append(dict(rid=rid, victims=change.unpublish))
        elif event["event"] == "extend" and rid not in seen:
            seen.add(rid)
            tokens = requests[rid]
            key = best(root, tokens, (k for k in units if cache.retained(k)), len(tokens)-1)
            m5_end = key[1] if key else 0
            native_end = native[rid]
            if key and m5_end >= native_end and cache.pin(key):
                cache.unpin(key)
            used = max(m5_end, native_end)
            decisions.append(dict(rid=rid, m5=m5_end, native_reference=native_end,
                                  restored=used, recompute_rows=len(tokens)-used))
    return dict(decisions=decisions, victims=victim_log, rows=sum(d["recompute_rows"] for d in decisions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("native", "managed", "cost", "out"):
        p.add_argument(f"--{arg}", required=True, type=Path)
    a = p.parse_args()
    config = json.loads((a.managed / "m5_config.json").read_text(encoding="utf-8"))
    reference, records, _ = read_arm(a.native)
    native = {rid: r["endpoint"] for rid, r in records.items()}
    requests = {}
    for line in (a.managed / "requests.jsonl").open("rb"):
        r = json.loads(line)
        if r["event"] == "replay_turn":
            rid = norm_rid(r["rid"])
            if native[rid] is None or reference[rid]["input_ids"] != r["input_ids"]:
                raise ValueError(f"No paired native endpoint for {rid}")
            requests[rid] = r["input_ids"]
    events = [json.loads(line) for line in (a.managed / "cache-rank-0.jsonl").open("rb")
              if line.startswith((b'{"event": "multi_offer_blocks"', b'{"event": "extend"'))]
    cost = json.loads(a.cost.read_text(encoding="utf-8"))
    result = {policy: counterfactual(events, requests, native, config["capacity"], cost, policy)
              for policy in ("lru", "gds")}
    with a.out.open("x", encoding="utf-8") as out:
        json.dump({"native_reference": "observed A prefix, fixed across arms", **result}, out, indent=2)
