"""Read frozen M5, C1 and B1 archives. No engine imports or device work."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

RANKS = range(8)
MATCH = {"native_match", "native_fallback", "borrow"}
PRODUCER = {"unit_capture", "publish", "multi_finish_offer", "checkpoint_skip",
            "publish_skip", "multi_publish_aborted", "publish_rejected"}
TRACE = MATCH | PRODUCER | {"multi_allocator", "capabilities", "extend",
                            "capacity_eviction", "native_unlock", "multi_offer_blocks"}


def norm_rid(rid):
    return rid.removesuffix("_0")


def common_prefix(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def admission(match, first):
    """Only the decision immediately preceding this rank's first extend counts."""
    if match is None:
        return None
    if first["scheduler_used_checkpoint"]:
        unit = first["unit"]
        if match["event"] == "borrow" and match["unit"] == unit and unit[1] == first["checkpoint_end"]:
            return ("borrow", unit[1], tuple(unit))
    elif match["event"] == "native_match" or (
            match["event"] == "native_fallback" and match["end"] == first["native_fallback_end"]):
        return (match["event"], match["end"], None)
    return None


def read_arm(directory):
    requests = {}
    for line in (directory / "requests.jsonl").open("rb"):
        r = json.loads(line)
        if r["event"] == "replay_turn":
            requests[norm_rid(r["rid"])] = r

    # The merged stream is time ordered. Skip large per-block release records before decoding.
    markers = tuple(b'{"event": "' + name.encode() + b'"' for name in TRACE)
    events = defaultdict(lambda: defaultdict(list))
    removals = defaultdict(list)
    offers = defaultdict(list)
    ranks, pressure = set(), set()
    counts = Counter()
    for line in (directory / "cache_events.jsonl").open("rb"):
        if not line.startswith(markers):
            continue
        e = json.loads(line)
        kind, rank = e["event"], e["rank"]
        counts[kind] += 1
        ranks.add(rank)
        if kind == "capabilities":
            continue
        if kind == "multi_allocator":
            if any(v > 0 for v in e["recovered"].values()):
                pressure.add(rank)
            continue
        if kind in ("capacity_eviction", "native_unlock"):
            for unit in e["victims"] if kind == "capacity_eviction" else [e["unit"]]:
                removals[tuple(unit), rank].append((e["at"], kind))
            continue
        rid = norm_rid(e["rid"])
        if kind == "publish_rejected":
            e["end"] = e["unit"][1]
        if kind == "multi_offer_blocks":
            if rid not in requests:
                counts["unpaired_offer"] += 1
                continue
            offers[requests[rid]["root"]].append((rid, tuple(e["unit"]), e["at"], e["tokens"][:e["end"]]))
        elif kind in MATCH or kind in ("extend", "publish") or rank == 0:
            events[rid][rank].append(e)

    records = {}
    totals = [0] * 8
    for rid, r in requests.items():
        decisions, times, rows = [], [], []
        for rank in RANKS:
            stream = events[rid][rank]
            chunks = [e for e in stream if e["event"] == "extend"]
            n = sum(e["rows"] for e in chunks)
            totals[rank] += n
            rows.append(n)
            if not chunks:
                decisions.append(None)
                continue
            match = next((e for e in reversed(stream) if e["event"] in MATCH and e["at"] <= chunks[0]["at"]), None)
            decisions.append(admission(match, chunks[0]))
            times.append(match["at"] if match else None)
        decision = decisions[0] if len(set(decisions)) == 1 else None
        rec = records[rid] = dict(rows_by_rank=rows, rows=sum(rows)/8, endpoint=None,
                                  started=r["started"], first=r["first"], ended=r["ended"],
                                  ttft_ms=r["ttft_ms"], tpot_ms=r["tpot_ms"], cached_tokens=r["cached_tokens"],
                                  chunks=[(e["at"], e["rows"]) for e in events[rid][0] if e["event"] == "extend"])
        rec["producer"] = [(e["event"], e["at"], e["end"]) for e in events[rid][0]
                           if e["event"] in PRODUCER]
        if decision is None:
            rec["rank_decisions"] = decisions
            continue
        source, end, unit = decision
        rec.update(source=source, endpoint=end, unit=unit, match_at=times[0],
                   excess_rows=rec["rows"] - (len(r["input_ids"]) - end))
        candidates = []
        for owner, key, at, tokens in offers[r["root"]]:
            size = key[1]
            if at >= times[0] or size >= len(r["input_ids"]) or tokens != r["input_ids"][:size]:
                continue
            live, published, lost = 0, 0, []
            published_at = None
            for rank in RANKS:
                pub = next((e for e in reversed(events[owner][rank]) if e["event"] == "publish"
                            and tuple(e["unit"]) == key and e["at"] <= times[rank]), None)
                if pub:
                    published += 1
                    if rank == 0:
                        published_at = pub["at"]
                    gone = {why for t, why in removals[key, rank] if pub["at"] <= t <= times[rank]}
                    if gone:
                        lost.extend(gone)
                    else:
                        live += 1
            candidates.append(dict(unit=key, offered_at=at, published=published, live=live, lost=Counter(lost),
                                   published_at=published_at, removals_rank0=removals[key, 0]))
        rec["candidates"] = candidates
        rec["supply"] = max((c["unit"][1] for c in candidates), default=0)
        rec["resident"] = max((c["unit"][1] for c in candidates if c["live"] == 8), default=0)
    summary = json.loads((directory / "summary.json").read_bytes())
    stats = dict(requests=len(requests), rows_by_rank=totals, recompute_rows=sum(totals)/8,
                 ranks=sorted(ranks), pressure_ranks=sorted(pressure),
                 mean_minus_archive=sum(totals)/8-summary["extend_rows"],
                 divergent_row_requests=[rid for rid, r in records.items() if len(set(r["rows_by_rank"])) > 1],
                 rank0_minus_archive=totals[0]-summary["extend_rows"], archive=summary,
                 unknown=sum(r["endpoint"] is None for r in records.values()), events=counts)
    return requests, records, stats


def cases(trace, cohort):
    for i, root in enumerate(trace["cohorts"][cohort]):
        known = {}
        fan = Counter(p for t in root["turns"] for p in t["parents"])
        for j, t in enumerate(root["turns"]):
            rid = f"m5-multi-{i}-{j}-consume"
            ids = t["ids"]
            parents = {}
            near = 0
            for key in t["parents"]:
                owner, tokens = known[key]
                overlap = min(common_prefix(tokens, ids), len(ids)-1)
                parents[owner] = overlap
                tail = len(tokens)//256*256
                if tail <= overlap:
                    near = max(near, tail)
            known[t["key"]] = rid, ids
            h = max(parents.values(), default=0)
            yield ids, dict(root=root["root"], rid=rid, turn_key=t["key"], input_len=len(ids),
                            output_budget=min(t["output"], 128), parents=parents, parent_prefix=h,
                            fork_child=any(fan[p] > 1 for p in t["parents"]),
                            wait_s=0 if t["boundary_cut"] else min(t["wait_s"], 60),
                            tail_target=len(ids)//256*256, near_grid=near, ideal_grid=h//256*256)


def losses(case, records, start, stop):
    """Partition only the lost interval. A later unlock does not prove eviction."""
    if start >= stop:
        return {}
    child = records[case["rid"]]
    intervals = []
    for c in child["candidates"]:
        if c["live"] == 8:
            intervals.append((c["unit"][1], "resident_not_used"))
        elif c["published"] == 8 and c["lost"]["capacity_eviction"]:
            intervals.append((c["unit"][1], "evicted"))
    for rid, limit in case["parents"].items():
        if rid not in records:
            continue
        for kind, at, end in records[rid]["producer"]:
            if at >= child["match_at"]:
                continue
            if kind in ("multi_publish_aborted", "publish_rejected") and end <= limit:
                intervals.append((end, "not_published"))
            if kind in ("checkpoint_skip", "publish_skip") and end <= limit:
                intervals.append((end, "not_captured"))
            if kind == "multi_finish_offer" and end > limit:
                intervals.append((limit, "endpoint_out_of_range"))
    result = Counter()
    priority = ("resident_not_used", "evicted", "not_published", "not_captured", "endpoint_out_of_range")
    intervals.sort(key=lambda item: priority.index(item[1]))
    for end, reason in intervals + [(stop, "unidentified")]:
        boundary = min(stop, end)
        if boundary > start:
            result[reason] += boundary-start
            start = boundary
    return result


def pair(case, records, left, right):
    a, b = case["arms"][left], case["arms"][right]
    if not a["aligned"] or not b["aligned"]:
        return {"gap": "request_or_input_mismatch"}
    if a["endpoint"] is None or b["endpoint"] is None:
        return {"gap": "missing_or_inconsistent_admission"}
    return dict(delta=b["endpoint"]-a["endpoint"], rows_saved=a["rows"]-b["rows"],
                losses=losses(case, records, b["endpoint"], a["endpoint"]),
                extra_rows=max(0, b["excess_rows"]), ttft_delta_ms=b["ttft_ms"]-a["ttft_ms"])


def summarize(rows):
    stats = Counter(requests=len(rows))
    tokens = Counter()
    for r in rows:
        if "gap" in r:
            stats[r["gap"]] += 1
            continue
        stats["paired"] += 1
        stats["gain_requests" if r["delta"] > 0 else "loss_requests" if r["delta"] < 0 else "equal_requests"] += 1
        stats["gain_tokens"] += max(0, r["delta"])
        stats["loss_tokens"] += max(0, -r["delta"])
        stats["net_rows_saved"] += r["rows_saved"]
        stats["excess_rows"] += r["extra_rows"]
        stats["excess_requests"] += int(r["extra_rows"] > 0)
        stats["unidentified_requests"] += int("unidentified" in r["losses"])
        tokens.update(r["losses"])
    return dict(stats, loss_tokens_by_evidence=tokens)


def p0a(root, out):
    base = root / "experiments/m5/results"
    inputs = base / "multisession-inputs"
    full, short = "windows-20261211-1215.json", "diagnostic-20261211-v1.json"
    sets = [
        ("full-h1", full, "holdout1", "20261211-160909-multi-16-holdout1", "ABCD"),
        ("full-h2", full, "holdout2", "20261211-160909-multi-16-holdout2", "ACD"),
        ("short-r8", short, "holdout1", "20261211-224809-short-multi-16-holdout1", "AB"),
        ("short-r12", short, "holdout1", "20261212-m5-short-r12-v1", "AB"),
    ]
    report = {"sets": {}, "excluded": ["full-h2/B"]}
    details = []
    for label, filename, cohort, prefix, names in sets:
        trace = json.loads((inputs / filename).read_bytes())
        rows = list(cases(trace, cohort))
        stats = {}
        records = {}
        for name in names:
            directory = base / f"{prefix}-{name}" / "data"
            requests, records[name], stats[name] = read_arm(directory)
            stats[name]["capacity"] = json.loads((directory / "m5_config.json").read_bytes())["capacity"]
            for ids, case in rows:
                rid = case["rid"]
                r = requests.get(rid)
                rec = records[name].get(rid, {})
                rec["aligned"] = bool(r and r["root"] == case["root"] and r["turn_key"] == case["turn_key"]
                                      and r["input_ids"] == ids and len(r["output_ids"]) == case["output_budget"])
                case.setdefault("arms", {})[name] = rec
        pairs = [p for p in ("AB", "AC", "CD") if p[1] in names]
        for _, case in rows:
            target = case["tail_target"]
            for rec in case["arms"].values():
                if rec["aligned"]:
                    rec["tail_events"] = [kind for kind, _, end in rec["producer"] if target and end == target]
            case["set"] = label
            case["pairs"] = {p: pair(case, records[p[1]], *p) for p in pairs}
            details.append(case)
        report["sets"][label] = dict(prefix=prefix, trace=filename, cohort=cohort, arms=stats,
            pairs={p: summarize([case["pairs"][p] for _, case in rows]) for p in pairs})
    profile = base / "20261208-m5-block-release-profile-v1/data/release_profile.json"
    report["release_profile"] = json.loads(profile.read_bytes())
    write_results(out, "p0a", report, "requests", details)
    return details


def median_rows(rows):
    return {name: round(median([row[index] for row in rows]), 1) for index, name in enumerate(
        ("batch_ms", "tool_to_generate_ms", "ttft_ms", "tool_end_to_first_ms"))}


def c1_timings(root):
    base = root / "experiments/agent_service/results/20261207-p2-agent-c1-reclaim-matrix-v1/data"
    rows = [json.loads(line) for line in (base / "events.jsonl").open(encoding="utf-8")]
    result = {}
    for arm in ("recompute", "resident", "on-demand", "ahead"):
        values = []
        for trial in (1, 2, 3):
            stem = f"p2-agent-{trial}-{arm}"
            req = [row for row in rows if row["event"] == "request" and row["rid"].startswith(stem + "-")]
            tools = [row for row in rows if row["event"] == "tool" and row["activity"].startswith(stem + "/")]
            values.append([
                1000 * (req[-1]["ended"] - req[0]["started"]),
                1000 * (req[1]["started"] - tools[0]["ended"]),
                req[1]["ttft_ms"],
                req[1]["tool_to_first_ms"],
            ])
        result[arm] = dict(medians=median_rows(values), trials=values)
    pieces = defaultdict(dict)
    for path in base.glob("rank-*.jsonl"):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["event"] == "host_restore":
                unit = row["object_id"].rsplit("/", 1)[0]
                pieces[unit, row["rank"]]["dma"] = row["dma_ms"]
                pieces[unit, row["rank"]]["at"] = row["at"]
            if row["event"] == "stage_ready":
                pieces[row["unit"], row["rank"]]["stage"] = row["ms"]
                pieces[row["unit"], row["rank"]]["post"] = (row["at"] - pieces[row["unit"], row["rank"]]["at"]) * 1000
    host = {}
    for name in ("dma", "stage", "post"):
        values = [max(pieces[f"p2-agent-{trial}-{arm}/tool-{tool}", rank][name] for rank in range(8))
                  for trial in (1, 2, 3) for arm in ("on-demand", "ahead") for tool in (1, 2)]
        host[name] = {"p50_ms": round(median(values), 2), "min_ms": round(min(values), 2),
                      "max_ms": round(max(values), 2)}
    return {"service": result, "host": host}


def b1_events(root):
    base = root / "experiments/agent_service/results"
    summary = {}
    for arm in ("apec-v2", "pec-v2"):
        path = base / f"20261207-p2-agent-b1-{arm}/data/events.jsonl"
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        summary[arm] = {
            "event_counts": dict(sorted(Counter(row["event"] for row in rows).items())),
            "tool_ms": [round(row["ms"], 1) for row in rows if row["event"] == "tool"],
            "compaction_blocked_ms": [round(row["blocked_ms"], 1) for row in rows
                                      if row["event"] == "compaction" and row.get("committed")],
        }
    path = base / "20261207-p2-agent-b1-provenance-35b-v1/data"
    rows = [json.loads(line) for line in (path / "events.jsonl").open(encoding="utf-8")]
    counts = Counter(row["event"] for row in rows)
    results = json.loads((path / "summary.json").read_bytes())
    return {
        "arms": summary,
        "provenance": {
            "event_counts": dict(sorted(counts.items())),
            "source_replaces": counts["source_replace"],
            "pending_invalidated": counts["pending_invalidated"],
            "summary_invalidated": counts["summary_invalidated"],
            "stale_summary": sum(int(row["stale_summary"]) for row in results),
            "answer_pass": sum(int(row["answer_pass"]) for row in results),
            "versions": [r for r in rows if r["event"] in
                         {"source_replace", "pending_invalidated", "summary_invalidated"}],
            "sessions": [{k: r[k] for k in ("session", "order", "arm", "stale_summary", "answer_pass", "cache_pass") if k in r}
                         for r in results],
        },
    }


def opportunities(rows, fit):
    def cost(end):
        return fit["linear_ms_per_token"]*end + fit["quadratic_ms_per_token2"]*end**2

    groups = defaultdict(list)
    for row in rows:
        for p in row["pairs"]:
            if p[0] == "A":
                groups[row["set"], row["root"], p].append(row)
    for (label, root, p), group in groups.items():
        totals = Counter(paired=0)
        for r in group:
            if "gap" in r["pairs"][p]:
                continue
            a, b = r["arms"]["A"], r["arms"][p[1]]
            totals["tail_captures"] += int("unit_capture" in b["tail_events"])
            totals["tail_publications"] += int("publish" in b["tail_events"])
            totals.update(dict(paired=1, wait_s=r["wait_s"], input_tokens=r["input_len"],
                               fast_requests=int(r["parent_prefix"] >= 256 and r["wait_s"] <= 5),
                               parent_prefix=r["parent_prefix"], native=a["endpoint"], used=b["endpoint"],
                               rows_saved=a["rows"]-b["rows"]))
            for key, end in (("ideal_grid", r["ideal_grid"]), ("near_grid", r["near_grid"]),
                             ("offered", b["supply"]), ("resident", b["resident"])):
                totals[key+"_tokens"] += end
                totals[key+"_potential_ms"] += max(0, cost(end)-cost(a["endpoint"]))
        if totals["paired"] == len(group):
            for name in p:
                arm = [r["arms"][name] for r in group]
                totals[name+"_root_ms"] = 1000*(max(r["ended"] for r in arm)-min(r["started"] for r in arm))
        yield dict(set=label, root=root, pair=p, requests=len(group), **totals)


def write_results(out, prefix, report, table, rows):
    with (out / f"{prefix}-{table}.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / f"{prefix}-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def p0b(root, out, rows):
    fit = json.loads((root / "experiments/m5/results/multisession-inputs/cost.json").read_bytes())
    table = list(opportunities(rows, fit))
    report = dict(cost_fit=fit, per_root=table, c1=c1_timings(root), b1=b1_events(root),
                  notes=["Potential ms compares independent choices to A, never summed as wall time.",
                         "Offered includes rejected units. Resident is observed eight-rank supply at match, "
                         "not an optimal counterfactual or proof of successful acquisition."])
    write_results(out, "p0b", report, "opportunity", table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = p0a(args.root, args.out)
    p0b(args.root, args.out, rows)


if __name__ == "__main__":
    main()
