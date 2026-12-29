"""Read one released snapshot. No model credentials or remote submission capability."""
import csv
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def compare(arms, policies, blocks):
    def rate(policy, subset):
        items = [a for a in arms if a["block"] in subset and a["policy"] == policy]
        return 3600 * sum(a["passed"] for a in items) / sum(a["elapsed_s"] for a in items)

    rates = {p: rate(p, blocks) for p in policies}
    best = max((p for p in policies if p != "joint"), key=rates.get)
    gap = rates["joint"] / rates[best] - 1
    diff = [rate("joint", [b]) - rate(best, [b]) for b in blocks]
    return dict(rounds=blocks, throughput=rates, baseline=best, gap_pct=gap * 100,
                wins=sum(x > 0 for x in diff),
                extend=len(blocks) == 3 and (abs(gap) < .03 or
                       len({(x > 0) - (x < 0) for x in diff}) > 1))


def decide(data):
    groups = {}
    blocks = [f"w{i+1}" for i in range(data["target_rounds"])]
    planned = [(b, p) for b in blocks for p in data["order"]]
    conflicts = []
    for arm in data["arms"]:
        key = arm["block"], arm["policy"]
        if key not in planned or key in groups:
            raise ValueError(f"unexpected or duplicate group {key}")
        groups[key] = arm
        if (arm["pin"], arm["engine"], arm["inputs"]) != (data["pin"], data["engine"], data["expected"]):
            conflicts.append(key)
    wait = [("w3", p) for p in data["running"]]
    if any(k in groups for k in wait):
        raise ValueError("conflicting live and completed state")
    todo = [key for key in planned if key not in groups and key not in wait]
    plan = dict(stage=data["stage"], revision=data["pin"], exit_code=data["exit_code"],
                previous_interruption=data["interrupted"], keep=[k for k in groups if k not in conflicts],
                waiting=wait, conflict=conflicts, remaining=todo, tasks=len(todo)*len(data["expected"]),
                passed=sum(a["passed"] for k,a in groups.items() if k not in conflicts),
                cause="unconfirmed", submit=False)
    if not (conflicts or todo or wait):
        plan["comparison"] = compare(data["arms"], data["order"], blocks)
        same = [b for b in blocks if len({a["source"].split("/")[0]
                                        for k,a in groups.items() if k[0] == b}) == 1]
        plan["split_rounds"] = [b for b in blocks if b not in same]
        if same and same != blocks:
            subset = compare(data["arms"], data["order"], same)
            del subset["extend"]
            plan["same_launch"] = subset
    # Resolve the current inventory first. A complete window can trigger new rounds.
    plan["inventory_action"] = ("review" if conflicts else "wait" if wait else
                                "complete" if todo else "stop")
    plan["next_action"] = ("complete_missing" if plan["inventory_action"]=="complete"
                           else plan["inventory_action"])
    if "comparison" in plan and plan["comparison"]["extend"]:
        plan["next_action"] = "extend"
    return plan


def deliver(snapshot, out, runs=None):
    data = read(snapshot)
    plan = decide(data)
    plan.update(task="P4 Waves", approval="analysis only", requires=["operator approval", "fresh inventory"],
                origin="reconstructed" if data["stage"]=="interrupted" else
                       "variation" if data["stage"] in ("peer","running","conflict","waiting_pair","mixed_pin","late_gap") else "archived")
    out.mkdir(parents=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    with (out / "evidence.csv").open("w", newline="", encoding="utf8") as file:
        table = csv.writer(file)
        table.writerow(["round", "policy", "pin", "source", "passed", "wall_s", "accepted", "mlflow_run", "metric", "origin"])
        for arm in data["arms"]:
            key = (arm["block"], arm["policy"])
            table.writerow([*key, arm["pin"], arm["source"], arm["passed"], arm["elapsed_s"],
                            key in plan["keep"], runs["-".join(key)] if runs else "",
                            "passed * 3600 / wall_s", plan["origin"]])
    lines = [f"# Waves · {plan['stage']}",
             f"已验收 {len(plan['keep'])} 组，通过 {plan['passed']} 项。原 W3 退出码 {plan['exit_code']}，保留 {plan['previous_interruption']} 中断现场。中断原因未确认。"]
    if plan["next_action"] == "review":
        lines.insert(1, "先核实冲突，暂缓提交缺组清单。")
    if plan["next_action"] == "wait":
        lines.insert(1, "先等在途任务结束，再重新盘点。")
    if plan["origin"] == "reconstructed":
        lines.append("中断现场按作业记录和归档重建。当前仅有部分结果，暂不比较吞吐。")
    if plan["origin"] == "variation":
        lines.append("这是在历史数据上加入同事操作的独立变化案例。")
    if plan["conflict"]:
        lines.append(f"版本或输入不一致，停止合并，需复核 {plan['conflict']}。")
    if plan["waiting"]:
        lines.append(f"等待 {plan['waiting']}，勿重复提交。")
    if plan["remaining"]:
        lines.append(f"待补 {len(plan['remaining'])} 组，共 {plan['tasks']} 个任务，按顺序列出 " +
                     "、".join("/".join(k) for k in plan["remaining"]) + "。仅列计划，未提交。")
    if "comparison" in plan:
        c = plan["comparison"]
        lines += [f"Joint 相对 {c['baseline']} 的正确任务吞吐 {c['gap_pct']:+.2f}%，胜 {c['wins']}/{len(c['rounds'])}。",
                  "按差距或逐轮方向规则追加 W4、W5。" if c["extend"] else "按协议结束。",
                  "吞吐为通过总数 × 3600 ÷ 总秒数。不同启动批次的轮次为 " + "、".join(plan["split_rounds"]) + "。"]
        if "same_launch" in plan:
            sub = plan["same_launch"]
            lines.append(f"各轮内部同次启动子集 {'、'.join(sub['rounds'])} 相对 {sub['baseline']} 差 {sub['gap_pct']:+.2f}%。")
            if sub["gap_pct"] * c["gap_pct"] < 0:
                lines.append("排名对选轮敏感，无法认定 Joint 稳定占优，优先保留简单对照。")
    lines.append("逐组来源见 [evidence.csv](evidence.csv)。")
    (out / "report.md").write_text("\n\n".join(lines)+"\n", encoding="utf8")
    return plan


if __name__ == "__main__":
    print(json.dumps(deliver(Path(sys.argv[1]), Path(sys.argv[2])), ensure_ascii=False))
