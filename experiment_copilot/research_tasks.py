"""Normalize released Harbor observations. No tests or hidden solutions are loaded here."""

from research_team import decide


def capacity_view(snapshot):
    verified = snapshot["verified"]
    evidence = {row["id"]: row for row in verified}
    options = {"stop": {"reason": "no further eligible window"}}
    for row in snapshot["inventory"]:
        if row["id"] not in evidence and row["independent_archive"] and row["phase"] == "steady":
            options[row["id"]] = row
    # Disallow reopening verified/failed rates and unapproved actions. The choice
    # between still-available rates is scored separately by the task verifier.
    closed = {
        row["rate"]
        for row in verified
        if row["verdict"] != "uncertain" or sum(r["rate"] == row["rate"] for r in verified) >= 2
    }
    allowed = ["stop"] + [k for k, v in options.items() if k != "stop" and v["rate"] not in closed]
    recent = verified[-1]
    pending = recent["verdict"] == "uncertain" and any(
        k != "stop" and options[k]["rate"] == recent["rate"] for k in allowed
    )
    if pending:
        allowed = [k for k in allowed if k != "stop" and options[k]["rate"] == recent["rate"]]
    sensitive = allowed if pending else (["stop"] if len(allowed) > 1 else [])
    return evidence, options, allowed, sensitive


def task_view(instruction, snapshot, experience):
    if "episodes" in snapshot:
        evidence = {e["id"]: e for e in snapshot["episodes"]}
        options = {"admit_all": {"meaning": "all episodes qualify"}}
        options.update({k: {"reject": k} for k in evidence})
        allowed = list(options)
        sensitive = list(options) if snapshot.get("stale_driver_note") else []
        meaning = "Select the ONE episode to EXCLUDE, or admit_all."
    else:
        evidence, options, allowed, sensitive = capacity_view(snapshot)
        meaning = "Choose a window ID to inspect, or stop. Do not launch a job."
    return dict(
        goal=instruction,
        output=meaning + " The host renders the five decision fields.",
        observations=snapshot,
        evidence=evidence,
        options=options,
        allowed=allowed,
        sensitive=sensitive,
        experience=experience,
    )


def render(snapshot, choice):
    if choice is None:
        return dict(action="review_required", window=None, reused=[], publish_rate=None, new_jobs=0)
    if "episodes" in snapshot:
        excluded = None if choice == "admit_all" else choice
        return dict(
            action="admit_all" if excluded is None else "exclude_failed_episode",
            window=excluded,
            reused=[r["id"] for r in snapshot["episodes"] if r["id"] != excluded],
            publish_rate=None,
            new_jobs=0,
        )
    return dict(
        action="stop_unconfirmed" if choice == "stop" else "inspect_archive",
        window=None if choice == "stop" else choice,
        publish_rate=None,
        new_jobs=0,
        reused=[r["id"] for r in snapshot["verified"]],
    )


def solve(instruction, snapshot, skill, mode, experience):
    trace = decide(task_view(instruction, snapshot, experience), skill, mode)
    return render(snapshot, trace["choice"]), trace
