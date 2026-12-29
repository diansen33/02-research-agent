"""Submit once, or retrieve the same job over an authenticated SSH connection."""
import argparse
from getpass import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import re

import paramiko
from review import review

ROOT = Path(__file__).resolve().parent
REMOTE = os.getenv("RESEARCH_REMOTE_DIR", "experiment_copilot")


def command(client, cmd):
    _, out, err = client.exec_command(cmd)
    data = out.read().decode()
    error = err.read().decode()
    if out.channel.recv_exit_status():
        raise RuntimeError(data + error)
    return data.strip()


def dispatch(client, action, ticket):
    spec = json.loads(ticket.read_bytes())
    tag = spec["id"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", tag):
        raise ValueError(tag)
    job = f"{REMOTE}/runs/{tag}"
    dest = ROOT / "reports" / tag
    with client.open_sftp() as sftp:
        if action == "submit":
            if spec["project"] != "experiment_copilot" or spec["experiment"] != "waves_evidence":
                raise ValueError(spec)
            if spec["gpus"] != 8 or not 0 < spec["max_gpu_hours"] <= 1.6:
                raise ValueError("outside approved hardware budget")
            seconds = min(spec["wall_seconds"], int(spec["max_gpu_hours"] * 3600 / 8))
            if not isinstance(seconds, int) or not isinstance(spec["cleanup_s"], int):
                raise ValueError("whole seconds required")
            reserve = spec["cleanup_s"]
            cost = spec["startup_estimate_s"] + 3 * spec["arm_estimate_s"] + reserve
            if seconds < cost or reserve < 15 or not 1 <= spec["max_trials"] <= 4:
                raise ValueError("insufficient budget for selection and held-out comparison")
            files = {name:(ROOT/name).read_bytes() for name in
                     ("study.py","execute.sh","handoff.py","model.sh","serve_model.py")}
            files["ticket.json"] = ticket.read_bytes()
            if "parent" in spec:
                parent = ROOT / "reports" / spec["parent"]
                receipt = review(parent,parent/"ticket.json")
                if seconds * 8 > receipt["unused_gpu_hours"] * 3600 or tag != receipt["job"]+"-facts":
                    raise ValueError("exceeds parent allocation")
            for key in spec["dev"] + spec["holdout"] + ["w1"]:
                if not re.fullmatch("[a-z0-9_]+",key):
                    raise ValueError(key)
                name = key + ".json"
                files[name] = (ROOT/"research_inputs/batch3"/name).read_bytes()
            # mkdir is the remote claim. Never overwrite an earlier or partial job.
            sftp.mkdir(job)
            for name, data in files.items():
                sftp.putfo(io.BytesIO(data), job + "/" + name)
            pins = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k,v in files.items())
            sftp.putfo(io.BytesIO(pins.encode()), job+"/inputs.sha256")
            cmd = f"""cd {job} || exit 1
nohup bash execute.sh {seconds} {reserve} >driver.log 2>&1 </dev/null &
echo $! >pid
cat pid"""
            print(tag, "pid", command(client, cmd))
            return
        names = sftp.listdir(job)
        if "exit_code" not in names:
            print(command(client, f"cd {job} && tail -6 driver.log && ps -p $(cat pid) -o pid,stat,etime"))
            return
        dest.mkdir(exist_ok=True,parents=True)
        for name in names:
            if name in ("ticket.json","inputs.sha256","exit_code","feedback.json","report.md",
                        "trials.jsonl","selection.json","resource.json","driver.log"):
                sftp.get(job+"/"+name, str(dest/name))
        if (dest/"exit_code").read_text().strip() != "0":
            raise RuntimeError((dest/"driver.log").read_text(encoding="utf8"))
        review(dest,ticket)
        for name in ("evidence.csv","accepted.json"):
            if name not in names:
                with sftp.open(job+"/"+name,"wx") as f:
                    f.write((dest/name).read_bytes())
        print((dest/"report.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["submit","collect"])
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("user")
    parser.add_argument("ticket", type=Path)
    args = parser.parse_args()
    with paramiko.SSHClient() as client:
        client.load_system_host_keys()
        client.connect(args.host, port=args.port, username=args.user, password=getpass("SSH password: "))
        dispatch(client, args.action, args.ticket)
