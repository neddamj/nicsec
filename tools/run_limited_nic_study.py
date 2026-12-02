"""Run the reduced NIC study with a separate hard-deadline process guard."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from nicsec.__main__ import _atomic_json
from nicsec.nic_study import collect_records, progress


def kill_workers(process):
    """Kill the private worker group, including subprocesses below the supervisor."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run(plan, output):
    plan, output = plan.resolve(), output.resolve()
    study = json.loads(plan.read_text())
    remaining = study["deadline_unix"] - time.time()
    if remaining <= 0:
        raise ValueError("the study deadline has already passed")
    root = Path(__file__).resolve().parents[1]
    state = {"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(),
             "deadline_unix": study["deadline_unix"], "plan": str(plan), "status": "running"}
    state_path = output / "deadline-guard.json"
    with (output / "supervisor.log").open("x") as log:
        process = subprocess.Popen(
            [sys.executable, str(root / "tools/run_nic_scramble_study.py"), "--plan", str(plan),
             "--output", str(output), "--jobs-per-gpu", "1"],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state["supervisor_pid"] = process.pid
        _atomic_json(state_path, state)
        try:
            try:
                code = process.wait(timeout=max(0, study["deadline_unix"] - time.time()))
            except subprocess.TimeoutExpired:
                # This guard does not depend on progress parsing or a GPU worker's responsiveness.
                kill_workers(process)
                state["status"] = "deadline_reached"
                state["returncode"] = process.returncode
                _atomic_json(output / "supervisor.json", {**state, "pid": process.pid})
                snapshot = progress(plan, output / "masking")
                _atomic_json(output / "progress.json", {"updated_at": datetime.now(timezone.utc).isoformat(), **snapshot})
                _atomic_json(output / "partial-records.json", {
                    "status": "deadline_reached", "planned": snapshot["planned"],
                    "records": collect_records(study, output / "masking"),
                    "note": "Missing cases have no measured equality rate or ASR. Do not discard them from the denominator.",
                })
                (output / "DEADLINE.md").write_text(
                    f"The hard deadline stopped all workers. Completed {snapshot['completed']}/{snapshot['planned']} trials.\n\n"
                    "Results and missing-case statuses are in partial-records.json. A final complete-matrix ASR is unavailable.\n"
                )
                return 0
            state.update(status="complete" if code == 0 else "failed", returncode=code)
            return code
        finally:
            if process.poll() is None:
                kill_workers(process)
                state["status"] = "stopped"
            state["ended_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # Ensure an explicit user stop also cleans up the separately supervised worker group.
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    return run(args.plan, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
