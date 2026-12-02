"""Supervise the NIC-only scrambling matrix and write progress and final reports."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import os
import traceback

from nicsec.__main__ import _atomic_json
from nicsec.nic_study import progress, report
from tools.run_jpeg_bitrate_study import run


def supervise(plan, output, jobs_per_gpu):
    plan, output = plan.resolve(), output.resolve()
    state = output / "supervisor.json"
    started = datetime.now(timezone.utc).isoformat()
    base = {"pid": os.getpid(), "started_at": started, "plan": str(plan),
            "jobs_per_gpu": jobs_per_gpu, "attack": "patch-scramble"}
    _atomic_json(state, {**base, "status": "running"})
    try:
        cache = {}
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run, plan.parent, output, jobs_per_gpu, "execution", ("patch-scramble",))
            while True:
                snapshot = progress(plan, output / "masking", cache)
                _atomic_json(output / "progress.json", {"updated_at": datetime.now(timezone.utc).isoformat(), **snapshot})
                print(f"Completed {snapshot['completed']}/{snapshot['planned']}; failed {snapshot['failed']}", flush=True)
                if future.done():
                    result = future.result()
                    break
                # Waiting on the running task permits immediate completion and a periodic progress record.
                try:
                    future.result(timeout=60)
                except TimeoutError:
                    continue
        if result:
            raise RuntimeError(f"the matrix runner exited with code {result}; inspect batch logs")
        result = report(plan, output / "masking", output / "comparison")
        _atomic_json(state, {**base, "status": "complete", "ended_at": datetime.now(timezone.utc).isoformat(),
                             "nic_trials": result["nic_trials"], "jpeg_trials": result["jpeg_trials"],
                             "report": str(output / "comparison/REPORT.md")})
        return 0
    except Exception as exc:
        _atomic_json(state, {**base, "status": "failed", "ended_at": datetime.now(timezone.utc).isoformat(),
                             "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs-per-gpu", type=int, default=4)
    args = parser.parse_args()
    raise SystemExit(supervise(args.plan, args.output, args.jobs_per_gpu))
