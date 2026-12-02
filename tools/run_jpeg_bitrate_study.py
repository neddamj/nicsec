"""Run the frozen study through the existing CLI, with one batch per GPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

from nicsec.bitrate import file_sha256, snapshot_source, write_json
from nicsec.__main__ import PATH_FIELDS


def run(calibration, output, jobs_per_gpu=1, execution_name="execution", attacks=("patch-scramble", "patch-swap")):
    calibration, output = calibration.resolve(), output.resolve()
    study = json.loads((calibration / "study.json").read_text())
    root = Path(__file__).resolve().parents[1]
    for name, digest in study["source"]["files"].items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"source changed after calibration: {name}")
    if jobs_per_gpu < 1 or Path(execution_name).name != execution_name:
        raise ValueError("jobs_per_gpu must be positive and execution_name must be a filename")
    if not attacks or not set(attacks) <= {"patch-scramble", "patch-swap"}:
        raise ValueError("attacks must select patch-scramble or patch-swap")
    attack_labels = [(attack, label) for attack, label in (("patch-scramble", "masking"), ("patch-swap", "swapping"))
                     if attack in attacks]
    execution = output / execution_name
    execution.mkdir(parents=True, exist_ok=False)
    write_json(execution / "source.json", snapshot_source(execution))
    write_json(execution / "runtime_settings.json", study["runtime_settings"])
    env = dict(os.environ)
    env["NICSEC_TORCH_THREADS"] = str(study["runtime_settings"]["torch_threads"])
    env["NICSEC_TORCH_INTEROP_THREADS"] = str(study["runtime_settings"]["torch_interop_threads"])
    devices = sorted({e["config"]["device"] for e in study["experiments"]})
    retained = set()
    for _, label in attack_labels:
        for path in (output / label).rglob("result.json"):
            result = json.loads(path.read_text())
            if result["experiment_name"] in retained:
                raise ValueError(f"duplicate saved result: {result['experiment_name']}")
            retained.add(result["experiment_name"])
    write_json(execution / "retained_results.json", sorted(retained))

    def run_device(device, slot):
        statuses = []
        suffix = f"{device.replace(':', '')}_{execution_name}_slot{slot}"
        for attack, label in attack_labels:
            case_ids = list(dict.fromkeys(e["case_id"] for e in study["experiments"]
                                         if e["attack"] == attack and e["config"]["device"] == device))
            selected_cases = set(case_ids[slot::jobs_per_gpu])
            names = [e["experiment_name"] for e in study["experiments"]
                     if e["attack"] == attack and e["config"]["device"] == device
                     and e["case_id"] in selected_cases and e["experiment_name"] not in retained]
            if not names:
                continue
            config = json.loads((calibration / f"{attack}.json").read_text())
            selected_names = set(names)
            config["experiments"] = [e for e in config["experiments"] if e["name"] in selected_names]
            # Keep path resolution unchanged when the batch config moves into the execution directory.
            for item in config["experiments"]:
                for field in PATH_FIELDS & item.keys():
                    if item[field] is not None:
                        item[field] = str((calibration / item[field]).resolve())
            config_path = execution / f"{label}-{suffix}-config.json"
            write_json(config_path, config)
            args = [sys.executable, "-m", "nicsec", "run", attack,
                    "--config", str(config_path), "--only", ",".join(names),
                    "--output", str(output / label / suffix), "--require-reproducible"]
            with (execution / f"{label}-{suffix}-dry-run.log").open("x") as log:
                subprocess.run([*args, "--dry-run"], cwd=root, env=env, stdout=log, stderr=log, check=True)
            print(f"Starting {len(names)} {label} runs on {device}", flush=True)
            with (execution / f"{label}-{suffix}.log").open("x") as log:
                completed = subprocess.run(args, cwd=root, env=env, stdout=log, stderr=log, check=False)
            status = {"attack": attack, "device": device, "slot": slot,
                      "expected_runs": len(names), "returncode": completed.returncode}
            statuses.append(status)
            write_json(execution / f"{label}-{suffix}-status.json", status)
            print(f"Finished {label} on {device}: exit {completed.returncode}", flush=True)
        return statuses

    statuses = []
    with ThreadPoolExecutor(max_workers=len(devices) * jobs_per_gpu) as pool:
        for future in as_completed([pool.submit(run_device, device, slot)
                                   for device in devices for slot in range(jobs_per_gpu)]):
            statuses.extend(future.result())
    write_json(execution / "status.json", statuses)
    return int(any(s["returncode"] for s in statuses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--execution-name", default="execution")
    parser.add_argument("--attack", choices=("patch-scramble", "patch-swap"))
    args = parser.parse_args()
    attacks = (args.attack,) if args.attack else ("patch-scramble", "patch-swap")
    sys.exit(run(args.calibration, args.output, args.jobs_per_gpu, args.execution_name, attacks))
