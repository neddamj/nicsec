"""Prepare a balanced JAHP/Attn queue and run it with a 24-hour GPU deadline."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from nicsec.__main__ import validate_config
from nicsec.bitrate import file_sha256, load_case, snapshot_source, write_json
from nicsec.bitrate_report import verify_result
from nicsec.nic_study import collect_records, LEVELS
from tools.shared_nic_asr import report


def pending_schedule(cases, retained_names):
    """Cycle qualities within each frozen case; split each model across two GPUs."""
    counters = {"jahp": 0, "attn": 0}
    schedule = []
    for case in cases:
        for quality in LEVELS:
            for model in counters:
                name = f"{model}_q{quality}_{case['id']}"
                if name in retained_names:
                    continue
                device = (0 if model == "jahp" else 2) + counters[model] % 2
                schedule.append((name, f"cuda:{device}"))
                counters[model] += 1
    return schedule


def prepare(parent_plan, limited_plan, output):
    parent_plan, limited_plan, output = parent_plan.resolve(), limited_plan.resolve(), output.resolve()
    parent = json.loads(parent_plan.read_text())
    limited = json.loads(limited_plan.read_text())
    root = Path(__file__).resolve().parents[1]
    for name in ("nicsec/patch_scramble.py", "nicsec/compressor.py", "nicsec/models.py", "nicsec/load_compression_models.py"):
        if file_sha256(root / name) != limited["source"]["files"][name]:
            raise ValueError(f"attack/model implementation changed: {name}")
    cases = [c for c in parent["cases"] if c["dataset"] == "celeba"]
    if len(cases) != 50 or len({c["id"] for c in cases}) != 50:
        raise ValueError("expected the 50 distinct frozen CelebA cases")
    by_case = {c["id"]: c for c in cases}
    templates = {e["case_id"]: e for e in parent["experiments"] if e["model_key"] == "fp_gdn"}
    models = {k: copy.deepcopy(limited["models"][k]) for k in ("jahp", "attn")}
    for model in models.values():
        model.pop("device", None)
    for key in models:
        for checkpoint in limited["checkpoints"][key].values():
            if file_sha256(checkpoint["path"]) != checkpoint["sha256"]:
                raise ValueError("checkpoint hash changed")
    entries = {}
    for case in cases:
        load_case(parent_plan.parent / "cases" / f"{case['id']}.json")
        for quality, level in LEVELS.items():
            for key, model in models.items():
                checkpoint = limited["checkpoints"][key][str(quality)]
                entry = copy.deepcopy(templates[case["id"]])
                name = f"{key}_q{quality}_{case['id']}"
                entry.update(experiment_name=name, model_key=key, model_label=model["label"],
                             group=f"nic_{key}_celeba", level=level, selection={"qf": quality})
                entry["config"].update(name=name, model_id=model["model_id"], quality_factor=quality,
                                       num_steps=20000, checkpoint_path=checkpoint["path"],
                                       checkpoint_sha256=checkpoint["sha256"])
                entries[name] = entry
    retained = []
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    for path in (limited_plan.parent.parent / "masking").rglob("result.json"):
        name = path.parent.name
        if name not in entries:
            continue
        result = json.loads(path.read_text())
        manifest = json.loads((path.parent / "manifest.json").read_text())
        if result["status"] != "success":
            raise ValueError(f"cannot retain failed run: {path}")
        entry = entries[name]
        entry["config"]["device"] = manifest["config"]["device"]
        verify_result(entry, by_case[entry["case_id"]], result, manifest)
        target = output.parent / "masking/retained/runs" / name
        target.mkdir(parents=True)
        for filename in ("result.json", "manifest.json"):
            shutil.copy2(path.parent / filename, target / filename)
        retained.append({"experiment_name": name, "source": str(path), "sha256": file_sha256(path)})
    if len(retained) != 12:
        raise ValueError("expected 12 verified completed JAHP/Attn trials")
    names = {r["experiment_name"] for r in retained}
    schedule = pending_schedule(cases, names)
    experiments = [entries[r["experiment_name"]] for r in retained]
    for name, device in schedule:
        entries[name]["config"]["device"] = device
        experiments.append(entries[name])
    config = {"continue_on_error": True, "experiments": [e["config"] for e in experiments]}
    validate_config(config, attack="patch-scramble", check_device=False, check_paths=False, require_reproducible=True)
    write_json(output / "patch-scramble.json", config)
    for case in cases:
        write_json(output / "cases" / f"{case['id']}.json", case)
    for name in ("jpeg-comparison.json", "jpeg-asr.json", "thresholds.json"):
        shutil.copy2(parent_plan.parent / name, output / name)
    study = {**parent, "cases": cases, "models": models,
             "checkpoints": {k: limited["checkpoints"][k] for k in models}, "experiments": experiments,
             "inputs": {name: file_sha256(output / name) for name in
                        ("jpeg-comparison.json", "jpeg-asr.json", "thresholds.json")},
             "duration_seconds": 86400, "matched_case_ids": sorted(by_case),
             "limitations": [
                 "JAHP/Attn extension authorized October 28, 2026: up to 24 hours from launch.",
                 "JAHP uses GPUs 0/1; Attn uses GPUs 2/3. One worker per GPU. All trials retain 20000 steps and early stopping.",
                 "Queue: 50 frozen CelebA cases at QF1/3/6 per model; 12 existing trials retained, 288 pending.",
                 "Pending work cycles QF1/3/6 within frozen case order, without using outcomes for selection.",
                 "The queue is larger than the time budget. Incomplete observations remain unavailable.",
                 "The shared four-NIC report uses one fixed grid-optimal rule. Separate study sweeps are secondary.",
                 "Time-limited observed-case rates and Wilson intervals are descriptive, not confirmatory inference.",
             ]}
    study.pop("statistics", None)
    study.pop("deadline_unix", None)
    collect_records(study, output.parent / "masking")
    write_json(output / "retained.json", retained)
    study["source"] = snapshot_source(output)
    write_json(output / "study.json", study)
    return study


def run(plan, reference_plan, output):
    plan, output = plan.resolve(), output.resolve()
    study = json.loads(plan.read_text())
    if "deadline_unix" in study:
        raise ValueError("this extension has already been launched")
    started = time.time()
    study["deadline_unix"] = started + study["duration_seconds"]
    write_json(plan, study)
    write_json(output / "launch-time.json", {"started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
                                            "deadline_unix": study["deadline_unix"]})
    root = Path(__file__).resolve().parents[1]
    # The existing independent guard kills its private worker group at the deadline.
    with (output / "deadline-guard.log").open("x") as log:
        code = subprocess.call([sys.executable, str(root / "tools/run_limited_nic_study.py"),
                                "--plan", str(plan), "--output", str(output)],
                               cwd=root, stdout=log, stderr=subprocess.STDOUT)
    report([reference_plan, plan], output / "shared-asr-final")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--parent-plan", type=Path, required=True)
    prep.add_argument("--limited-plan", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    launch = sub.add_parser("run")
    launch.add_argument("--plan", type=Path, required=True)
    launch.add_argument("--reference-plan", type=Path, required=True)
    launch.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        study = prepare(args.parent_plan, args.limited_plan, args.output)
        print(json.dumps({"planned": len(study["experiments"])}))
    else:
        raise SystemExit(run(args.plan, args.reference_plan, args.output))
