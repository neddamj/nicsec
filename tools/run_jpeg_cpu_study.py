"""Run the frozen CelebA JPEG QF1/2/11 study on CPU and report shared-rule ASR."""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from nicsec.__main__ import _atomic_json, validate_config
from nicsec.bitrate import file_sha256, load_case, snapshot_source, write_json
from nicsec.bitrate_report import MASKING_METRICS, distribution, verify_result
from tools.run_limited_nic_study import kill_workers
from tools.shared_nic_asr import summarize


def prepare(parent_plan, reference, output, deadline):
    parent_plan, reference, output = parent_plan.resolve(), reference.resolve(), output.resolve()
    parent = json.loads(parent_plan.read_text())
    cases = [c for c in parent["cases"] if c["attack"] == "patch-scramble" and c["dataset"] == "celeba"]
    if len(cases) != 50 or len({c["id"] for c in cases}) != 50:
        raise ValueError("expected 50 frozen CelebA cases")
    refs = json.loads(reference.read_text())
    targets = {qf: statistics.mean(x["original_bpp"] for x in refs["records"]
                                  if x["model_label"] == "FP-GDN" and x["qf"] == qf)
               for qf in (1, 3, 6)}
    templates = {e["case_id"]: e for e in parent["experiments"] if e["level"] == "low"}
    root = Path(__file__).resolve().parents[1]
    attack_reference = refs["inputs"][0]
    if file_sha256(attack_reference["path"]) != attack_reference["sha256"]:
        raise ValueError("NIC attack reference plan changed")
    for name, digest in parent["source"]["files"].items():
        if name.startswith("nicsec/diffjpeg/") and file_sha256(root / name) != digest:
            raise ValueError(f"JPEG codec source changed: {name}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    experiments = []
    for case in cases:
        load_case(parent_plan.parent / "cases" / f"{case['id']}.json")
        write_json(output / "cases" / f"{case['id']}.json", case)
        for qf, nic_qf, level in ((1, 1, "low"), (2, 3, "medium"), (11, 6, "high")):
            entry = copy.deepcopy(templates[case["id"]])
            name = f"{case['id']}_{level}_q{qf}_cpu"
            entry.update(experiment_name=name, level=level,
                         selection={"qf": qf, "target_bpp": targets[nic_qf], "target_model": "FP-GDN",
                                    "target_nic_qf": nic_qf})
            entry["config"].update(name=name, device="cpu", quality_factor=qf,
                                   case_manifest=str(output / "cases" / f"{case['id']}.json"))
            if entry["config"]["num_steps"] != 5000:
                raise ValueError("the JPEG step limit must remain 5000")
            experiments.append(entry)
    config = {"continue_on_error": True, "experiments": [e["config"] for e in experiments]}
    validate_config(config, attack="patch-scramble", require_reproducible=True)
    write_json(output / "patch-scramble.json", config)
    smoke = copy.deepcopy(config)
    smoke["experiments"] = smoke["experiments"][:3]
    for entry in smoke["experiments"]:
        entry.update(num_steps=25, save_visualization=False)
    write_json(output / "smoke.json", smoke)
    study = {"schema_version": 1, "cases": cases, "experiments": experiments,
             "runtime_settings": {"device": "cpu", "torch_threads": 1, "torch_interop_threads": 1},
             "deadline_unix": deadline, "workers": 4,
             "reference": {"path": str(reference), "sha256": file_sha256(reference)},
             "parent": {"path": str(parent_plan), "sha256": file_sha256(parent_plan)},
             "attack_reference": attack_reference,
             "attack_changes_since_reference": "CPU thread setup honors configured thread counts and avoids resetting unchanged interop counts; attack optimization is unchanged.",
             "thresholds": refs["thresholds"],
             "limitations": [
                 "JPEG is the local DiffJPEG/zlib coefficient pipeline, not a standard JPEG file encoder.",
                 "QF1/2/11 approximate FP-GDN QF1/3/6 mean rates; rates are not matched for every NIC model.",
                 "This study uses CPU. Prior NIC attacks use GPU. Original payload rates are measured again on CPU.",
                 "Shared thresholds are permissive numerical gates, not semantic success criteria.",
                 "JAHP and Attn reference results contain only two images per QF; their separate extension remains active.",
             ]}
    study["source"] = snapshot_source(output)
    write_json(output / "study.json", study)
    return study


def collect(study, runs, cache):
    paths = {}
    for path in runs.rglob("result.json"):
        if path.parent.name in paths:
            raise ValueError(f"duplicate result: {path.parent.name}")
        paths[path.parent.name] = path
    cases = {c["id"]: c for c in study["cases"]}
    records = []
    for entry in study["experiments"]:
        name = entry["experiment_name"]
        if name in cache:
            records.append(cache[name])
            continue
        row = {k: entry[k] for k in ("experiment_name", "case_id", "attack", "dataset", "group", "level")}
        row.update(model_label="JPEG", compressor="jpeg", qf=entry["selection"]["qf"],
                   status="incomplete", full_payload_collision=None, original_bpp=None)
        if name in paths:
            path = paths[name]
            result = json.loads(path.read_text())
            manifest = json.loads((path.parent / "manifest.json").read_text())
            verify_result(entry, cases[entry["case_id"]], result, manifest)
            row.update(status=result["status"], result_path=str(path), error=result.get("error"))
            if result["status"] == "success":
                row.update(full_payload_collision=result["full_payload_collision"],
                           original_bpp=result["payload"]["original"]["payload_bpp"],
                           elapsed_sec=result["elapsed_sec"], stop_step=result["stop_step"])
                row.update({m: result.get(m) for m in MASKING_METRICS})
            cache[name] = row
        records.append(row)
    return records


def safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [safe(v) for v in value]
    return value


def report(study, records, output):
    reference = study["reference"]
    if file_sha256(reference["path"]) != reference["sha256"]:
        raise ValueError("NIC reference changed after preparation")
    previous = json.loads(Path(reference["path"]).read_text())
    # The shared reference preserves the extension queue. Use only its observed NIC cases.
    nic = [r for r in previous["records"] if r["status"] == "success"]
    combined = records + nic
    groups = summarize(combined, study["thresholds"])
    for g in groups:
        rows = [r for r in combined if r["model_label"] == g["model"] and r["qf"] == g["qf"]]
        g["original_bpp"] = distribution([r["original_bpp"] for r in rows if r["status"] == "success"])
        g["collision_metrics"] = {m: distribution([r.get(m) for r in rows if r["full_payload_collision"] is True])
                                  for m in MASKING_METRICS}
    output.mkdir(exist_ok=False)
    write_json(output / "report.json", safe({"thresholds": study["thresholds"], "groups": groups,
                                            "records": combined, "limitations": study["limitations"]}))
    lines = ["# JPEG CPU QF1/2/11 comparison", "", *[f"- {s}" for s in study["limitations"]], "",
             f"Shared ASR thresholds: `{json.dumps(study['thresholds'])}`.", "",
             "NIC rows use the completed reference cohort at launch. Pending NIC extension cases are excluded from this reference, not assigned failures.", "",
             "| Model | QF | Completed / planned | Mean bpp | Exact equality | Shared-rule successes | ASR |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        bpp = g["original_bpp"]["mean"]
        bpp_text = "unavailable" if bpp is None else f"{bpp:.4f}"
        rate = "pending" if g["final_asr"] is None else f"{100*g['final_asr']:.1f}%"
        lines.append(f"| {g['model']} | {g['qf']} | {g['completed']}/{g['planned']} | {bpp_text} | "
                     f"{g['exact_equal']}/{g['completed']} | {g['asr_successes']}/{g['completed']} | {rate} |")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def run(plan, output):
    plan, output = plan.resolve(), output.resolve()
    study = json.loads(plan.read_text())
    if study["deadline_unix"] <= time.time():
        raise ValueError("deadline has already passed")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NICSEC_TORCH_THREADS="1", NICSEC_TORCH_INTEROP_THREADS="1")
    state = {"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(),
             "deadline_unix": study["deadline_unix"], "status": "running"}
    cache = {}
    with (output / "workers.log").open("x") as log:
        process = subprocess.Popen([sys.executable, str(root / "tools/run_jpeg_bitrate_study.py"),
                                    "--calibration", str(plan.parent), "--output", str(output),
                                    "--jobs-per-gpu", str(study["workers"]), "--attack", "patch-scramble"],
                                   cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        state["worker_group_pid"] = process.pid
        _atomic_json(output / "supervisor.json", state)
        try:
            while True:
                remaining = study["deadline_unix"] - time.time()
                if remaining <= 0:
                    kill_workers(process)
                    state["status"] = "deadline_reached"
                    break
                try:
                    code = process.wait(timeout=min(30, remaining))
                    state.update(status="complete" if code == 0 else "failed", returncode=code)
                    break
                except subprocess.TimeoutExpired:
                    records = collect(study, output / "masking", cache)
                    _atomic_json(output / "progress.json", {"updated_at": datetime.now(timezone.utc).isoformat(),
                                                           "groups": summarize(records, study["thresholds"])})
            records = collect(study, output / "masking", cache)
            if state["status"] == "complete" and any(r["status"] != "success" for r in records):
                raise ValueError("worker completion did not produce all 150 successful execution records")
            _atomic_json(output / "progress.json", {"updated_at": datetime.now(timezone.utc).isoformat(),
                                                   "groups": summarize(records, study["thresholds"])})
            report(study, records, output / "comparison")
        except Exception as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if process.poll() is None:
                kill_workers(process)
                if state["status"] == "running":
                    state["status"] = "stopped"
            state["ended_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(output / "supervisor.json", state)
    return 0 if state["status"] in ("complete", "deadline_reached") else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--parent-plan", required=True, type=Path)
    prep.add_argument("--reference", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    prep.add_argument("--deadline-unix", required=True, type=float)
    launch = sub.add_parser("run")
    launch.add_argument("--plan", required=True, type=Path)
    launch.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        study = prepare(args.parent_plan, args.reference, args.output, args.deadline_unix)
        print(json.dumps({"planned": len(study["experiments"]), "device": "cpu"}))
    else:
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        raise SystemExit(run(args.plan, args.output))
