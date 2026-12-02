"""Prepare and analyze NIC scrambling runs on the frozen JPEG comparison cases."""
from __future__ import annotations

import argparse
import csv
import json
import math
import copy
from pathlib import Path

from . import asr
from .bitrate import file_sha256, load_case, snapshot_source, write_json
from .bitrate_report import MASKING_METRICS, distribution


MODELS = {
    "fp_gdn": {"label": "FP-GDN", "model_id": "my_bmshj2018_factorized", "architecture": "bmshj2018-factorized",
               "loaded_class": "nicsec.models.MyFactorizedPrior", "steps": 5000},
    "fp_relu_configured": {"label": "FP-ReLU configured entry (FP-GDN alias)", "model_id": "my_bmshj2018_factorized_relu",
                           "architecture": "bmshj2018-factorized", "loaded_class": "nicsec.models.MyFactorizedPrior",
                           "steps": 5000, "alias_of": "fp_gdn"},
    "sh": {"label": "SH", "model_id": "my_bmshj2018_hyperprior", "architecture": "bmshj2018-hyperprior",
           "loaded_class": "nicsec.models.MyScaleHyperprior", "steps": 20000},
    "jahp": {"label": "JAHP", "model_id": "my_mbt2018", "architecture": "mbt2018",
             "loaded_class": "nicsec.models.MyJointAutoregressiveHierarchicalPriors", "steps": 20000},
    "anchor": {"label": "Anchor", "model_id": "my_cheng2020_anchor", "architecture": "cheng2020-anchor",
               "loaded_class": "nicsec.models.MyCheng2020Anchor", "steps": 20000},
}
LEVELS = {1: "low", 3: "medium", 6: "high"}
LIMITED_MODELS = {
    key: {**model, "device": f"cuda:{device}"}
    for device, (key, model) in enumerate([
        ("fp_gdn", MODELS["fp_gdn"]), ("sh", MODELS["sh"]), ("jahp", MODELS["jahp"]),
        ("attn", {"label": "Attn", "model_id": "my_cheng2020_attn", "architecture": "cheng2020-attn",
                  "loaded_class": "nicsec.models.MyCheng2020Attention", "steps": 20000}),
    ])
}


def prepare_limited(parent_plan, output, deadline_unix):
    """Freeze two paired cases and dedicate one GPU to each requested model."""
    import torch
    from .__main__ import validate_config
    from .load_compression_models import model_urls

    parent_plan, output = Path(parent_plan).resolve(), Path(output).resolve()
    parent = json.loads(parent_plan.read_text())
    # Select by frozen case order, without examining attack outcomes.
    cases = [c for c in parent["cases"] if c["dataset"] == "celeba"
             and c["config"]["device"] == "cuda:0"][:2]
    if len(cases) != 2:
        raise ValueError("the reduced study requires two frozen CelebA cases on GPU 0")
    ids = {c["id"] for c in cases}
    models = copy.deepcopy(LIMITED_MODELS)
    checkpoints = {}
    for key, model in models.items():
        checkpoints[key] = {}
        for quality in LEVELS:
            path = Path(torch.hub.get_dir()) / "checkpoints" / Path(model_urls[model["architecture"]]["mse"][quality]).name
            if not path.is_file():
                raise FileNotFoundError(f"required cached checkpoint is unavailable: {path}")
            checkpoints[key][quality] = {"path": str(path), "sha256": file_sha256(path)}
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    for case in cases:
        write_json(output / "cases" / f"{case['id']}.json", case)
        load_case(parent_plan.parent / "cases" / f"{case['id']}.json")
    template = {e["case_id"]: e for e in parent["experiments"] if e["model_key"] == "fp_gdn"}
    experiments = []
    # Run both cases at each quality before moving to the next quality.
    for quality, level in LEVELS.items():
        for case in cases:
            for key, model in models.items():
                checkpoint = checkpoints[key][quality]
                entry = copy.deepcopy(template[case["id"]])
                name = f"{key}_q{quality}_{case['id']}"
                entry.update(experiment_name=name, model_key=key, model_label=model["label"],
                             group=f"nic_{key}_{case['dataset']}", level=level, selection={"qf": quality})
                entry["config"].update(name=name, device=model["device"], model_id=model["model_id"],
                                       quality_factor=quality, num_steps=model["steps"],
                                       checkpoint_path=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"])
                # Keep the original immutable manifest path so completed FP runs can be reused exactly.
                experiments.append(entry)
    config = {"continue_on_error": True, "experiments": [e["config"] for e in experiments]}
    validate_config(config, attack="patch-scramble", check_device=False, check_paths=False, require_reproducible=True)
    write_json(output / "patch-scramble.json", config)
    jpeg = json.loads((parent_plan.parent / "jpeg-comparison.json").read_text())
    jpeg["records"] = [r for r in jpeg["records"] if r["attack"] == "patch-scramble" and r["case_id"] in ids]
    if len(jpeg["records"]) != len(cases) * len(LEVELS):
        raise ValueError("paired JPEG results are missing for the selected cases")
    write_json(output / "jpeg-comparison.json", jpeg)
    for name in ("jpeg-asr.json", "thresholds.json"):
        write_json(output / name, json.loads((parent_plan.parent / name).read_text()))
    study = {**parent, "cases": cases, "models": models, "checkpoints": checkpoints,
             "experiments": experiments, "matched_case_ids": sorted(ids),
             "parent_plan": {"path": str(parent_plan), "sha256": file_sha256(parent_plan)},
             "deadline_unix": deadline_unix,
             "inputs": {name: file_sha256(output / name) for name in
                        ("jpeg-comparison.json", "jpeg-asr.json", "thresholds.json")},
             "limitations": [
                 "Reduced study: two frozen CelebA cases, selected by frozen case order without reading attack outcomes.",
                 "FP-GDN uses GPU 0, SH GPU 1, JAHP GPU 2, and Attn GPU 3. There is one worker per GPU.",
                 "QF1/3/6 and the original step limits are retained: FP 5000; SH, JAHP, and Attn 20000. Existing early stopping remains active.",
                 "A hard deadline includes the time used by the stopped full matrix. Unfinished cases remain unavailable.",
                 "Only scrambling is scheduled. FP-ReLU and Anchor are excluded from this reduced study.",
                 "JPEG comparisons use exactly the same two cases. Previous off-subset NIC results are retained separately.",
                 "The sample is too small for a reliable population ASR estimate. Grid maxima are exploratory.",
                 "Full payload equality includes every encoded stream of the saved selected candidate; terminal equality is separate.",
             ]}
    study["source"] = snapshot_source(output)
    write_json(output / "study.json", study)
    return study


def prepare(jpeg_study_path, jpeg_comparison_path, jpeg_asr_path, thresholds_path, output):
    import torch
    from .__main__ import validate_config
    from .load_compression_models import model_urls

    jpeg_study_path, output = Path(jpeg_study_path).resolve(), Path(output).resolve()
    jpeg_study = json.loads(jpeg_study_path.read_text())
    cases = [c for c in jpeg_study["cases"] if c["attack"] == "patch-scramble"]
    if len(cases) != 100 or len({c["id"] for c in cases}) != 100:
        raise ValueError("the NIC comparison requires the same 100 frozen masking cases")
    checkpoints = {}
    for key, model in MODELS.items():
        checkpoints[key] = {}
        for quality in LEVELS:
            path = Path(torch.hub.get_dir()) / "checkpoints" / Path(model_urls[model["architecture"]]["mse"][quality]).name
            if not path.is_file():
                raise FileNotFoundError(f"required cached checkpoint is unavailable: {path}")
            checkpoints[key][quality] = {"path": str(path), "sha256": file_sha256(path)}
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    for case in cases:
        case_path = output / "cases" / f"{case['id']}.json"
        write_json(case_path, case)
        load_case(case_path)
    experiments = []
    for key, model in MODELS.items():
        for quality, level in LEVELS.items():
            for case in cases:
                checkpoint = checkpoints[key][quality]
                name = f"{key}_q{quality}_{case['id']}"
                cfg = {**case["config"], "name": name, "enabled": True, "compressor_type": "neural",
                       "model_id": model["model_id"], "quality_factor": quality,
                       "checkpoint_path": checkpoint["path"], "checkpoint_sha256": checkpoint["sha256"],
                       "image_size": case["image_size"], "dataset": case["dataset"],
                       "batch_size": 1, "num_batches": 1, "num_patches": 1,
                       "case_manifest": str(output / "cases" / f"{case['id']}.json"),
                       "num_steps": model["steps"], "seed": 17, "save_visualization": True, "visualize": False}
                experiments.append({"experiment_name": name, "attack": "patch-scramble", "case_id": case["id"],
                                    "model_key": key, "model_label": model["label"], "dataset": case["dataset"],
                                    "group": f"nic_{key}_{case['dataset']}", "level": level,
                                    "selection": {"qf": quality}, "config": cfg})
    config = {"continue_on_error": True, "experiments": [e["config"] for e in experiments]}
    # Checkpoints and cases were verified once above. Each execution batch verifies its own inputs again.
    validate_config(config, attack="patch-scramble", check_device=False, check_paths=False, require_reproducible=True)
    write_json(output / "patch-scramble.json", config)
    for name, path in (("jpeg-comparison.json", jpeg_comparison_path), ("jpeg-asr.json", jpeg_asr_path),
                       ("thresholds.json", thresholds_path)):
        write_json(output / name, json.loads(Path(path).read_text()))
    study = {"schema_version": 1, "attack": "patch-scramble", "cases": cases, "models": MODELS,
             "unavailable_models": {name: "No compatible adapter and complete QF1/3/6 checkpoint set in this repository"
                                    for name in ("ELIC", "TCM", "DCAE")},
             "checkpoints": checkpoints, "experiments": experiments,
             "runtime_settings": jpeg_study["runtime_settings"],
             "jpeg_study_sha256": file_sha256(jpeg_study_path),
             "inputs": {"jpeg_comparison_sha256": file_sha256(jpeg_comparison_path),
                        "jpeg_asr_sha256": file_sha256(jpeg_asr_path), "thresholds_sha256": file_sha256(thresholds_path)},
             "limitations": [
                 "Only scrambling attacks are scheduled. No NIC swapping experiments are included.",
                 "The configured FP-ReLU loader constructs MyFactorizedPrior with the FP-GDN checkpoint. It is an alias, not an independent trained ReLU model.",
                 "FP limits are 5000 steps. SH, JAHP, and Anchor limits are 20000 steps, as requested by the user.",
                 "The saved selected candidate is evaluated; earlier unsaved candidates cannot be included in the threshold sweep.",
                 "Full payload equality counts every stream. Legacy collision_found checks the first stream only.",
                 "The original JPEG threshold rule is evaluated unchanged. New common threshold maxima are exploratory and use the same cases for selection and evaluation.",
             ]}
    study["source"] = snapshot_source(output)
    write_json(output / "study.json", study)
    return study


def collect_records(study, runs, cache=None):
    from .bitrate_report import verify_result

    cases = {c["id"]: c for c in study["cases"]}
    paths = {}
    for path in Path(runs).rglob("result.json"):
        if path.parent.name in paths:
            raise ValueError(f"duplicate experiment result: {path.parent.name}")
        paths[path.parent.name] = path
    records = []
    for entry in study["experiments"]:
        # Completed result files are immutable. The long-running progress monitor reads each once.
        if cache is not None and entry["experiment_name"] in cache:
            records.append(cache[entry["experiment_name"]])
            continue
        row = {k: entry[k] for k in ("experiment_name", "case_id", "model_key", "model_label", "dataset", "group", "level")}
        row.update(attack="patch-scramble", compressor="neural", model_id=entry["config"]["model_id"],
                   qf=entry["selection"]["qf"], status="incomplete", full_payload_collision=None,
                   original_bpp=None, error=None)
        path = paths.get(entry["experiment_name"])
        if path is not None:
            result = json.loads(path.read_text())
            manifest = json.loads((path.parent / "manifest.json").read_text())
            verify_result(entry, cases[entry["case_id"]], result, manifest)
            row.update(status=result["status"], error=result.get("error"), result_path=str(path))
            if result["status"] == "success":
                identity = result["payload"]["model_identity"]
                model = study["models"][entry["model_key"]]
                if identity != {"requested_model_id": model["model_id"], "loaded_class": model["loaded_class"]}:
                    raise ValueError(f"loaded model identity mismatch: {entry['experiment_name']}")
                checkpoint = manifest["model"]["checkpoint"]
                if checkpoint["sha256"] != entry["config"]["checkpoint_sha256"]:
                    raise ValueError(f"checkpoint mismatch: {entry['experiment_name']}")
                row.update(full_payload_collision=result["full_payload_collision"],
                           legacy_collision_found=result["collision_found"],
                           loaded_class=identity["loaded_class"], checkpoint_sha256=checkpoint["sha256"],
                           original_bpp=result["payload"]["original"]["payload_bpp"],
                           terminal_full_payload_collision=result["payload"]["terminal"]["full_payload_collision"],
                           stop_step=result["stop_step"], elapsed_sec=result["elapsed_sec"])
                row.update({m: result.get(m) for m in MASKING_METRICS})
            if cache is not None:
                cache[entry["experiment_name"]] = row
        records.append(row)
    return records


def progress(plan, runs, cache=None):
    study = json.loads(Path(plan).read_text())
    records = collect_records(study, runs, cache)
    groups = []
    for model_key in study["models"]:
        for quality, level in LEVELS.items():
            rows = [r for r in records if r["model_key"] == model_key and r["level"] == level]
            if not rows:
                continue
            completed = [r for r in rows if r["status"] == "success"]
            equal = sum(r["full_payload_collision"] for r in completed)
            groups.append({"model": study["models"][model_key]["label"], "qf": quality,
                           "planned": len(rows), "completed": len(completed), "exact_equal": equal,
                           "failed": sum(r["status"] == "failed" for r in rows),
                           "exact_equality_rate": equal / len(rows) if len(completed) == len(rows) else None})
    return {"planned": len(records), "completed": sum(r["status"] == "success" for r in records),
            "failed": sum(r["status"] == "failed" for r in records), "groups": groups}


def report(plan, runs, output):
    plan = Path(plan).resolve()
    study = json.loads(plan.read_text())
    records = collect_records(study, runs)
    if any(r["status"] != "success" for r in records):
        raise ValueError("final NIC ASR report requires a complete successful run matrix; use progress for pending cases")
    jpeg = json.loads((plan.parent / "jpeg-comparison.json").read_text())
    jpeg_records = [{**r, "model_label": "JPEG", "model_id": "jpeg", "compressor": "jpeg"}
                    for r in jpeg["records"] if r["attack"] == "patch-scramble"]
    config = json.loads((plan.parent / "thresholds.json").read_text())
    previous = json.loads((plan.parent / "jpeg-asr.json").read_text())
    fixed = next(a["selected"]["thresholds"] for a in previous["analyses"] if a["family"] == "joint")
    combined = [*jpeg_records, *records]
    sweep = asr.sweep(combined, config, "joint")
    groups = []
    for group in sweep["groups"]:
        rows = [r for r in combined if r["group"] == group["group"] and r["level"] == group["level"]]
        group.update(model_label=rows[0]["model_label"], model_id=rows[0]["model_id"],
                     original_bpp=distribution([r["original_bpp"] for r in rows]),
                     asr_at_frozen_jpeg_rule=sum(asr.passes_thresholds(r, fixed) for r in rows) / len(rows),
                     collision_metrics={m: distribution([r[m] for r in rows if r["full_payload_collision"]]) for m in MASKING_METRICS})
        groups.append(group)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    public_sweep = {k: v for k, v in sweep.items() if k != "points"}
    result = {"schema_version": 1, "plan_sha256": file_sha256(plan), "nic_trials": len(records),
              "jpeg_trials": len(jpeg_records), "frozen_jpeg_thresholds": fixed,
              "joint_grid": config, "sweep": public_sweep, "groups": groups, "records": combined,
              "limitations": study["limitations"], "unavailable_models": study["unavailable_models"]}
    if "statistics" in study:
        from .study_statistics import paired_report
        result["statistics"] = paired_report(combined, fixed)
        write_json(output / "statistics.json", result["statistics"])
    def safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, list):
            return [safe(v) for v in value]
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()}
        return value
    write_json(output / "report.json", safe(result))
    with (output / "cases.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for r in combined for k in r))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined)
    with (output / "threshold_sweep.csv").open("w", newline="") as handle:
        fields = ["index", *asr.METRIC_NAMES, "group", "level", "successes", "asr", "pooled_asr", "selected"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        sizes = {(g["group"], g["level"]): g["attempted"] for g in groups}
        for point in sweep["points"]:
            for key, count in point["groups"].items():
                writer.writerow({"index": point["index"], **point["thresholds"], "group": key[0], "level": key[1],
                                 "successes": count, "asr": count / sizes[key],
                                 "pooled_asr": point["masking_successes"] / len(combined),
                                 "selected": point["index"] == sweep["selected"]["index"]})
    lines = ["# New NIC scrambling comparison", "", *[f"- {t}" for t in study["limitations"]], "",
             f"Completed NIC scrambling trials: {len(records)}. Existing JPEG scrambling trials: {len(jpeg_records)}.", "",
             f"Frozen JPEG rule: `{json.dumps(fixed)}`.", "",
             f"New exploratory common rule: `{json.dumps(sweep['selected']['thresholds'])}`. "
             f"Pooled maximum ASR: {100 * sweep['maximum_masking_asr']:.2f}%. "
             "The pooled objective includes the configured entries and their paired JPEG cases. "
             "Any configured FP-ReLU alias is not independent evidence.", "",
             "| Model | Dataset | QF | Mean bpp | Exact equality | Equality rate | ASR: frozen JPEG rule | ASR: new common rule | Row maximum ASR |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        lines.append(f"| {g['model_label']} | {g['dataset']} | {g['qf']} | {g['original_bpp']['mean']:.4f} | "
                     f"{g['exact_equal_count']}/{g['attempted']} | {100*g['exact_equality_rate']:.2f}% | "
                     f"{100*g['asr_at_frozen_jpeg_rule']:.2f}% | {100*g['asr_at_common_thresholds']:.2f}% | {100*g['maximum_asr']:.2f}% |")
    if "statistics" in result:
        stats = result["statistics"]
        lines += ["", "## Paired statistical comparisons", "",
                  *[f"- {k}: {v}" for k, v in stats["analysis_plan"].items()], "",
                  "| Model | Level | Outcome | NIC rate [95% Wilson CI] | JPEG rate [95% Wilson CI] | NIC-only / JPEG-only | Holm p | Reject equal rates at 0.05 |",
                  "| --- | --- | --- | --- | --- | --- | ---: | --- |"]
        for row in stats["comparisons"]:
            def interval(r):
                return f"{r['successes']}/{r['n']} [{100*r['ci95_low']:.1f}%, {100*r['ci95_high']:.1f}%]"
            lines.append(f"| {row['model']} | {row['level']} | {row['outcome']} | {interval(row['nic'])} | "
                         f"{interval(row['jpeg'])} | {row['nic_only']} / {row['jpeg_only']} | "
                         f"{row['holm_adjusted_pvalue']:.4g} | {row['rejects_equal_rates']} |")
    lines += ["", "ELIC, TCM, and DCAE remain unavailable. No NIC swapping runs were performed.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    for name in ("jpeg-study", "jpeg-comparison", "jpeg-asr", "thresholds", "output"):
        prepare_parser.add_argument(f"--{name}", required=True)
    limited = commands.add_parser("prepare-limited")
    limited.add_argument("--parent-plan", required=True)
    limited.add_argument("--output", required=True)
    limited.add_argument("--deadline-unix", required=True, type=float)
    for name in ("progress", "report"):
        command = commands.add_parser(name)
        command.add_argument("--plan", required=True)
        command.add_argument("--runs", required=True)
        if name == "report":
            command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        study = prepare(args.jpeg_study, args.jpeg_comparison, args.jpeg_asr, args.thresholds, args.output)
        print(json.dumps({"planned_trials": len(study["experiments"]), "models": study["models"]}, indent=2))
    elif args.command == "prepare-limited":
        study = prepare_limited(args.parent_plan, args.output, args.deadline_unix)
        print(json.dumps({"planned_trials": len(study["experiments"]), "models": study["models"]}, indent=2))
    elif args.command == "progress":
        print(json.dumps(progress(args.plan, args.runs), indent=2))
    else:
        result = report(args.plan, args.runs, args.output)
        print(json.dumps({"nic_trials": result["nic_trials"], "jpeg_trials": result["jpeg_trials"]}))


if __name__ == "__main__":
    main()
