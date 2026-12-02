"""Compare saved JPEG study results with published NIC summaries, without codecs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
from pathlib import Path

from .bitrate import file_sha256, write_json


MASKING_METRICS = ("patch_psnr", "whole_image_psnr", "patch_ssim", "whole_image_ssim")
SWAPPING_METRICS = tuple(f"{area}_{metric}_adv_{role}" for role in ("tgt", "base")
                         for area in ("patch", "whole") for metric in ("psnr", "ssim"))
LIMITATIONS = [
    "Historical references are unpaired published summaries; exact historical cases and rates are unavailable.",
    "Targets are nominal NIC rates, not new measured NIC rates. QF5 is a fixed baseline.",
    "The local codec is DiffJPEG/zlib, not a standard JPEG file encoder.",
    "New SSIM is single-scale; the paper describes multi-scale SSIM. No significance tests are made.",
    "Exact payload collision and semantic patch modification are separate observations.",
    "Published swapping evidence is qualitative. No published numeric swapping reference is inferred.",
]


def distribution(values):
    """Retain missing and infinite observations explicitly in summaries."""
    present = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    finite = [v for v in present if math.isfinite(v)]
    nonfinite = len(present) - len(finite)
    return {"count": len(present), "missing_count": len(values) - len(present),
            "infinite_count": sum(math.isinf(v) for v in present),
            "nan_count": sum(math.isnan(v) for v in present),
            "mean": statistics.mean(finite) if finite and not nonfinite else None,
            "std": statistics.stdev(finite) if len(finite) > 1 and not nonfinite else None}


def verify_result(entry, case, result, manifest):
    """Reject stale results or a changed case/quality/budget pairing."""
    if manifest.get("attack") != entry["attack"] or result.get("experiment_name") != entry["experiment_name"]:
        raise ValueError(f"attack/experiment identity mismatch: {entry['experiment_name']}")
    config = manifest["config"]
    ignored = {"name", "enabled", "output_dir", "save_visualization", "visualize", "viz_name",
               "save_name", "legacy_output", "allow_download"}
    for key, value in entry["config"].items():
        if key not in ignored and config.get(key) != value:
            raise ValueError(f"config mismatch for {entry['experiment_name']}: {key}")
    if result.get("status") != "success":
        return
    payload = result.get("payload")
    if not isinstance(payload, dict):
        raise ValueError(f"payload evidence missing: {entry['experiment_name']}")
    if entry["attack"] == "patch-scramble":
        if payload.get("case_tensor_sha256") != case["tensor_sha256"] or payload.get("patch_xywh") != case["patch_xywh"]:
            raise ValueError(f"replayed case mismatch: {case['id']}")
        candidate = payload.get("selected")
        if result.get("collision_found") and candidate is None:
            raise ValueError("selected masking collision has no payload evidence")
    else:
        if (payload.get("original_tensor_sha256") != case["tensor_sha256"]
                or payload.get("edited_tensor_sha256") != case["edited_tensor_sha256"]):
            raise ValueError(f"swapping case tensor mismatch: {case['id']}")
        candidate = payload
    if candidate:
        collision = candidate["full_payload_collision"]
        if result.get("full_payload_collision") is not collision:
            raise ValueError("payload collision fields disagree")
        if collision and candidate["original"]["payload_bytes"] != candidate["adversarial"]["payload_bytes"]:
            raise ValueError("colliding payload sizes disagree")


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_report(study_path, masking_dir, swapping_dir, paper_path, output):
    study_path, output = Path(study_path).resolve(), Path(output).resolve()
    study = json.loads(study_path.read_text())
    paper = json.loads(Path(paper_path).read_text())
    cases = {case["id"]: case for case in study["cases"]}
    roots = {"patch-scramble": Path(masking_dir).resolve(), "patch-swap": Path(swapping_dir).resolve()}
    paths = {}
    for attack, root in roots.items():
        for path in root.rglob("result.json"):
            identity = (attack, path.parent.name)
            if identity in paths:
                raise ValueError(f"duplicate experiment result: {identity}")
            paths[identity] = path.parent
    records = []
    for entry in study["experiments"]:
        run = paths.get((entry["attack"], entry["experiment_name"]),
                        roots[entry["attack"]] / "runs" / entry["experiment_name"])
        row = {key: entry[key] for key in ("experiment_name", "case_id", "attack", "dataset", "group", "level")}
        row.update(qf=entry["selection"]["qf"], status="incomplete", collision_found=False,
                   full_payload_collision=False, original_bpp=None, adversarial_bpp=None,
                   error=None, result_path=str(run / "result.json"))
        if (run / "result.json").is_file():
            result = json.loads((run / "result.json").read_text())
            manifest = json.loads((run / "manifest.json").read_text())
            verify_result(entry, cases[entry["case_id"]], result, manifest)
            payload = result.get("payload", {})
            candidate = payload.get("selected") if entry["attack"] == "patch-scramble" else payload
            row.update(status=result["status"], collision_found=result.get("collision_found", False),
                       full_payload_collision=result.get("full_payload_collision", False),
                       original_bpp=payload.get("original", {}).get("payload_bpp"),
                       adversarial_bpp=(candidate or {}).get("adversarial", {}).get("payload_bpp"),
                       error=result.get("error"), final_hamming=result.get("final_hamming"),
                       stop_step=result.get("stop_step"), elapsed_sec=result.get("elapsed_sec"),
                       viz_path=result.get("viz_path"), saved_image_path=result.get("saved_image_path"))
            metrics = MASKING_METRICS if entry["attack"] == "patch-scramble" else SWAPPING_METRICS
            for metric in metrics:
                row[metric] = result.get(metric)
        records.append(row)
    summaries = []
    comparisons = []
    for group, selections in study["selections"].items():
        for level, selection in selections.items():
            rows = [r for r in records if r["group"] == group and r["level"] == level]
            collisions = [r for r in rows if r["status"] == "success" and r["full_payload_collision"]]
            noncollisions = [r for r in rows if r["status"] == "success" and not r["full_payload_collision"]]
            metrics = MASKING_METRICS if rows[0]["attack"] == "patch-scramble" else SWAPPING_METRICS
            summary = {"group": group, "attack": rows[0]["attack"], "level": level, **selection,
                       "attempted": len(rows), "completed": len(collisions) + len(noncollisions),
                       "collisions": len(collisions), "noncollisions": len(noncollisions),
                       "exact_bitstream_equality_rate": len(collisions) / len(rows)
                       if len(collisions) + len(noncollisions) == len(rows) else None,
                       "equality_rate_scope": "all planned cases; selected masking candidate or terminal swapping candidate",
                       "failed": sum(r["status"] == "failed" for r in rows),
                       "skipped": sum(r["status"] == "skipped" for r in rows),
                       "incomplete": sum(r["status"] == "incomplete" for r in rows),
                       "observed_original_bpp": distribution([r["original_bpp"] for r in rows]),
                       "collision_metrics": {m: distribution([r.get(m) for r in collisions]) for m in metrics},
                       "noncollision_metrics": {m: distribution([r.get(m) for r in noncollisions]) for m in metrics}}
            summaries.append(summary)
            if rows[0]["attack"] == "patch-scramble":
                for reference in paper["masking"]:
                    if reference["nic_quality"] != {"low": 1, "medium": 3, "high": 6}[level]:
                        continue
                    comparison = {"group": group, "level": level, "jpeg_qf": selection["qf"],
                                  "jpeg_bpp": selection["mean_bpp"], "rate_matched_to_nominal": selection["matched"],
                                  "nic_model": reference["model"], "nic_quality": reference["nic_quality"],
                                  "reference_kind": "historical_reference", "reference_count": None}
                    comparison.update(
                        jpeg_exact_bitstream_equality_rate=summary["exact_bitstream_equality_rate"],
                        published_nic_reported_pair_equality_rate=1.0,
                        published_nic_attempt_equality_rate=None,
                        published_nic_rate_scope="paper reports equality for all presented pairs; attempted-case denominator unavailable",
                    )
                    for metric in MASKING_METRICS:
                        current = summary["collision_metrics"][metric]
                        comparison.update({f"jpeg_{metric}_mean": current["mean"],
                                           f"jpeg_{metric}_std": current["std"],
                                           f"jpeg_{metric}_count": current["count"],
                                           f"published_nic_{metric}_mean": reference[metric]["mean"],
                                           f"published_nic_{metric}_std": reference[metric]["std"],
                                           f"jpeg_minus_published_nic_{metric}":
                                           current["mean"] - reference[metric]["mean"] if current["mean"] is not None else None})
                    comparisons.append(comparison)
    report = {"schema_version": 1, "study_sha256": file_sha256(study_path),
              "paper_reference_sha256": file_sha256(paper_path), "paper_source": paper["source"],
              "limitations": LIMITATIONS + study["limitations"] + paper["limitations"],
              "summaries": summaries, "masking_historical_comparisons": comparisons, "records": records}
    # String values preserve nonfinite metrics in strict JSON without implying a finite estimate.
    def safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [safe(v) for v in value]
        return value
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "comparison.json", safe(report))
    write_csv(output / "cases.csv", [{k: v for k, v in r.items() if k != "error"} for r in records])
    write_csv(output / "masking_comparison.csv", comparisons)
    lines = ["# JPEG bitrate study results", "", *[f"- {item}" for item in report["limitations"]], "",
             "## Measured rates and outcomes", "",
             "| Group | Level | QF | bpp | Target | Rate status | Completed/attempted | Exact pairs | Equality rate | Failed/incomplete |",
             "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        equality = s["exact_bitstream_equality_rate"]
        rate_text = f"{100 * equality:.2f}%" if equality is not None else "unavailable"
        lines.append(f"| {s['group']} | {s['level']} | {s['qf']} | {s['mean_bpp']:.4f} | {s['target_bpp']} | "
                     f"{s['status']} | {s['completed']}/{s['attempted']} | {s['collisions']} | {rate_text} | {s['failed']}/{s['incomplete']} |")
    lines += ["", "## Masking quality for exact collisions", "",
              "Means and sample standard deviations use colliding outputs only. Missing and infinite values remain explicit in JSON.", "",
              "| Group | Level | Count | Patch PSNR | Image PSNR | Patch SSIM | Image SSIM |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        if s["attack"] != "patch-scramble":
            continue
        cells = []
        for metric in MASKING_METRICS:
            d = s["collision_metrics"][metric]
            cells.append("unavailable" if d["mean"] is None else f"{d['mean']:.4f} ± {d['std']:.4f}" if d["std"] is not None else f"{d['mean']:.4f} (one case)")
        lines.append(f"| {s['group']} | {s['level']} | {s['collisions']} | " + " | ".join(cells) + " |")
    lines += ["", "## Historical masking comparison", "",
              "All 24 published NIC rows and JPEG-minus-NIC differences are in `masking_comparison.csv` and `comparison.json`.",
              "The paper reports byte equality for all presented pairs. This is 100% among reported pairs; the equality rate across all attempted NIC attacks is unavailable.",
              "These are descriptive differences across different case sets. They are not paired equal-rate effects.",
              "", "## Swapping cases", "", "Original = tgt; edited = base. Byte equality does not prove semantic replacement.", ""]
    images = output / "images"
    images.mkdir()
    for row in records:
        if row["attack"] != "patch-swap":
            continue
        lines += [f"### {row['experiment_name']}", "",
                  f"Status: {row['status']}. Full payload collision: {row['full_payload_collision']}. "
                  f"Original bpp: {row['original_bpp']}. Final Hamming distance: {row.get('final_hamming')}.", ""]
        run = Path(row["result_path"]).parent
        for role in ("original", "edited", "adversarial"):
            for suffix in ("", "_crop"):
                source = run / "artifacts" / f"{role}{suffix}.png"
                if source.is_file():
                    name = f"{row['experiment_name']}_{role}{suffix}.png"
                    shutil.copyfile(source, images / name)
                    lines += [f"{role}{suffix}:", "", f"![{role}{suffix}](images/{name})", ""]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("study", "masking", "swapping", "paper-reference", "output"):
        parser.add_argument(f"--{flag}", required=True)
    args = parser.parse_args(argv)
    report = build_report(args.study, args.masking, args.swapping, args.paper_reference, args.output)
    print(json.dumps({"summaries": [{k: s[k] for k in ("group", "level", "completed", "attempted", "collisions", "failed", "incomplete")}
                                   for s in report["summaries"]]}, indent=2))


if __name__ == "__main__":
    main()
