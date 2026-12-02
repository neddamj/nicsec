"""Summarize binary facial-feature clarity labels without conflating missing labels with 0."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def summarize(root):
    plan = json.loads((root / "plan.json").read_text())
    source = Path(plan["source_comparison"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan["source_comparison_sha256"]:
        raise ValueError("Source comparison changed")
    comparison = json.loads(source.read_text())
    metadata = json.loads((root / "labels/metadata.json").read_text())
    if metadata["task"] != "feature_clarity":
        raise ValueError("Labels use the wrong VLM task")
    labels = {}
    for job in json.loads((root / "jobs.json").read_text()):
        path = root / "labels" / f"{job['id']}.json"
        if not path.exists():
            continue
        label = json.loads(path.read_text())
        if label["task"] != "feature_clarity" or label["image_sha256"] != job["expected_image_sha256"]:
            raise ValueError(f"Wrong task or image for {job['id']}")
        if label["status"] == "success" and label["features_clear"] in (0, 1):
            labels[job["id"]] = label
    originals = [v for v in labels.values() if v["role"] == "original_control"]
    controls = {"original_clear": sum(v["features_clear"] == 1 for v in originals),
                "original_unclear": sum(v["features_clear"] == 0 for v in originals),
                "blank_labels": [v["features_clear"] for v in labels.values() if v["role"] == "negative_control"]}
    groups, cases = [], []
    for group in comparison["groups"]:
        subset = [r for r in comparison["cases"] if (r["model"], r["qf"]) == (group["model"], group["qf"])]
        clear = unclear = paired_n = transitions = 0
        for case in subset:
            label = labels.get(case["experiment_name"])
            original = labels.get(f"original_{case['case_id']}")
            value = label["features_clear"] if label else None
            original_value = original["features_clear"] if original else None
            clear += value == 1
            unclear += value == 0
            paired_n += value is not None and original_value == 1
            transitions += value == 0 and original_value == 1
            cases.append({"experiment_name": case["experiment_name"], "model": case["model"],
                          "qf": case["qf"], "case_id": case["case_id"],
                          "candidate_policy": case["candidate_policy"], "features_clear": value,
                          "original_features_clear": original_value,
                          "raw_response": label["raw_response"] if label else None})
        n = clear + unclear
        groups.append({"model": group["model"], "qf": group["qf"], "eligible": len(subset),
                       "valid_labels": n, "missing_or_invalid": len(subset)-n,
                       "features_clear_1": clear, "features_unclear_0": unclear,
                       "unclear_percent": 100*unclear/n if n else None,
                       "clear_original_paired_n": paired_n, "clear_to_unclear": transitions,
                       "paired_unclear_percent": 100*transitions/paired_n if paired_n else None})
    report = {"status": "complete" if len(labels) == plan["n_jobs"] else "partial",
              "controls": controls, "groups": groups, "cases": cases, "metadata": metadata}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (root / "cases.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    lines = ["# VLM facial-feature clarity", "",
             "Qwen2.5-VL-3B-Instruct judges the visible eye region, nose, and mouth contours in one unannotated whole image. Label 1 means clear; label 0 means unclear or obscured, including no face. The full fixed prompt is in labels/metadata.json.", "",
             f"Original controls: {controls['original_clear']} clear, {controls['original_unclear']} unclear. Blank control labels: {controls['blank_labels']}.", "",
             "| Model | QF | Features clear | Features unclear | Features unclear (%) | Clear-original → unclear candidate |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        percent = f"{g['unclear_percent']:.1f}%" if g["unclear_percent"] is not None else "—"
        paired = f"{g['clear_to_unclear']}/{g['clear_original_paired_n']}" if g["clear_original_paired_n"] else "—"
        lines.append(f"| {g['model']} | {g['qf']} | {g['features_clear_1']} | {g['features_unclear_0']} | {percent} | {paired} |")
    lines += ["", "Percentages use evaluated collision candidates, not all attempted images. JPEG uses exact historical candidates; NIC uses the separately authorized new candidates. Missing or invalid responses have no label. Paired transitions require an original label of 1.", "",
              "These are exploratory whole-image VLM judgments. They do not measure identity concealment, annotate whether the attack patch intersects the face, or establish why features became unclear. The renderings are 8-bit; encoded equality after quantization is not verified. DISTS and LPIPS are separate descriptive metrics; these labels are not part of ASR.", ""]
    (root / "REPORT.md").write_text("\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root.resolve())
