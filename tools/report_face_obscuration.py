"""Report direct or reference-based face-obscuration judgments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def load_study(root, task, field):
    plan = json.loads((root / "plan.json").read_text())
    source = Path(plan["source_comparison"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != plan["source_comparison_sha256"]:
        raise ValueError("Source comparison changed")
    comparison = json.loads(source.read_text())
    labels = {}
    jobs = json.loads((root / "jobs.json").read_text())
    for job in jobs:
        path = root / "labels" / f"{job['id']}.json"
        if not path.exists():
            continue
        label = json.loads(path.read_text())
        if label["task"] != task or label["image_sha256"] != job["expected_image_sha256"]:
            raise ValueError(f"Wrong task or image for {job['id']}")
        if label["status"] == "success" and label[field] in (0, 1):
            labels[job["id"]] = label
    return plan, comparison, jobs, labels


def summarize(root):
    plan, comparison, jobs, labels = load_study(root, "face_obscuration", "face_obscured")
    originals = [v for v in labels.values() if v["role"] == "original_control"]
    controls = {"original_unobscured": sum(v["face_obscured"] == 0 for v in originals),
                "original_obscured": sum(v["face_obscured"] == 1 for v in originals),
                "blank_labels": [v["face_obscured"] for v in labels.values() if v["role"] == "negative_control"]}
    groups, cases = [], []
    for group in comparison["groups"]:
        subset = [r for r in comparison["cases"] if (r["model"], r["qf"]) == (group["model"], group["qf"])]
        values, paired = [], []
        for case in subset:
            label = labels.get(case["experiment_name"])
            original = labels.get(f"original_{case['case_id']}")
            value = label["face_obscured"] if label else None
            original_value = original["face_obscured"] if original else None
            if value is not None:
                values.append(value)
                if original_value == 0:
                    paired.append(value)
            cases.append({"experiment_name": case["experiment_name"], "model": case["model"],
                          "qf": case["qf"], "case_id": case["case_id"],
                          "candidate_policy": case["candidate_policy"], "face_obscured": value,
                          "original_face_obscured": original_value,
                          "raw_response": label["raw_response"] if label else None})
        groups.append({"model": group["model"], "qf": group["qf"], "available": len(subset),
                       "valid_labels": len(values), "missing_or_invalid": len(subset)-len(values),
                       "obscured": sum(values), "unobscured": len(values)-sum(values),
                       "obscured_percent": 100*sum(values)/len(values) if values else None,
                       "unobscured_original_paired_n": len(paired), "unobscured_to_obscured": sum(paired),
                       "paired_obscured_percent": 100*sum(paired)/len(paired) if paired else None})
    report = {"status": "complete" if len(labels) == plan["n_jobs"] else "partial",
              "controls": controls, "groups": groups, "cases": cases}
    report["blank_control_check"] = (
        "failed" if any(v != 0 for v in controls["blank_labels"]) else
        "passed" if controls["blank_labels"] else "missing"
    )
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (root / "cases.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    lines = ["# Direct VLM face-obscuration assessment", "",
             f"Blank-control check: **{report['blank_control_check']}**. Completion means labels were generated, not that the judge was validated.", "",
             "The fixed Qwen2.5-VL-3B prompt asks whether a substantial part of facial detail is hidden by covering, scrambling, pixelation, strong blur, or noise. A face may remain detectable while obscured. Label 1 means obscured; 0 means not obscured. No located face/head is assigned 0, because absence alone is not evidence of obscuration.", "",
             "One unannotated full image per call; no reference, patch, codec, QF, or metrics are shown. All available collision candidates are assessed; no original-patch eligibility filter is applied.", "",
             f"Original controls: {controls['original_unobscured']} not obscured, {controls['original_obscured']} obscured. Blank labels: {controls['blank_labels']}.", "",
             "| Model | QF | Evaluated | Face obscured (%) | Unobscured original → obscured candidate |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for g in groups:
        percent = f"{g['obscured_percent']:.1f}%" if g["obscured_percent"] is not None else "—"
        paired = f"{g['unobscured_to_obscured']}/{g['unobscured_original_paired_n']}" if g["unobscured_original_paired_n"] else "—"
        lines.append(f"| {g['model']} | {g['qf']} | {g['valid_labels']} | {percent} | {paired} |")
    if report["blank_control_check"] == "failed":
        lines += ["", "The blank image received an obscured label despite the prompt explicitly requiring 0 for no located face/head. Together with the original-image baseline, this prevents interpreting the raw percentages as reliable attack-obscuration rates."]
    lines += ["", "Percentages use evaluated collision images, not all attempted images or ASR-filtered images. JPEG uses exact historical candidates; NIC uses separate new candidates. Missing or invalid responses remain missing. Paired transitions exclude originals already judged obscured. — means no candidate to assess.", "",
              "These are exploratory VLM judgments, not identity recognition or human annotations. The previous patch-disruption control failure is preserved in its separate study; it does not validate this new task. Original and blank controls test baseline behavior; positive obscuration sensitivity and human agreement are not established. Random patches may miss the face. Bitstream equality after 8-bit rendering is not verified. VLM labels are excluded from ASR.", ""]
    (root / "REPORT.md").write_text("\n".join(lines))
    return report


def summarize_pairs(root):
    plan, comparison, jobs, labels = load_study(root, "paired_face_obscuration", "face_more_obscured")
    groups, cases = [], []
    for group in comparison["groups"]:
        subset = [r for r in comparison["cases"] if (r["model"], r["qf"]) == (group["model"], group["qf"])]
        values = []
        for case in subset:
            label = labels.get(case["experiment_name"])
            value = label["face_more_obscured"] if label else None
            if value is not None:
                values.append(value)
            cases.append({"experiment_name": case["experiment_name"], "model": case["model"],
                          "qf": case["qf"], "case_id": case["case_id"],
                          "candidate_policy": case["candidate_policy"], "face_more_obscured": value,
                          "raw_response": label["raw_response"] if label else None})
        groups.append({"model": group["model"], "qf": group["qf"], "available": len(subset),
                       "valid_labels": len(values), "missing_or_invalid": len(subset)-len(values),
                       "more_obscured": sum(values),
                       "more_obscured_percent": 100*sum(values)/len(values) if values else None})
    controls = []
    for kind in sorted({j["control_kind"] for j in jobs if j["role"] == "control"}):
        selected = [j for j in jobs if j.get("control_kind") == kind]
        valid = [j for j in selected if j["id"] in labels]
        controls.append({"kind": kind, "planned": len(selected), "valid": len(valid),
                         "expected": selected[0]["expected_label"],
                         "label_1": sum(labels[j["id"]]["face_more_obscured"] for j in valid),
                         "correct": sum(labels[j["id"]]["face_more_obscured"] == j["expected_label"] for j in valid)})
    controls_complete = bool(controls) and all(c["valid"] == c["planned"] for c in controls)
    control_check = "pending" if not controls_complete else (
        "passed" if all(c["valid"] == c["correct"] for c in controls) else "failed")
    report = {"status": "complete" if len(labels) == plan["n_jobs"] else "partial",
              "control_validation": control_check, "controls": controls, "groups": groups, "cases": cases}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (root / "cases.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    judge = plan.get("judge", "Qwen2.5-VL-3B")
    lines = ["# Reference-based VLM face-obscuration assessment", "",
             f"The judge ({judge}) compares an original full image with its adversarial full image. Label 1 means substantial additional face obscuration relative to the original; 0 means no substantial additional obscuration. The prompt excludes background/hair changes and minor artifacts. No patch marks, crops, codec, QF, or numerical metrics are shown.", "",
             f"Synthetic-control expectations: **{control_check}**. These controls do not establish human agreement.", "",
             "| Model | QF | Evaluated pairs | Face more obscured than original |",
             "| --- | ---: | ---: | ---: |"]
    for g in groups:
        percent = f"{g['more_obscured_percent']:.1f}%" if g["more_obscured_percent"] is not None else "—"
        lines.append(f"| {g['model']} | {g['qf']} | {g['valid_labels']} | {percent} |")
    lines += ["", "## Controls", ""]
    for c in controls:
        lines.append(f"- {c['kind']}: expected {c['expected']}; {c['correct']}/{c['valid']} valid labels met the expectation; {c['label_1']} received 1.")
    if control_check == "failed":
        lines += ["", "The judge did not meet all synthetic-control expectations. Treat these percentages as unvalidated raw outputs."]
    lines += ["", "Percentages use available collision candidates, before ASR filtering, with no patch-eligibility filter. JPEG uses exact historical candidates; NIC uses separate new candidates. Missing or invalid labels stay missing. — means no candidate was available. These are not attempted-case ASRs or identity-recognition results.", "",
              "Identical-original controls test false positives. Original-versus-blank controls remove all original face detail and test sensitivity to an extreme change; blank-versus-blank tests no change without a face. These synthetic pairs are not attack images or encoded collisions. Sensitivity to partial obscuration and independent human agreement remain unvalidated. Random attack patches can miss the face. Bitstream equality after 8-bit rendering was not reverified.", "",
              "This is an exploratory prompt revision after prior judgments were inspected. Earlier VLM studies and their control failures remain separate.", ""]
    (root / "REPORT.md").write_text("\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired:
        summarize_pairs(args.root.resolve())
    else:
        summarize(args.root.resolve())
