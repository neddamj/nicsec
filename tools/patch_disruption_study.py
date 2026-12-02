"""Prepare and report a blind, reference-based VLM patch-disruption study."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

from tools.face_visibility_vlm import TASKS


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def views(image, bbox):
    from PIL import Image, ImageDraw

    x, y, w, h = bbox
    marked = image.copy()
    ImageDraw.Draw(marked).rectangle((x-1, y-1, x+w, y+h), outline=(255, 0, 0), width=1)
    crop = image.crop((x, y, x+w, y+h)).resize((224, 224), Image.Resampling.NEAREST)
    return marked, crop


def save_views(image, bbox, directory, prefix):
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{prefix}_full.png", directory / f"{prefix}_patch.png"]
    for path, picture in zip(paths, views(image, bbox)):
        picture.save(path)
    return [str(p.resolve()) for p in paths]


def job(identifier, images):
    return {"id": identifier, "images": images,
            "expected_image_sha256": [sha256(Path(p)) for p in images]}


def prepare(comparison_path, output):
    import numpy as np
    import torch
    from PIL import Image

    output.mkdir(parents=True, exist_ok=False)
    source_dir = output / "run-source"
    source_dir.mkdir()
    for name in ("face_visibility_vlm.py", "patch_disruption_study.py"):
        shutil.copy2(Path(__file__).parent / name, source_dir / name)
    comparison = json.loads(comparison_path.read_text())
    originals, cases = {}, []
    source_cases = list(comparison["cases"])
    random.Random(17).shuffle(source_cases)
    for index, record in enumerate(source_cases):
        root = Path(record["candidate_directory"])
        tensor_path = root / "tensors.pt"
        replay = json.loads((root / "replay.json").read_text())
        if sha256(tensor_path) != replay["tensors_sha256"]:
            raise ValueError(f"Candidate tensors changed: {root}")
        tensors = torch.load(tensor_path, map_location="cpu", weights_only=True)
        bbox = list(map(int, tensors["patch_xywh"]))
        if bbox[2:] != [16, 16]:
            raise ValueError("Expected the frozen 16x16 patch")
        original_hash = hashlib.sha256(tensors["original"].numpy().tobytes()).hexdigest()
        case_id = record["case_id"]
        if case_id not in originals:
            original_id = f"original_{len(originals):03d}"
            array = tensors["original"].permute(1, 2, 0).numpy()
            picture = Image.fromarray(np.rint(array*255).astype(np.uint8))
            directory = output / "images" / original_id
            paths = save_views(picture, bbox, directory, "original")
            picture.save(directory / "original.png")
            originals[case_id] = {"id": original_id, "case_id": case_id, "bbox": bbox,
                                  "tensor_sha256": original_hash, "images": paths,
                                  "original_png": str((directory / "original.png").resolve())}
        original = originals[case_id]
        if original["tensor_sha256"] != original_hash or original["bbox"] != bbox:
            raise ValueError("Original image or patch differs across codecs")
        identifier = f"pair_{index:03d}"
        with Image.open(root / "adversarial.png") as handle:
            modified = handle.convert("RGB")
        expected = np.rint(tensors["adversarial"].permute(1, 2, 0).numpy()*255).astype(np.uint8)
        if not np.array_equal(np.asarray(modified), expected):
            raise ValueError("Adversarial rendering does not match saved tensors")
        paths = save_views(modified, bbox, output / "images" / identifier, "modified")
        images = [original["images"][0], paths[0], original["images"][1], paths[1]]
        cases.append({"id": identifier, "case_id": case_id, "original_id": original["id"],
                      "experiment_name": record["experiment_name"], "model": record["model"],
                      "qf": record["qf"], "candidate_policy": record["candidate_policy"],
                      "images": images, "tensors_sha256": replay["tensors_sha256"]})
    eligibility_jobs = [job(o["id"], o["images"]) for o in originals.values()]
    plan = {"comparison": str(comparison_path.resolve()), "comparison_sha256": sha256(comparison_path),
            "originals": list(originals.values()), "cases": cases, "groups": comparison["groups"],
            "eligibility_prompt": TASKS["patch_eligibility"]["prompt"],
            "disruption_prompt": TASKS["patch_disruption"]["prompt"],
            "rendering": "Round-to-nearest uint8 RGB; 1-pixel red outline outside patch; 16x16 crops enlarged to 224x224 with nearest-neighbor interpolation.",
            "selection": "Eligibility uses original images only; one shared label per case across every codec/QF.",
            "seed": 17, "candidate_source": "Exact historical JPEG candidates; separately authorized new NIC candidates.",
            "source_sha256": {p.name: sha256(p) for p in source_dir.glob("*.py")}}
    write_json(output / "plan.json", plan)
    write_json(output / "eligibility-jobs.json", eligibility_jobs)


def label_for(output, directory, entry, task, field):
    path = output / directory / f"{entry['id']}.json"
    if not path.exists():
        return None
    label = json.loads(path.read_text())
    if label["task"] != task or label["image_sha256"] != entry["expected_image_sha256"]:
        raise ValueError(f"Wrong task or images for {entry['id']}")
    return label[field] if label["status"] == "success" and label[field] in (0, 1) else None


def select(output):
    import numpy as np
    from PIL import Image

    plan = json.loads((output / "plan.json").read_text())
    entries = json.loads((output / "eligibility-jobs.json").read_text())
    eligibility = {e["id"]: label_for(output, "eligibility", e, "patch_eligibility", "patch_eligible") for e in entries}
    if any(v is None for v in eligibility.values()):
        raise ValueError("Finish original-only eligibility assessment before comparison")
    hashes = {p.name: sha256(p) for p in (output / "eligibility").glob("*.json")}
    write_json(output / "eligibility-frozen.json", {"labels": eligibility, "files_sha256": hashes})
    selected = [c for c in plan["cases"] if eligibility[c["original_id"]] == 1]
    jobs = [job(c["id"], c["images"]) for c in selected]
    controls = []
    rng = np.random.default_rng(17)
    for original in plan["originals"]:
        if eligibility[original["id"]] != 1:
            continue
        paths = original["images"]
        identifier = f"identical_{original['id']}"
        jobs.append(job(identifier, [paths[0], paths[0], paths[1], paths[1]]))
        controls.append({"id": identifier, "kind": "identical", "expected": 0})
        with Image.open(original["original_png"]) as handle:
            array = np.array(handle.convert("RGB"))
        x, y, w, h = original["bbox"]
        patch = array[y:y+h, x:x+w].copy().reshape(-1, 3)
        array[y:y+h, x:x+w] = patch[rng.permutation(w*h)].reshape(h, w, 3)
        identifier = f"scrambled_{original['id']}"
        modified = save_views(Image.fromarray(array), original["bbox"], output / "images" / identifier, "modified")
        jobs.append(job(identifier, [paths[0], modified[0], paths[1], modified[1]]))
        controls.append({"id": identifier, "kind": "synthetic_pixel_permutation", "expected": 1})
    write_json(output / "comparison-jobs.json", jobs)
    write_json(output / "controls.json", controls)
    sample = list(selected)
    random.Random(17).shuffle(sample)
    sample = sample[:20]
    write_json(output / "human-review-key.json", [{"review_id": f"review_{i:02d}", "pair_id": c["id"],
               "model": c["model"], "qf": c["qf"]} for i, c in enumerate(sample)])
    with (output / "human-review.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_id", "human_patch_disrupted_0_or_1", "notes"])
        writer.writerows((f"review_{i:02d}", "", "") for i in range(len(sample)))
    lines = ["# Blind human review", "", plan["disruption_prompt"], "",
             "Enter labels in human-review.csv. Review the original full image, modified full image, original enlarged patch, and modified enlarged patch, in that order. Do not open the answer key before annotation.", ""]
    for i, case in enumerate(sample):
        lines += [f"## review_{i:02d}", ""]
        for caption, path in zip(TASKS["patch_disruption"]["image_labels"], case["images"]):
            relative = str(Path(path).relative_to(output.resolve()))
            lines += [caption, "", f"![{caption}]({relative})", ""]
    (output / "HUMAN_REVIEW.md").write_text("\n".join(lines))


def report(output):
    plan = json.loads((output / "plan.json").read_text())
    frozen = json.loads((output / "eligibility-frozen.json").read_text())
    for name, digest in frozen["files_sha256"].items():
        if sha256(output / "eligibility" / name) != digest:
            raise ValueError("Frozen eligibility labels changed")
    jobs = {e["id"]: e for e in json.loads((output / "comparison-jobs.json").read_text())}
    labels = {k: label_for(output, "labels", e, "patch_disruption", "patch_disrupted") for k, e in jobs.items()}
    cases, groups = [], []
    for case in plan["cases"]:
        eligible = frozen["labels"][case["original_id"]] == 1
        cases.append({k: case[k] for k in ("id", "case_id", "model", "qf", "candidate_policy")} |
                     {"eligible": eligible, "patch_disrupted": labels.get(case["id"]) if eligible else None})
    for group in plan["groups"]:
        subset = [c for c in cases if (c["model"], c["qf"]) == (group["model"], group["qf"])]
        eligible = [c for c in subset if c["eligible"]]
        valid = [c for c in eligible if c["patch_disrupted"] is not None]
        n = len(valid)
        disrupted = sum(c["patch_disrupted"] == 1 for c in valid)
        groups.append({"model": group["model"], "qf": group["qf"], "available_collisions": len(subset),
                       "eligible": len(eligible), "ineligible": len(subset)-len(eligible),
                       "valid_labels": n, "missing_or_invalid": len(eligible)-n,
                       "disrupted": disrupted, "disrupted_percent": 100*disrupted/n if n else None})
    controls = []
    for kind in ("identical", "synthetic_pixel_permutation"):
        selected = [c for c in json.loads((output / "controls.json").read_text()) if c["kind"] == kind]
        valid = [c for c in selected if labels[c["id"]] is not None]
        controls.append({"kind": kind, "planned": len(selected), "valid": len(valid),
                         "expected_label": 0 if kind == "identical" else 1,
                         "label_1": sum(labels[c["id"]] == 1 for c in valid),
                         "correct": sum(labels[c["id"]] == c["expected"] for c in valid)})
    result = {"status": "complete" if all(v is not None for v in labels.values()) else "partial",
              "eligible_originals": sum(v == 1 for v in frozen["labels"].values()),
              "originals": len(frozen["labels"]), "groups": groups, "controls": controls,
              "cases": cases, "human_validation": "Pending independent human labels; blind sample packet prepared."}
    controls_complete = all(c["valid"] == c["planned"] and c["planned"] > 0 for c in controls)
    result["control_validation"] = (
        "pending" if not controls_complete else
        "passed" if all(c["correct"] == c["valid"] for c in controls) else "failed"
    )
    result["report_generator_sha256"] = sha256(Path(__file__))
    write_json(output / "report.json", result)
    with (output / "cases.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    lines = ["# Reference-based VLM patch-disruption study", "",
             f"Evaluator control validation: **{result['control_validation']}**. Completion means that labels were generated, not that the evaluator was validated.", "",
             f"Eligible original patches: {result['eligible_originals']}/{result['originals']}. Eligibility was frozen from originals only, once per case across codecs.", "",
             "The pinned Qwen2.5-VL-3B evaluator sees marked original and modified full images plus enlarged matching patches. Label 1 means original patch structure substantially disrupted; label 0 means still discernible. No codec, QF, or metric values appear in model inputs.", "",
             "| Model | QF | Available collisions | Eligible | Evaluated | Patch disrupted (%) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        percent = f"{g['disrupted_percent']:.1f}%" if g["disrupted_percent"] is not None else "—"
        lines.append(f"| {g['model']} | {g['qf']} | {g['available_collisions']} | {g['eligible']} | {g['valid_labels']} | {percent} |")
    lines += ["", "## Controls", ""]
    for c in controls:
        lines.append(f"- {c['kind']}: expected label {c['expected_label']}; {c['correct']}/{c['valid']} valid labels matched that expectation.")
    if result["control_validation"] == "failed":
        lines += ["", "The evaluator did not meet all control expectations. Do not present these percentages as validated masking rates. Independent review is needed for both eligibility and disruption labels."]
    lines += ["", "Percentages are conditional on available collision candidates and original-only patch eligibility. They are not attempted-case ASRs. JPEG uses exact historical candidates; NIC uses separate new candidates. Missing or invalid labels do not become 0. — means no evaluated eligible candidate.", "",
              "Synthetic controls permute RGB pixels inside the patch and preserve the rest of the image. These are evaluator checks and are not encoded collisions. Enlargement adds no image detail. The current patches are not face annotations; this task does not measure face or identity concealment. Encoded equality after 8-bit rendering was not reverified.", "",
              "The prompt was fixed before this study. This is an exploratory follow-up on previously inspected images. Independent human validation remains pending; a blind 20-case sample and CSV are in HUMAN_REVIEW.md and human-review.csv.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "select", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.comparison.resolve(), args.output.resolve())
    elif args.command == "select":
        select(args.output.resolve())
    else:
        report(args.output.resolve())
