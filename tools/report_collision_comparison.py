"""Report collision comparisons with PSNR computed after pooling squared errors."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pooled_psnr(squared_error_sum, channel_values):
    if channel_values == 0:
        return None
    if squared_error_sum == 0:
        return math.inf
    return -10 * math.log10(squared_error_sum/channel_values)


def report(quality_path, rates_path, dists_path, output):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    quality = json.loads(quality_path.read_text())
    rates = json.loads(rates_path.read_text())
    dists = json.loads(dists_path.read_text())
    assert dists["status"] == "complete"
    totals = {}
    evidence = []
    for case in quality["cases"]:
        directory = Path(case["candidate_directory"])
        state = json.loads((directory / "replay.json").read_text())
        tensor_path = directory / "tensors.pt"
        digest = sha256(tensor_path)
        if digest != state["tensors_sha256"]:
            raise ValueError(f"Candidate tensors changed: {directory}")
        tensors = torch.load(tensor_path, map_location="cpu", weights_only=True)
        original = tensors["original"].numpy().astype(np.float64)
        adversarial = tensors["adversarial"].numpy().astype(np.float64)
        if original.shape != adversarial.shape or original.shape != (3, 256, 256):
            raise ValueError("Expected matching 256x256 RGB inputs")
        if not (np.isfinite(original).all() and np.isfinite(adversarial).all()
                and original.min() >= 0 and original.max() <= 1
                and adversarial.min() >= 0 and adversarial.max() <= 1):
            raise ValueError("PSNR inputs must be finite and in [0,1]")
        x, y, w, h = map(int, tensors["patch_xywh"])
        if (w, h) != (16, 16) or x < 0 or y < 0 or x+w > 256 or y+h > 256:
            raise ValueError("Expected the frozen 16x16 patch")
        delta = adversarial-original
        patch = delta[:, y:y+h, x:x+w]
        row = {"model": case["model"], "qf": case["qf"], "case_id": case["case_id"],
               "experiment_name": case["experiment_name"], "tensors_sha256": digest,
               "candidate_policy": case["candidate_policy"],
               "patch_squared_error_sum": float(np.sum(patch*patch, dtype=np.float64)),
               "patch_channel_values": patch.size,
               "image_squared_error_sum": float(np.sum(delta*delta, dtype=np.float64)),
               "image_channel_values": delta.size}
        evidence.append(row)
        key = case["model"], case["qf"]
        total = totals.setdefault(key, {"cases": 0, "patch_squared_error_sum": 0.,
            "patch_channel_values": 0, "image_squared_error_sum": 0., "image_channel_values": 0})
        total["cases"] += 1
        for field in ("patch_squared_error_sum", "patch_channel_values", "image_squared_error_sum", "image_channel_values"):
            total[field] += row[field]
    rows, pooling = [], []
    lines = ["# JPEG and NIC collision comparison", "",
             "PSNR is calculated from squared errors pooled across evaluated collision images, separately for patches and whole images. It is not an average of per-image dB values. RGB inputs are normalized to [0,1], with peak 1; errors are accumulated in float64. PSNR is in dB. SSIM, LPIPS, DISTS, and bpp are arithmetic means.", "",
             "Rates and bitrate use the original trials. NIC quality metrics use the separate new-candidate study; JPEG uses exact historical candidates. Quality summaries include evaluated collisions before ASR filtering. These data sources are distinct.", "",
             "ASR still uses per-image conditions: exact equality of all encoded streams AND patch PSNR <=20 dB AND patch SSIM <=0.2 AND image PSNR >=21 dB AND image SSIM >=0.5. Threshold selection was exploratory. Changing the summary PSNR aggregation does not change those per-image conditions or ASR.", "",
             "| Model | QF | Mean bpp | Exact match rate | ASR | Patch PSNR | Patch SSIM | Patch LPIPS | Patch DISTS | Image PSNR | Image SSIM | Image LPIPS | Image DISTS |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in quality["groups"]:
        key = group["model"], group["qf"]
        rate = next(g for g in rates["groups"] if (g["model"], g["qf"]) == key)
        ds = next(g for g in dists["groups"] if (g["model"], g["qf"]) == key)
        total = totals.get(key, {"cases": 0, "patch_squared_error_sum": 0., "patch_channel_values": 0,
                                "image_squared_error_sum": 0., "image_channel_values": 0})
        assert total["cases"] == group["lpips_completed"] == ds["n"]
        pooling.append({"model": key[0], "qf": key[1], **total})
        trials = [r for r in rates["records"] if (r["model_label"], r["qf"]) == key]
        successes = sum(r["full_payload_collision"] and r["patch_psnr"] <= 20 and r["patch_ssim"] <= .2
                        and r["whole_image_psnr"] >= 21 and r["whole_image_ssim"] >= .5 for r in trials)
        q = group["candidate_quality"]
        row = {"model": key[0], "qf": key[1], "mean_bpp": rate["original_bpp"]["mean"],
               "exact_match_percent": 100*rate["exact_equal"]/rate["completed"],
               "asr_percent": 100*successes/len(trials),
               "patch_psnr": pooled_psnr(total["patch_squared_error_sum"], total["patch_channel_values"]),
               "patch_ssim": q["patch_ssim"]["mean"], "patch_lpips": group["patch_lpips"]["mean"],
               "patch_dists": ds["patch_dists"]["mean"],
               "image_psnr": pooled_psnr(total["image_squared_error_sum"], total["image_channel_values"]),
               "image_ssim": q["whole_image_ssim"]["mean"], "image_lpips": group["whole_image_lpips"]["mean"],
               "image_dists": ds["image_dists"]["mean"]}
        rows.append(row)
        cells = []
        for field, value in row.items():
            if value is None:
                cells.append("—")
            elif field == "model":
                cells.append(value)
            elif field == "qf":
                cells.append(str(value))
            elif field.endswith("percent"):
                cells.append(f"{value:.0f}%")
            else:
                cells.append(f"{value:.2f}" if field.endswith("psnr") else f"{value:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "JPEG quality uses 45 and 28 candidates at QF1 and QF2. FP-GDN uses 50, 50, and 49 candidates at QF1/3/6; SH uses 47 and 21 at QF1/3. Missing candidates are not assigned zero error. — means no collision candidate was available.", "",
              "Metrics compare original and adversarial inputs before decoding and 8-bit rounding. LPIPS and DISTS patch inputs are enlarged from 16x16 to 64x64; PSNR and SSIM use the original 16x16 patches. Whole images are 256x256. Higher LPIPS or DISTS means greater difference. JPEG is the local DiffJPEG/zlib pipeline.", ""]
    output.mkdir(parents=True, exist_ok=True)
    data = {"groups": rows, "psnr_aggregation": "10*log10(1 / (sum_squared_errors / count_pixel_channel_values))",
            "psnr_pooling": pooling, "cases": evidence,
            "source_sha256": {str(p): sha256(p) for p in (quality_path, rates_path, dists_path)},
            "report_generator_sha256": sha256(Path(__file__))}
    (output / "COMPARISON.md").write_text("\n".join(lines))
    (output / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--rates", type=Path, required=True)
    parser.add_argument("--dists", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.quality.resolve(), args.rates.resolve(), args.dists.resolve(), args.output.resolve())
