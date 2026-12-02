"""Sweep explicit quality thresholds over saved exact-collision observations."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

from .bitrate import file_sha256, write_json


FAMILY_AXES = {
    "joint": ("patch_psnr_max", "patch_ssim_max", "image_psnr_min", "image_ssim_min"),
    "psnr": ("patch_psnr_max", "image_psnr_min"),
    "ssim": ("patch_ssim_max", "image_ssim_min"),
}
METRIC_NAMES = {
    "patch_psnr_max": ("patch_psnr", "patch_psnr_adv_tgt"),
    "patch_ssim_max": ("patch_ssim", "patch_ssim_adv_tgt"),
    "image_psnr_min": ("whole_image_psnr", "whole_psnr_adv_tgt"),
    "image_ssim_min": ("whole_image_ssim", "whole_ssim_adv_tgt"),
}
TIE_BREAK = "lowest patch PSNR ceiling, then lowest patch SSIM ceiling, then highest image PSNR floor, then highest image SSIM floor; omit unused axes"


def threshold_grid(config, family):
    if family not in FAMILY_AXES:
        raise ValueError(f"unsupported threshold family: {family}")
    axes = FAMILY_AXES[family]
    values = []
    for axis in axes:
        candidates = config["axes"].get(axis)
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"threshold grid requires a non-empty {axis} list")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               or v < 0 or ("ssim" in axis and v > 1) for v in candidates):
            raise ValueError(f"invalid threshold values for {axis}")
        values.append(sorted(set(candidates), reverse=axis.endswith("_min")))
    return [dict(zip(axes, point)) for point in itertools.product(*values)]


def metric_value(record, axis):
    key = METRIC_NAMES[axis][record["attack"] == "patch-swap"]
    value = record.get(key)
    # The saved report represents infinite PSNR values as strings in strict JSON.
    if value in ("inf", "-inf"):
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        raise ValueError(f"missing or invalid colliding-candidate metric: {record.get('experiment_name')} {key}")
    if "ssim" in axis and not 0 <= value <= 1:
        raise ValueError(f"SSIM must be in [0, 1]: {key}")
    return value


def passes_thresholds(record, thresholds):
    if record.get("status") != "success" or type(record.get("full_payload_collision")) is not bool:
        raise ValueError("ASR requires completed cases with an observed full-payload equality result")
    if not record["full_payload_collision"]:
        return False
    for axis, threshold in thresholds.items():
        value = metric_value(record, axis)
        if axis.endswith("_max") and value > threshold:
            return False
        if axis.endswith("_min") and value < threshold:
            return False
    return True


def sweep(records, config, family):
    """Select one common rule on pooled masking trials; retain all group results."""
    if not records or not any(r["attack"] == "patch-scramble" for r in records):
        raise ValueError("threshold selection requires masking cases")
    grid = threshold_grid(config, family)
    group_keys = list(dict.fromkeys((r["group"], r["level"]) for r in records))
    groups = {key: [r for r in records if (r["group"], r["level"]) == key] for key in group_keys}
    masked = [r for r in records if r["attack"] == "patch-scramble"]
    for record in records:
        # Validate observations and all required metrics even when the first tested gate fails.
        if record.get("status") != "success" or type(record.get("full_payload_collision")) is not bool:
            raise ValueError("incomplete, failed, or unobserved cases cannot be assigned an ASR")
        if record["full_payload_collision"]:
            for axis in FAMILY_AXES[family]:
                metric_value(record, axis)
    points = []
    maxima = {key: {"successes": -1, "maximizer_count": 0} for key in group_keys}
    best = {"successes": -1, "maximizer_count": 0}
    for index, thresholds in enumerate(grid):
        counts = {key: sum(passes_thresholds(r, thresholds) for r in rows) for key, rows in groups.items()}
        successes = sum(counts[key] for key in group_keys if groups[key][0]["attack"] == "patch-scramble")
        points.append({"index": index, "thresholds": thresholds, "masking_successes": successes, "groups": counts})
        if successes > best["successes"]:
            best = {"successes": successes, "index": index, "thresholds": thresholds, "maximizer_count": 1}
        elif successes == best["successes"]:
            best["maximizer_count"] += 1
        for key, count in counts.items():
            if count > maxima[key]["successes"]:
                maxima[key] = {"successes": count, "thresholds": thresholds, "maximizer_count": 1}
            elif count == maxima[key]["successes"]:
                maxima[key]["maximizer_count"] += 1
    selected = points[best["index"]]
    result_groups = []
    for key, rows in groups.items():
        equal = sum(r["full_payload_collision"] for r in rows)
        own = maxima[key]
        count = selected["groups"][key]
        assert 0 <= count <= own["successes"] <= equal <= len(rows)
        result_groups.append({"group": key[0], "level": key[1], "attack": rows[0]["attack"],
                              "dataset": rows[0]["dataset"], "qf": rows[0]["qf"], "attempted": len(rows),
                              "exact_equal_count": equal, "exact_equality_rate": equal / len(rows),
                              "successes_at_common_thresholds": count, "asr_at_common_thresholds": count / len(rows),
                              "maximum_asr": own["successes"] / len(rows), **own})
    return {"family": family, "grid_size": len(grid), "selection_scope": "all masking case-quality trials",
            "selection_count": len(masked), "maximum_masking_asr": best["successes"] / len(masked),
            "selected": best, "groups": result_groups, "points": points}


def format_percent(value):
    return f"{100 * value:.2f}%"


def run_analysis(comparison_path, paper_path, thresholds_path, output):
    comparison = json.loads(Path(comparison_path).read_text())
    paper = json.loads(Path(paper_path).read_text())
    config = json.loads(Path(thresholds_path).read_text())
    families = config.get("families")
    if not isinstance(families, list) or not families or len(families) != len(set(families)):
        raise ValueError("families must be a non-empty list without duplicates")
    analyses = [sweep(comparison["records"], config, family) for family in families]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    public_analyses = [{k: v for k, v in a.items() if k != "points"} for a in analyses]
    report = {"schema_version": 1, "comparison_sha256": file_sha256(comparison_path),
              "paper_reference_sha256": file_sha256(paper_path), "threshold_config_sha256": file_sha256(thresholds_path),
              "threshold_config": config, "tie_break": TIE_BREAK, "analyses": public_analyses,
              "limitations": [
                  "Thresholds are selected and evaluated on the same saved cases. Maxima are exploratory, not independent validation.",
                  "Relaxing patch ceilings or image floors cannot decrease ASR. The maximum can accept almost unchanged patches.",
                  "These quality gates are user-requested numerical rules, not thresholds specified by the paper or a semantic classifier.",
                  "Masking uses the saved selected candidate. Earlier candidates not retained in the result cannot be tested.",
                  "Swapping uses metrics against the original image. A low-quality original patch does not establish the requested replacement.",
                  "NIC equality is claimed for all reported pairs. Attempted-case equality rates and threshold ASRs cannot be recovered from published means and standard deviations.",
              ]}
    write_json(output / "asr.json", report)
    write_json(output / "thresholds.json", config)
    with (output / "threshold_sweep.csv").open("w", newline="") as handle:
        fields = ["family", "index", *METRIC_NAMES, "group", "level", "attempted", "successes", "asr",
                  "global_masking_successes", "global_masking_asr", "global_maximum", "selected_common_rule"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for analysis in analyses:
            by_key = {(g["group"], g["level"]): g for g in analysis["groups"]}
            for point in analysis["points"]:
                for key, count in point["groups"].items():
                    writer.writerow({"family": analysis["family"], "index": point["index"], **point["thresholds"],
                                     "group": key[0], "level": key[1], "attempted": by_key[key]["attempted"],
                                     "successes": count, "asr": count / by_key[key]["attempted"],
                                     "global_masking_successes": point["masking_successes"],
                                     "global_masking_asr": point["masking_successes"] / analysis["selection_count"],
                                     "global_maximum": point["masking_successes"] == analysis["selected"]["successes"],
                                     "selected_common_rule": point["index"] == analysis["selected"]["index"]})
    lines = ["# Exact equality rates and exploratory ASR", "", *[f"- {text}" for text in report["limitations"]], "",
             "The denominator includes every completed case in each row, including noncollisions. All gates use inclusive inequalities.", ""]
    for analysis in analyses:
        lines += [f"## {analysis['family']} threshold sweep", "",
                  f"Tested {analysis['grid_size']} threshold combinations. The common rule maximizes pooled masking ASR across {analysis['selection_count']} trials.", "",
                  f"Selected thresholds: `{json.dumps(analysis['selected']['thresholds'])}`.", "",
                  f"Maximum pooled masking ASR: **{format_percent(analysis['maximum_masking_asr'])}**. "
                  f"Tied maximizers: {analysis['selected']['maximizer_count']}. Tie rule: {TIE_BREAK}.", "",
                  "| Attack / dataset | Level | QF | Exact equality | Equality rate | ASR at common rule | Row maximum ASR |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for g in analysis["groups"]:
            lines.append(f"| {g['attack']} / {g['dataset']} | {g['level']} | {g['qf']} | "
                         f"{g['exact_equal_count']}/{g['attempted']} | {format_percent(g['exact_equality_rate'])} | "
                         f"{format_percent(g['asr_at_common_thresholds'])} | {format_percent(g['maximum_asr'])} |")
    primary = analyses[0]
    summaries = {(s["group"], s["level"]): s for s in comparison["summaries"]}
    groups = {(g["group"], g["level"]): g for g in primary["groups"]}
    table_rows = []
    metrics = ("patch_psnr", "whole_image_psnr", "patch_ssim", "whole_image_ssim")
    lines += ["", "## Paper masking tables with updated JPEG rows", "",
              f"ASR columns below use the common `{primary['family']}` rule. NIC metrics remain the published values.", "",
              "The NIC 100% values apply to reported pairs only. The attempted-case rates and ASRs are unavailable.", ""]
    for level, quality in (("low", 1), ("medium", 3), ("high", 6)):
        lines += ["", f"### {level}: nominal NIC QF{quality}", "",
                  "| Model | QF | Equality over all attempts | Equality over reported pairs | ASR at common rule | Patch PSNR | Image PSNR | Patch SSIM | Image SSIM |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for reference in paper["masking"]:
            if reference["nic_quality"] != quality:
                continue
            row = {"model": reference["model"], "quality": quality, "level": level,
                   "reference_kind": "published_summary", "exact_attempt_rate": None,
                   "reported_pair_equality_rate": 1.0, "asr_at_common_rule": None}
            for metric in metrics:
                row[f"{metric}_mean"] = reference[metric]["mean"]
                row[f"{metric}_std"] = reference[metric]["std"]
            table_rows.append(row)
            cells = [f"{reference[m]['mean']:.2f} ± {reference[m]['std']:.2f}" for m in metrics]
            lines.append(f"| {reference['model']} | {quality} | unavailable | 100% (paper claim) | unavailable | " + " | ".join(cells) + " |")
        for key, g in groups.items():
            if g["attack"] != "patch-scramble" or g["level"] != level:
                continue
            summary = summaries[key]
            row = {"model": f"JPEG–{g['dataset']}", "quality": g["qf"], "level": level,
                   "reference_kind": "new_measurement", "exact_attempt_rate": g["exact_equality_rate"],
                   "reported_pair_equality_rate": None, "asr_at_common_rule": g["asr_at_common_thresholds"],
                   "equal_count": g["exact_equal_count"], "attempted": g["attempted"], "mean_bpp": summary["mean_bpp"]}
            cells = []
            for metric in metrics:
                d = summary["collision_metrics"][metric]
                row[f"{metric}_mean"], row[f"{metric}_std"] = d["mean"], d["std"]
                digits = 4 if "psnr" in metric else 5
                cells.append("unavailable" if d["mean"] is None else f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}" if d["std"] is not None else f"{d['mean']:.{digits}f} (one case)")
            table_rows.append(row)
            lines.append(f"| JPEG–{g['dataset']} | {g['qf']} | {format_percent(g['exact_equality_rate'])} "
                         f"({g['exact_equal_count']}/{g['attempted']}) | — | {format_percent(g['asr_at_common_thresholds'])} | " + " | ".join(cells) + " |")
    with (output / "paper_tables.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for row in table_rows for k in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_rows)
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("comparison", "paper-reference", "thresholds", "output"):
        parser.add_argument(f"--{flag}", required=True)
    args = parser.parse_args(argv)
    report = run_analysis(args.comparison, args.paper_reference, args.thresholds, args.output)
    print(json.dumps(report["analyses"], indent=2))


if __name__ == "__main__":
    main()
