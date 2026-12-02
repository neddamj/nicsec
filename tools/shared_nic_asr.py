"""Report all four NICs with one fixed, grid-optimal quality rule."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from nicsec import asr
from nicsec.bitrate import file_sha256, write_json
from nicsec.nic_study import collect_records
from nicsec.study_statistics import proportion


def shared_thresholds(config):
    """The least restrictive corner maximizes every row for any observed data."""
    asr.threshold_grid(config, "joint")  # Validate the approved axes.
    return {axis: (max if axis.endswith("_max") else min)(config["axes"][axis])
            for axis in asr.FAMILY_AXES["joint"]}


def summarize(records, thresholds):
    groups = []
    for model, qf in dict.fromkeys((r["model_label"], r["qf"]) for r in records):
        rows = [r for r in records if (r["model_label"], r["qf"]) == (model, qf)]
        done = [r for r in rows if r["status"] == "success"]
        equal = sum(r["full_payload_collision"] for r in done)
        passed = sum(asr.passes_thresholds(r, thresholds) for r in done)
        complete = len(done) == len(rows)
        groups.append({"model": model, "qf": qf, "planned": len(rows), "completed": len(done),
                       "failed": sum(r["status"] == "failed" for r in rows),
                       "exact_equal": equal, "asr_successes": passed,
                       "final_asr": passed / len(rows) if complete else None,
                       "observed_asr": proportion(passed, len(done)) if done else None,
                       "observed_equality": proportion(equal, len(done)) if done else None,
                       "planned_asr_bounds": [passed / len(rows),
                                              (passed + len(rows) - len(done)) / len(rows)]})
    return groups


def report(plans, output, verify_grid=False):
    records, inputs = [], []
    config = None
    seen = set()
    for plan in plans:
        plan = Path(plan).resolve()
        study = json.loads(plan.read_text())
        grid = json.loads((plan.parent / "thresholds.json").read_text())
        if config is not None and grid != config:
            raise ValueError("all studies must use the same approved grid")
        config = grid
        rows = collect_records(study, plan.parent.parent / "masking")
        for row in rows:
            key = (row["model_key"], row["case_id"], row["qf"])
            if key in seen:
                raise ValueError(f"duplicate model/case/quality: {key}")
            seen.add(key)
        records.extend(rows)
        inputs.append({"path": str(plan), "sha256": file_sha256(plan)})
    thresholds = shared_thresholds(config)
    groups = summarize(records, thresholds)
    done = [r for r in records if r["status"] == "success"]
    result = {"updated_at": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
              "thresholds": thresholds, "groups": groups, "records": records,
              "selection": "Least restrictive approved grid point; simultaneously maximizes every NIC row. JPEG excluded.",
              "status": "complete" if len(done) == len(records) else "partial",
              "limitations": [
                  "This rule maximizes numerical ASR; it does not establish semantic masking or high visual quality.",
                  "Incomplete rows show observed-case rates and bounds, not final planned-cohort ASRs.",
                  "A time-limited completed subset may depend on run time. Wilson intervals are descriptive only.",
                  "Qualities repeat the same images. Counts across qualities are not independent image samples.",
                  "Bitrates are measured, not assumed matched. Equality is for the saved floating-point candidate.",
              ]}
    if verify_grid:
        sweep = asr.sweep(done, config, "joint")
        actual = sum(asr.passes_thresholds(r, thresholds) for r in done)
        if actual != sweep["selected"]["successes"]:
            raise AssertionError("shared rule does not reach the grid maximum")
        maxima = {(g["group"], g["qf"]): g["successes"] for g in sweep["groups"]}
        if any(sum(asr.passes_thresholds(r, thresholds) for r in done
                   if (r["group"], r["qf"]) == key) != count for key, count in maxima.items()):
            raise AssertionError("shared rule does not reach each row maximum")
        result["grid_verification"] = {k: v for k, v in sweep.items() if k != "points"}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # collect_records can include infinite PSNR, represented as strings in saved JSON.
    def safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [safe(v) for v in value]
        return value
    write_json(output / "report.json", safe(result))
    lines = ["# Shared NIC ASR", "", f"Updated: {result['updated_at']}", "",
             f"One rule for every model and QF: `{json.dumps(thresholds)}`.", "",
             "Increasing patch ceilings or decreasing image floors cannot remove a successful attack. "
             "This corner of the approved grid therefore maximizes every row, pooled ASR, and mean model ASR. "
             "The same rule remains optimal when new results arrive. Tighter tied maxima are not substituted.", "",
             *[f"- {s}" for s in result["limitations"]], "",
             "| Model | QF | Completed / planned | Exact equality | Shared-rule successes | Observed ASR [95% Wilson CI] | Final cohort ASR |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for g in groups:
        p = g["observed_asr"]
        observed = "unavailable" if p is None else f"{100*p['rate']:.1f}% [{100*p['ci95_low']:.1f}%, {100*p['ci95_high']:.1f}%]"
        final = "pending" if g["final_asr"] is None else f"{100*g['final_asr']:.1f}%"
        lines.append(f"| {g['model']} | {g['qf']} | {g['completed']}/{g['planned']} | "
                     f"{g['exact_equal']}/{g['completed']} | {g['asr_successes']}/{g['completed']} | {observed} | {final} |")
    lines += ["", "## Definition", "",
              r"For model $m$, quality $q$, and $N$ evaluated cases, let $E_i=\mathbf{1}\{B_{m,q}(x_i^{adv})=B_{m,q}(x_i)\}$. "
              "B includes every encoded stream and its boundaries, under the same encoder settings.", "",
              r"Let $P_i^p,S_i^p$ be patch PSNR and SSIM, and $P_i^I,S_i^I$ be whole-image PSNR and SSIM. "
              "Each metric compares the saved adversarial image with its original, before decoding. Whole-image metrics include the patch.", "",
              r"$$\mathrm{ASR}_{m,q}(a,b,c,d)=\frac{1}{N}\sum_{i=1}^N E_i\," 
              r"\mathbf{1}\{P_i^p\leq a\}\mathbf{1}\{S_i^p\leq b\}" 
              r"\mathbf{1}\{P_i^I\geq c\}\mathbf{1}\{S_i^I\geq d\}.$$", "",
              "N includes all evaluated cases, including noncollisions. Multiply by 100 for percent. "
              "Missing or interrupted trials are unobserved; they are not counted as attack failures. "
              "For K successes among n observed cases in an N-case plan, the final ASR is bounded by K/N and (K+N-n)/N.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-grid", action="store_true")
    args = parser.parse_args()
    result = report(args.plan, args.output, args.verify_grid)
    print(json.dumps({"status": result["status"], "thresholds": result["thresholds"], "groups": result["groups"]}))
