"""Paired inference for the frozen FP-GDN/SH versus JPEG comparison."""
from scipy.stats import binomtest

from .asr import passes_thresholds


ANALYSIS_PLAN = {
    "unit": "One frozen CelebA image; qualities are repeated measurements, not additional independent images.",
    "primary_outcome": "Exact equality of every encoded stream for the saved selected candidate.",
    "secondary_outcome": "Equality plus the previously frozen JPEG PSNR/SSIM rule; this is not semantic success.",
    "test": "Two-sided exact paired McNemar test against the same-image, same-level JPEG observations.",
    "multiplicity": "Holm correction across both outcomes, two models, and three qualities: 12 comparisons.",
    "alpha": 0.05,
    "interval": "95% marginal Wilson intervals; these are descriptive, not simultaneous intervals.",
    "exploratory": "New threshold-grid maxima receive no confirmatory significance claim.",
    "limitations": "The sample is the existing frozen cohort, not a new independent holdout. Some outcomes and the JPEG-selected rule were already observed. Inference is conditional on this cohort and fixed protocol.",
}


def proportion(successes, n):
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("a proportion requires observations and a valid success count")
    interval = binomtest(successes, n).proportion_ci(confidence_level=0.95, method="wilson")
    return {"successes": successes, "n": n, "rate": successes / n,
            "ci95_low": float(interval.low), "ci95_high": float(interval.high)}


def holm(pvalues):
    """Return adjusted p-values in input order."""
    adjusted = [None] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=lambda i: pvalues[i])):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def paired_report(records, fixed_thresholds):
    """Reject unpaired/incomplete cases instead of changing the denominator."""
    jpeg = {}
    neural = {}
    for record in records:
        if record["status"] != "success" or type(record.get("full_payload_collision")) is not bool:
            raise ValueError("paired inference requires every planned observation")
        if record.get("compressor") == "jpeg":
            key = (record["case_id"], record["level"])
            if key in jpeg:
                raise ValueError("duplicate JPEG case/level")
            jpeg[key] = record
        else:
            key = (record["model_key"], record["level"])
            cases = neural.setdefault(key, {})
            if record["case_id"] in cases:
                raise ValueError("duplicate NIC case/level")
            cases[record["case_id"]] = record
    results = []
    for (model, level), cases in neural.items():
        references = {case_id: r for (case_id, lev), r in jpeg.items() if lev == level}
        if cases.keys() != references.keys():
            raise ValueError("NIC and JPEG must use identical case sets at each level")
        for outcome in ("exact_equality", "frozen_rule_asr"):
            def passed(row):
                return row["full_payload_collision"] if outcome == "exact_equality" else passes_thresholds(row, fixed_thresholds)
            pairs = [(passed(row), passed(references[case_id])) for case_id, row in cases.items()]
            nic_only = sum(a and not b for a, b in pairs)
            jpeg_only = sum(b and not a for a, b in pairs)
            discordant = nic_only + jpeg_only
            pvalue = float(binomtest(nic_only, discordant, p=0.5).pvalue) if discordant else 1.0
            n = len(pairs)
            results.append({"model": model, "level": level, "outcome": outcome,
                            "nic": proportion(sum(a for a, _ in pairs), n),
                            "jpeg": proportion(sum(b for _, b in pairs), n),
                            "paired_difference": (nic_only - jpeg_only) / n,
                            "nic_only": nic_only, "jpeg_only": jpeg_only,
                            "both_pass": sum(a and b for a, b in pairs),
                            "both_fail": sum(not a and not b for a, b in pairs), "pvalue": pvalue})
    for row, adjusted in zip(results, holm([r["pvalue"] for r in results])):
        row.update(holm_adjusted_pvalue=adjusted, rejects_equal_rates=adjusted < ANALYSIS_PLAN["alpha"])
    return {"analysis_plan": ANALYSIS_PLAN, "comparison_count": len(results), "comparisons": results}
