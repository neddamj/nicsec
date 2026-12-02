import copy

import pytest

from nicsec.study_statistics import holm, paired_report, proportion


FIXED = {"patch_psnr_max": 65, "patch_ssim_max": 1, "image_psnr_min": 40, "image_ssim_min": 0.99}


def observations(n=50):
    records = []
    for case in range(n):
        common = {"case_id": str(case), "level": "low", "status": "success", "attack": "patch-scramble",
                  "patch_psnr": 15, "patch_ssim": 0.2, "whole_image_psnr": 45, "whole_image_ssim": 0.995}
        records += [{**common, "compressor": "jpeg", "full_payload_collision": False},
                    {**common, "compressor": "neural", "model_key": "fp_gdn", "full_payload_collision": True}]
    return records


def test_wilson_intervals_do_not_claim_certainty_at_zero_or_all_successes():
    zero, all_pass = proportion(0, 50), proportion(50, 50)
    assert zero["ci95_low"] == pytest.approx(0)
    assert 0.07 < zero["ci95_high"] < 0.08
    assert all_pass["ci95_low"] == pytest.approx(1 - zero["ci95_high"])
    assert all_pass["ci95_high"] == pytest.approx(1)


def test_exact_paired_test_uses_image_pairs_and_holm_correction():
    result = paired_report(observations(), FIXED)
    assert result["comparison_count"] == 2
    for row in result["comparisons"]:
        assert row["nic"]["n"] == row["jpeg"]["n"] == 50
        assert (row["nic_only"], row["jpeg_only"]) == (50, 0)
        assert row["pvalue"] == pytest.approx(2 ** -49)
        assert row["holm_adjusted_pvalue"] == pytest.approx(2 ** -48)
        assert row["rejects_equal_rates"]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_no_discordant_pairs_has_p_one_and_quality_failure_is_in_denominator():
    records = observations(10)
    for row in records:
        row["full_payload_collision"] = True
        row["whole_image_psnr"] = 25
    result = paired_report(records, FIXED)
    assert all(r["pvalue"] == 1 for r in result["comparisons"])
    quality = next(r for r in result["comparisons"] if r["outcome"] == "frozen_rule_asr")
    assert quality["nic"]["successes"] == 0
    assert quality["nic"]["n"] == 10


@pytest.mark.parametrize("change", ["missing", "duplicate", "incomplete"])
def test_missing_duplicate_or_incomplete_pairs_are_rejected(change):
    records = observations(3)
    if change == "missing":
        records.pop()
    elif change == "duplicate":
        records.append(copy.deepcopy(records[-1]))
    else:
        records[-1]["status"] = "incomplete"
    with pytest.raises(ValueError):
        paired_report(records, FIXED)
