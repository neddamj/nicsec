import csv
import json
import math

import pytest

from nicsec import asr
from nicsec.bitrate import file_sha256, write_json
from nicsec.bitrate_report import distribution


def trial(name, group="a", equal=True, patch_psnr=10, patch_ssim=0.1, image_psnr=50, image_ssim=0.95):
    return {"experiment_name": name, "case_id": name, "attack": "patch-scramble", "dataset": "test",
            "group": group, "level": "low", "qf": 5, "status": "success", "full_payload_collision": equal,
            "patch_psnr": patch_psnr, "patch_ssim": patch_ssim,
            "whole_image_psnr": image_psnr, "whole_image_ssim": image_ssim}


def grid_config():
    return {"families": ["joint", "psnr", "ssim"], "axes": {
        "patch_psnr_max": [10, 65], "patch_ssim_max": [0.1, 1],
        "image_psnr_min": [20, 40, 60], "image_ssim_min": [0.5, 0.9, 1]}}


def test_exact_equality_and_all_four_inclusive_quality_gates():
    record = trial("one", image_psnr=40, image_ssim=0.9)
    thresholds = {"patch_psnr_max": 10, "patch_ssim_max": 0.1,
                  "image_psnr_min": 40, "image_ssim_min": 0.9}
    assert asr.passes_thresholds(record, thresholds)
    for axis, value in (("patch_psnr_max", 9), ("patch_ssim_max", 0.09),
                        ("image_psnr_min", 41), ("image_ssim_min", 0.91)):
        assert not asr.passes_thresholds(record, {**thresholds, axis: value})
    assert not asr.passes_thresholds({**record, "full_payload_collision": False}, thresholds)
    assert not asr.passes_thresholds(trial("noncolliding", equal=False, patch_psnr=None), thresholds)


def test_common_maximum_uses_all_masking_trials_and_deterministic_stricter_ties():
    records = [trial("a1"), trial("a2", equal=False),
               trial("b1", group="b", patch_psnr=60, patch_ssim=0.999, image_psnr=60, image_ssim=0.999),
               trial("b2", group="b", patch_psnr=15, patch_ssim=0.2, image_psnr=45, image_ssim=0.9)]
    swap = {"experiment_name": "swap", "attack": "patch-swap", "group": "swap", "dataset": "docvqa",
            "level": "low", "qf": 5, "status": "success", "full_payload_collision": False}
    report = asr.sweep([*records, swap], grid_config(), "joint")
    assert report["grid_size"] == 36
    assert report["selection_count"] == 4
    assert report["maximum_masking_asr"] == 0.75
    assert report["selected"]["thresholds"] == {"patch_psnr_max": 65, "patch_ssim_max": 1,
                                                   "image_psnr_min": 40, "image_ssim_min": 0.9}
    assert report["selected"]["maximizer_count"] > 1
    groups = {g["group"]: g for g in report["groups"]}
    assert groups["a"]["asr_at_common_thresholds"] == groups["a"]["exact_equality_rate"] == 0.5
    assert groups["b"]["maximum_asr"] == 1
    assert groups["swap"]["maximum_asr"] == 0
    assert all(g["asr_at_common_thresholds"] <= g["maximum_asr"] <= g["exact_equality_rate"] for g in report["groups"])


def test_metric_families_do_not_require_unused_metrics():
    record = trial("psnr", patch_ssim=None, image_ssim=None)
    assert asr.sweep([record], grid_config(), "psnr")["maximum_masking_asr"] == 1
    record = trial("ssim", patch_psnr=None, image_psnr=None)
    assert asr.sweep([record], grid_config(), "ssim")["maximum_masking_asr"] == 1


def test_missing_colliding_metrics_and_unobserved_trials_are_not_dropped():
    with pytest.raises(ValueError, match="metric"):
        asr.sweep([trial("missing", patch_psnr=None)], grid_config(), "joint")
    with pytest.raises(ValueError, match="metric"):
        asr.sweep([trial("nan", image_ssim=math.nan)], grid_config(), "joint")
    with pytest.raises(ValueError, match="incomplete"):
        asr.sweep([{**trial("failed"), "status": "failed"}], grid_config(), "joint")
    with pytest.raises(ValueError, match="unobserved"):
        asr.sweep([{**trial("unknown"), "full_payload_collision": None}], grid_config(), "joint")
    result = asr.sweep([trial("no", equal=False, patch_psnr=None, image_ssim=None)], grid_config(), "joint")
    assert result["maximum_masking_asr"] == 0
    assert result["selected"]["maximizer_count"] == result["grid_size"]


def test_infinite_psnr_has_explicit_comparison_semantics():
    thresholds = {"patch_psnr_max": 65, "image_psnr_min": 40}
    assert asr.passes_thresholds(trial("same-image", image_psnr="inf"), thresholds)
    assert not asr.passes_thresholds(trial("same-patch", patch_psnr="inf"), thresholds)


@pytest.mark.parametrize("axis,values", [("patch_psnr_max", []), ("patch_psnr_max", [True]),
                                        ("patch_psnr_max", [math.inf]), ("patch_ssim_max", [1.01])])
def test_invalid_grids_fail_before_execution(axis, values):
    config = grid_config()
    config["axes"][axis] = values
    with pytest.raises(ValueError, match="threshold"):
        asr.threshold_grid(config, "joint")


def test_saved_report_has_rates_and_unavailable_historical_asr_without_mutation(tmp_path):
    records = [trial("one"), trial("two", equal=False)]
    metrics = ("patch_psnr", "whole_image_psnr", "patch_ssim", "whole_image_ssim")
    comparison_path = tmp_path / "comparison.json"
    write_json(comparison_path, {"records": records, "summaries": [{"group": "a", "level": "low",
               "mean_bpp": 0.3, "collision_metrics": {m: distribution([records[0][m]]) for m in metrics}}]})
    paper_path = tmp_path / "paper.json"
    write_json(paper_path, {"masking": [{"model": "FP-GDN", "nic_quality": 1,
               **{m: {"mean": 1, "std": 0.1} for m in metrics}}]})
    config_path = tmp_path / "thresholds.json"
    write_json(config_path, grid_config())
    before = file_sha256(comparison_path)
    output = tmp_path / "output"
    report = asr.run_analysis(comparison_path, paper_path, config_path, output)
    assert file_sha256(comparison_path) == before
    assert report["analyses"][0]["maximum_masking_asr"] == 0.5
    with (output / "paper_tables.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    nic, jpeg = rows
    assert nic["exact_attempt_rate"] == nic["asr_at_common_rule"] == ""
    assert nic["reported_pair_equality_rate"] == "1.0"
    assert jpeg["exact_attempt_rate"] == jpeg["asr_at_common_rule"] == "0.5"
    with (output / "threshold_sweep.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert sum(row["selected_common_rule"] == "True" for row in rows) == 3
    assert json.loads((output / "asr.json").read_text())["comparison_sha256"] == before
    with pytest.raises(FileExistsError):
        asr.run_analysis(comparison_path, paper_path, config_path, output)
