from nicsec.asr import passes_thresholds, threshold_grid
from tools.extend_jahp_attn_study import pending_schedule
from tools.shared_nic_asr import shared_thresholds, summarize


def test_shared_corner_dominates_every_grid_point():
    config = {"axes": {"patch_psnr_max": [10, 65], "patch_ssim_max": [0.3, 1.0],
                       "image_psnr_min": [20, 40], "image_ssim_min": [0.5, 0.99]}}
    corner = shared_thresholds(config)
    for patch_psnr in (10, 20, 65, 70):
        for image_psnr in (15, 20, 40, 50):
            row = {"status": "success", "full_payload_collision": True, "attack": "patch-scramble",
                   "patch_psnr": patch_psnr, "patch_ssim": 0.8,
                   "whole_image_psnr": image_psnr, "whole_image_ssim": 0.99}
            for thresholds in threshold_grid(config, "joint"):
                assert not passes_thresholds(row, thresholds) or passes_thresholds(row, corner)


def test_missing_observations_do_not_become_failures_or_final_rates():
    base = {"model_label": "JAHP", "qf": 1, "attack": "patch-scramble"}
    rows = [{**base, "status": "success", "full_payload_collision": True,
             "patch_psnr": 20, "patch_ssim": 0.3, "whole_image_psnr": 40, "whole_image_ssim": 0.99},
            {**base, "status": "success", "full_payload_collision": False},
            {**base, "status": "incomplete", "full_payload_collision": None}]
    result = summarize(rows, {"patch_psnr_max": 65, "patch_ssim_max": 1,
                              "image_psnr_min": 20, "image_ssim_min": 0.5})[0]
    assert result["final_asr"] is None
    assert result["observed_asr"]["rate"] == 0.5
    assert result["planned_asr_bounds"] == [1/3, 2/3]


def test_balanced_queue_skips_retained_trials():
    cases = [{"id": f"case{i}"} for i in range(4)]
    retained = {f"{model}_q{quality}_case0" for model in ("jahp", "attn") for quality in (1, 3, 6)}
    schedule = pending_schedule(cases, retained)
    assert len(schedule) == 18
    assert len({name for name, _ in schedule}) == 18
    assert not retained & {name for name, _ in schedule}
    for device in range(4):
        names = [name for name, gpu in schedule if gpu == f"cuda:{device}"]
        assert {name.split("_")[1] for name in names[:3]} == {"q1", "q3", "q6"}
        assert all(name.startswith("jahp" if device < 2 else "attn") for name in names)
