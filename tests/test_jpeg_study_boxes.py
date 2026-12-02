import json
from pathlib import Path

from tools.prepare_jpeg_bitrate_study import swap_box_in_edited_pixels


def test_swapping_boxes_keep_the_same_processed_region_for_different_source_sizes():
    original_box = [380, 110, 90, 30]
    small = swap_box_in_edited_pixels(original_box, (512, 512), (512, 512))
    large = swap_box_in_edited_pixels(original_box, (512, 512), (2048, 2048))
    assert small == [380, 110, 470, 140]
    assert large == [1520, 440, 1880, 560]
    assert [n // 4 for n in large] == small


def test_swapping_box_scaling_handles_different_axis_scales():
    assert swap_box_in_edited_pixels([10, 20, 30, 40], (100, 100), (200, 400)) == [20, 80, 80, 240]


def test_checked_in_study_paths_resolve_relative_to_config():
    root = Path(__file__).resolve().parents[1]
    config = root / "nicsec/configs/jpeg_bitrate_study.json"
    study = json.loads(config.read_text())

    for case in study["cases"]:
        for role in {"original", "edited", "annotation"} & case.keys():
            path = Path(case[role]["path"])
            assert not path.is_absolute()
            assert (config.parent / path).resolve().is_relative_to(root / "data")
