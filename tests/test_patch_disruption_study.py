import json

import numpy as np
from PIL import Image
import pytest

from tools.face_visibility_vlm import load_job_images
from tools.patch_disruption_study import job, report, select, views


def test_markers_do_not_change_patch_and_enlargement_preserves_pixels():
    array = np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    image = Image.fromarray(array)
    for x, y in ((0, 0), (120, 40), (240, 240)):
        marked, enlarged = views(image, [x, y, 16, 16])
        assert np.array_equal(np.asarray(marked)[y:y+16, x:x+16], array[y:y+16, x:x+16])
        assert np.array_equal(np.asarray(enlarged)[::14, ::14], array[y:y+16, x:x+16])
    assert np.array_equal(np.asarray(image), array)


def test_paired_vlm_input_checks_image_count_and_hashes(tmp_path):
    path = tmp_path / "input.png"
    Image.new("RGB", (256, 256)).save(path)
    entry = job("pair", [str(path)]*4)
    pictures, hashes = load_job_images(entry, "patch_disruption")
    assert len(pictures) == len(hashes) == 4
    pair = job("face_pair", [str(path)]*2)
    pictures, hashes = load_job_images(pair, "paired_face_obscuration")
    assert len(pictures) == len(hashes) == 2
    with pytest.raises(ValueError, match="requires 2"):
        load_job_images({"path": str(path)}, "paired_face_obscuration")
    with pytest.raises(ValueError, match="requires 2"):
        load_job_images(entry, "patch_eligibility")
    Image.new("RGB", (256, 256), (255, 0, 0)).save(path)
    with pytest.raises(ValueError, match="hashes changed"):
        load_job_images(entry, "patch_disruption")


def test_eligibility_is_shared_controls_are_local_and_missing_is_not_zero(tmp_path):
    originals = []
    eligibility = tmp_path / "eligibility"
    eligibility.mkdir()
    entries = []
    for index in range(2):
        key = f"original_{index}"
        path = tmp_path / f"{key}.png"
        array = np.random.default_rng(index).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(array).save(path)
        paths = [str(path)]*2
        originals.append({"id": key, "bbox": [8, 8, 16, 16], "images": paths, "original_png": str(path)})
        entry = job(key, paths)
        entries.append(entry)
        (eligibility / f"{key}.json").write_text(json.dumps({"task": "patch_eligibility",
            "status": "success", "image_sha256": entry["expected_image_sha256"], "patch_eligible": 1-index}))
    cases = [{"id": f"pair_{index}", "case_id": str(index), "model": model, "qf": 1,
              "candidate_policy": "new_nic", "original_id": f"original_{index//2}",
              "images": originals[index//2]["images"]*2}
             for index, model in enumerate(("JPEG", "SH", "JPEG", "SH"))]
    (tmp_path / "plan.json").write_text(json.dumps({"cases": cases, "originals": originals,
        "groups": [{"model": m, "qf": 1} for m in ("JPEG", "SH")], "disruption_prompt": "Fixed prompt"}))
    (tmp_path / "eligibility-jobs.json").write_text(json.dumps(entries))
    select(tmp_path)
    jobs = json.loads((tmp_path / "comparison-jobs.json").read_text())
    assert {e["id"] for e in jobs} == {"pair_0", "pair_1", "identical_original_0", "scrambled_original_0"}
    (tmp_path / "labels").mkdir()
    entry = next(e for e in jobs if e["id"] == "pair_0")
    (tmp_path / "labels/pair_0.json").write_text(json.dumps({"task": "patch_disruption",
        "status": "success", "patch_disrupted": 1, "image_sha256": entry["expected_image_sha256"]}))
    result = report(tmp_path)
    assert result["status"] == "partial"
    assert result["groups"][0]["disrupted_percent"] == 100
    assert result["groups"][1]["disrupted_percent"] is None
    assert result["groups"][1]["missing_or_invalid"] == 1
    assert all(g["eligible"] == g["ineligible"] == 1 for g in result["groups"])
    control = next(e for e in jobs if e["id"] == "scrambled_original_0")
    original = np.asarray(Image.open(originals[0]["original_png"]))
    modified = np.asarray(Image.open(control["images"][1]))
    assert np.array_equal(original[:7], modified[:7])
    original_pixels = sorted(map(tuple, original[8:24, 8:24].reshape(-1, 3)))
    modified_pixels = sorted(map(tuple, modified[8:24, 8:24].reshape(-1, 3)))
    assert original_pixels == modified_pixels
    for entry in jobs:
        if entry["id"] == "pair_0":
            continue
        (tmp_path / "labels" / f"{entry['id']}.json").write_text(json.dumps({
            "task": "patch_disruption", "status": "success", "patch_disrupted": 0,
            "image_sha256": entry["expected_image_sha256"]}))
    completed = report(tmp_path)
    assert completed["status"] == "complete"
    assert completed["control_validation"] == "failed"
    assert "not present these percentages as validated" in (tmp_path / "REPORT.md").read_text()
    original_file = eligibility / "original_0.json"
    original_file.write_text("{}")
    with pytest.raises(ValueError, match="Frozen eligibility"):
        report(tmp_path)
