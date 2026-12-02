import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

from tools.face_visibility_vlm import PROMPT, TASKS, parse_label, validate_output_task
from tools.report_face_features import summarize as summarize_features
from tools.report_face_obscuration import summarize as summarize_obscuration, summarize_pairs
from tools import run_perceptual_study
from tools.run_perceptual_study import METRICS, summary, validate_replay


def test_binary_vlm_labels_do_not_coerce_invalid_responses():
    assert parse_label("1\n") == 1
    assert parse_label("0") == 0
    for text in ("yes", "no", "Face: 1", "10", "", "1 because a face is visible"):
        assert parse_label(text) is None


def test_prepare_records_local_model_and_preserves_python_symlink(tmp_path, monkeypatch):
    reference = tmp_path / "reference.json"
    row = {"model_label": "JPEG", "status": "success", "full_payload_collision": False}
    reference.write_text(json.dumps({"records": [row] * 450}))
    output = tmp_path / "output"
    output.mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / "worker-python").symlink_to(sys.executable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_perceptual_study, "snapshot_source", lambda output: {})

    result = run_perceptual_study.prepare(
        reference, output, None, vlm_model=Path("model"), vlm_python=Path("worker-python")
    )

    assert result["vlm_model"] == str(tmp_path / "model")
    assert result["vlm_python"] == str(tmp_path / "worker-python")
    assert json.loads((output / "plan.json").read_text()) == result


def test_feature_clarity_cannot_reuse_historical_visibility_labels(tmp_path):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"prompt": PROMPT}))
    validate_output_task(tmp_path, "visibility")
    with pytest.raises(ValueError, match="separate directory"):
        validate_output_task(tmp_path, "feature_clarity")
    assert json.loads(metadata.read_text()) == {"prompt": PROMPT}


def test_feature_clarity_resume_requires_the_same_prompt(tmp_path):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"task": "feature_clarity",
                                    "prompt": TASKS["feature_clarity"]["prompt"]}))
    validate_output_task(tmp_path, "feature_clarity")
    metadata.write_text(json.dumps({"task": "feature_clarity", "prompt": "A changed rubric"}))
    with pytest.raises(ValueError, match="separate directory"):
        validate_output_task(tmp_path, "feature_clarity")


def test_feature_summary_excludes_missing_labels_and_unclear_originals(tmp_path):
    cases = [{"experiment_name": key, "model": "SH", "qf": 1,
              "case_id": key, "candidate_policy": "new_nic"} for key in ("a", "b", "c")]
    source = tmp_path / "comparison.json"
    source.write_text(json.dumps({"groups": [{"model": "SH", "qf": 1}], "cases": cases}))
    (tmp_path / "plan.json").write_text(json.dumps({"source_comparison": str(source),
        "source_comparison_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "n_jobs": 6}))
    jobs = []
    directory = tmp_path / "labels"
    directory.mkdir()
    (directory / "metadata.json").write_text(json.dumps({"task": "feature_clarity"}))
    for key, value, role in [("a", 0, "adversarial"), ("b", 0, "adversarial"),
                             ("original_a", 1, "original_control"),
                             ("original_b", 0, "original_control"),
                             ("original_c", 1, "original_control")]:
        jobs.append({"id": key, "expected_image_sha256": "expected"})
        (directory / f"{key}.json").write_text(json.dumps({"task": "feature_clarity",
            "image_sha256": "expected", "role": role, "status": "success",
            "features_clear": value, "raw_response": str(value)}))
    jobs.append({"id": "c", "expected_image_sha256": "expected"})
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    report = summarize_features(tmp_path)
    group = report["groups"][0]
    assert report["status"] == "partial"
    assert group["features_unclear_0"] == group["valid_labels"] == 2
    assert group["missing_or_invalid"] == 1
    assert group["clear_original_paired_n"] == group["clear_to_unclear"] == 1
    assert report["cases"][2]["features_clear"] is None
    label = json.loads((directory / "a.json").read_text())
    label["image_sha256"] = "different image"
    (directory / "a.json").write_text(json.dumps(label))
    with pytest.raises(ValueError, match="Wrong task or image"):
        summarize_features(tmp_path)


def test_obscuration_polarity_baseline_and_missing_labels(tmp_path):
    cases = [{"experiment_name": key, "model": "SH", "qf": 1,
              "case_id": key, "candidate_policy": "new_nic"} for key in ("a", "b", "c")]
    source = tmp_path / "comparison.json"
    source.write_text(json.dumps({"groups": [{"model": "SH", "qf": 1}], "cases": cases}))
    (tmp_path / "plan.json").write_text(json.dumps({"source_comparison": str(source),
        "source_comparison_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "n_jobs": 6}))
    directory = tmp_path / "labels"
    directory.mkdir()
    jobs = []
    for key, value, role in [("a", 1, "adversarial"), ("b", 1, "adversarial"),
                             ("original_a", 0, "original_control"),
                             ("original_b", 1, "original_control"),
                             ("original_c", 0, "original_control")]:
        jobs.append({"id": key, "expected_image_sha256": "expected"})
        (directory / f"{key}.json").write_text(json.dumps({"task": "face_obscuration",
            "image_sha256": "expected", "role": role, "status": "success",
            "face_obscured": value, "raw_response": str(value)}))
    jobs.append({"id": "c", "expected_image_sha256": "expected"})
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    report = summarize_obscuration(tmp_path)
    group = report["groups"][0]
    assert report["status"] == "partial"
    assert group["obscured"] == group["valid_labels"] == 2
    assert group["missing_or_invalid"] == 1
    assert group["unobscured_original_paired_n"] == group["unobscured_to_obscured"] == 1
    assert report["cases"][2]["face_obscured"] is None
    assert report["controls"]["original_obscured"] == 1
    assert report["blank_control_check"] == "missing"
    jobs.append({"id": "blank", "expected_image_sha256": "blank"})
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    (directory / "blank.json").write_text(json.dumps({"task": "face_obscuration",
        "image_sha256": "blank", "role": "negative_control", "status": "success",
        "face_obscured": 1, "raw_response": "1"}))
    assert summarize_obscuration(tmp_path)["blank_control_check"] == "failed"


def test_paired_obscuration_control_failures_and_invalid_labels(tmp_path):
    cases = [{"experiment_name": key, "model": "JPEG", "qf": 1,
              "case_id": key, "candidate_policy": "exact_historical"} for key in ("a", "b", "c")]
    source = tmp_path / "comparison.json"
    source.write_text(json.dumps({"groups": [{"model": "JPEG", "qf": 1}], "cases": cases}))
    (tmp_path / "plan.json").write_text(json.dumps({"source_comparison": str(source),
        "source_comparison_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "n_jobs": 6,
        "judge": "Assistant native vision"}))
    jobs = [{"id": key, "role": "adversarial", "expected_image_sha256": ["original", "modified"]}
            for key in ("a", "b", "c")]
    for kind, expected in (("identical", 0), ("blanked", 1), ("blank_pair", 0)):
        jobs.append({"id": kind, "role": "control", "control_kind": kind,
                     "expected_label": expected, "expected_image_sha256": ["original", "modified"]})
    (tmp_path / "jobs.json").write_text(json.dumps(jobs))
    directory = tmp_path / "labels"
    directory.mkdir()
    for key, value, status in (("a", 1, "success"), ("b", None, "invalid_response"),
                               ("identical", 0, "success"), ("blanked", 1, "success"),
                               ("blank_pair", 0, "success")):
        (directory / f"{key}.json").write_text(json.dumps({"task": "paired_face_obscuration",
            "status": status, "face_more_obscured": value, "raw_response": str(value),
            "image_sha256": ["original", "modified"]}))
    report = summarize_pairs(tmp_path)
    assert report["status"] == "partial"
    assert report["control_validation"] == "passed"
    assert "Assistant native vision" in (tmp_path / "REPORT.md").read_text()
    assert report["groups"][0]["valid_labels"] == 1
    assert report["groups"][0]["more_obscured_percent"] == 100
    assert report["groups"][0]["missing_or_invalid"] == 2
    control = json.loads((directory / "identical.json").read_text())
    control["face_more_obscured"] = 1
    (directory / "identical.json").write_text(json.dumps(control))
    assert summarize_pairs(tmp_path)["control_validation"] == "failed"
    control["image_sha256"] = ["wrong original", "modified"]
    (directory / "identical.json").write_text(json.dumps(control))
    with pytest.raises(ValueError, match="Wrong task or image"):
        summarize_pairs(tmp_path)


def test_replay_requires_full_stream_and_quality_agreement():
    selected = {"full_payload_collision": True, "original_stream_sha256": ["one", "two"],
                "adversarial_stream_sha256": ["one", "two"]}
    payload = {"selected": selected, "case_tensor_sha256": "input", "patch_xywh": [1, 2, 16, 16]}
    metrics = dict.fromkeys(METRICS, 0.25)
    source = {**metrics, "payload": payload}
    assert validate_replay(metrics, {"payload": payload}, source) == dict.fromkeys(METRICS, 0)
    changed = copy.deepcopy(payload)
    changed["selected"]["adversarial_stream_sha256"][1] = "wrong second stream"
    with pytest.raises(ValueError, match="payload"):
        validate_replay(metrics, {"payload": changed}, source)
    with pytest.raises(ValueError, match="metric"):
        validate_replay({**metrics, "patch_psnr": 9}, {"payload": payload}, source)


def test_no_candidate_and_no_vlm_response_are_not_face_not_visible(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"rows": [{"model_label": "JPEG", "qf": 11,
                                          "full_payload_collision": False}], "limitations": []}))
    (tmp_path / "control-jobs.json").write_text("[]")
    result = summary(plan, tmp_path)
    group = result["groups"][0]
    assert group["exact_equal"] == group["lpips_completed"] == 0
    assert group["patch_lpips"]["mean"] is None
    assert group["vlm_face_visible_1"] == group["vlm_face_not_visible_0"] == 0
    assert group["vlm_original_visible_paired_n"] == 0


def test_new_candidate_policy_permits_new_metrics_but_preserves_collision_checks():
    payload = {"selected": {"full_payload_collision": True, "streams": ["y", "z"]},
               "case_tensor_sha256": "input", "patch_xywh": [1, 2, 16, 16]}
    source = {**dict.fromkeys(METRICS, 0.25), "payload": payload}
    metrics = {**dict.fromkeys(METRICS, 0.25), "patch_psnr": 10}
    differences = validate_replay(metrics, {"payload": payload}, source, new_candidate=True)
    assert differences["patch_psnr"] == 9.75
    with pytest.raises(ValueError, match="metric"):
        validate_replay(metrics, {"payload": payload}, source)
    changed = copy.deepcopy(payload)
    changed["selected"]["full_payload_collision"] = False
    with pytest.raises(ValueError, match="payload"):
        validate_replay(metrics, {"payload": changed}, source, new_candidate=True)
    changed = copy.deepcopy(payload)
    changed["case_tensor_sha256"] = "other image"
    with pytest.raises(ValueError, match="input"):
        validate_replay(metrics, {"payload": changed}, source, new_candidate=True)


def test_new_nic_summary_uses_new_quality_and_does_not_count_original_nonvisibility(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"candidate_policy": "new_nic", "rows": [{
        "experiment_name": "new", "case_id": "case", "model_label": "SH", "qf": 1,
        "full_payload_collision": True, "patch_psnr": 45}], "limitations": []}))
    (tmp_path / "control-jobs.json").write_text(json.dumps([
        {"id": "original_case", "role": "original_control"}]))
    root = tmp_path / "candidates/new"
    root.mkdir(parents=True)
    (root / "lpips.json").write_text(json.dumps({"patch_lpips": 0.8, "whole_image_lpips": 0.2,
        "quality": {**dict.fromkeys(METRICS, 0.25), "patch_psnr": 10}}))
    (tmp_path / "vlm").mkdir()
    (tmp_path / "vlm/new.json").write_text(json.dumps({"face_visible": 0}))
    (tmp_path / "vlm/original_case.json").write_text(json.dumps({"face_visible": 0, "role": "original_control"}))
    group = summary(plan, tmp_path)["groups"][0]
    assert group["candidate_quality"]["patch_psnr"]["mean"] == 10
    assert group["vlm_face_not_visible_0"] == 1
    assert group["vlm_original_visible_paired_n"] == group["vlm_visible_to_not_visible"] == 0
