import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nicsec import nic_study
from nicsec.bitrate import file_sha256, write_json
from tools import run_jpeg_bitrate_study as scheduler


def test_prepare_preserves_cases_budgets_weights_and_scrambling_only(tmp_path, monkeypatch):
    import hashlib
    from nicsec.load_compression_models import model_urls

    image = tmp_path / "image.png"
    image.write_bytes(b"image-content-hash-only-for-static-validation")
    cases = [{"schema_version": 1, "id": f"case{i}", "attack": "patch-scramble", "dataset": "celeba",
              "original": {"path": str(image), "sha256": file_sha256(image)}, "image_size": 256,
              "tensor_sha256": "tensor-hash", "patch_xywh": [1, 2, 16, 16], "config": {
                  "device": "cpu", "seed": 17, "lr": 0.001, "patch_size": 8, "scramble_factor": 0.01}}
             for i in range(100)]
    jpeg = tmp_path / "jpeg-study.json"
    write_json(jpeg, {"cases": cases, "runtime_settings": {"device": "cpu", "torch_threads": 1,
                                                          "torch_interop_threads": 1}})
    cached = tmp_path / "hub/checkpoints"
    cached.mkdir(parents=True)
    for model in nic_study.MODELS.values():
        for q in (1, 3, 6):
            name = model_urls[model["architecture"]]["mse"][q].split("/")[-1]
            (cached / name).write_bytes(name.encode())
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(cached.parent))
    monkeypatch.setattr(nic_study, "snapshot_source", lambda output: {"files": {}})
    inputs = []
    for name in ("comparison.json", "asr.json", "thresholds.json"):
        path = tmp_path / name
        write_json(path, {})
        inputs.append(path)
    plan_dir = tmp_path / "plan"
    plan = nic_study.prepare(jpeg, *inputs, plan_dir)
    assert len(plan["experiments"]) == 1500
    assert all(e["attack"] == "patch-scramble" for e in plan["experiments"])
    assert not (plan_dir / "patch-swap.json").exists()
    for entry in plan["experiments"]:
        cfg = entry["config"]
        expected = 5000 if entry["model_key"].startswith("fp_") else 20000
        assert cfg["num_steps"] == expected
        assert cfg["quality_factor"] in (1, 3, 6)
        assert cfg["checkpoint_sha256"] == hashlib.sha256(Path(cfg["checkpoint_path"]).read_bytes()).hexdigest()
        assert json.loads(Path(cfg["case_manifest"]).read_text())["patch_xywh"] == [1, 2, 16, 16]
    assert plan["models"]["fp_relu_configured"]["alias_of"] == "fp_gdn"


def minimal_study(tmp_path):
    model = nic_study.MODELS["fp_gdn"]
    entry = {"experiment_name": "fp_one", "attack": "patch-scramble", "case_id": "one", "model_key": "fp_gdn",
             "model_label": "FP-GDN", "dataset": "celeba", "group": "fp_celeba", "level": "low",
             "selection": {"qf": 1}, "config": {"model_id": model["model_id"], "checkpoint_sha256": "checkpoint",
                                                     "quality_factor": 1, "num_steps": 5000}}
    case = {"id": "one", "tensor_sha256": "tensor", "patch_xywh": [1, 2, 16, 16]}
    study = {"models": {"fp_gdn": model}, "cases": [case], "experiments": [entry], "limitations": [],
             "unavailable_models": {"ELIC": "unavailable"}}
    plan = tmp_path / "study.json"
    write_json(plan, study)
    run = tmp_path / "runs/fp_one"
    run.mkdir(parents=True)
    payload = {"case_tensor_sha256": "tensor", "patch_xywh": [1, 2, 16, 16],
               "model_identity": {"requested_model_id": model["model_id"], "loaded_class": model["loaded_class"]},
               "original": {"payload_bpp": 0.2}, "selected": {"full_payload_collision": True,
               "original": {"payload_bytes": 1}, "adversarial": {"payload_bytes": 1}},
               "terminal": {"full_payload_collision": False}}
    result = {"experiment_name": "fp_one", "status": "success", "full_payload_collision": True,
              "collision_found": True, "payload": payload, "stop_step": 4999, "elapsed_sec": 10,
              "patch_psnr": 15, "patch_ssim": 0.2, "whole_image_psnr": 45, "whole_image_ssim": 0.95}
    write_json(run / "result.json", result)
    write_json(run / "manifest.json", {"attack": "patch-scramble", "config": entry["config"],
                                       "model": {"checkpoint": {"sha256": "checkpoint"}}})
    return study, plan, run, result


def test_collect_verifies_model_and_checkpoint_identity_and_keeps_terminal_separate(tmp_path):
    study, plan, run, result = minimal_study(tmp_path)
    records = nic_study.collect_records(study, tmp_path / "runs")
    assert records[0]["full_payload_collision"] is True
    assert records[0]["terminal_full_payload_collision"] is False
    assert nic_study.progress(plan, tmp_path / "runs")["groups"][0]["exact_equality_rate"] == 1
    result["payload"]["model_identity"]["loaded_class"] = "wrong.Model"
    write_json(run / "result.json", result)
    with pytest.raises(ValueError, match="model identity mismatch"):
        nic_study.collect_records(study, tmp_path / "runs")


def test_report_applies_frozen_and_new_thresholds_to_new_nic_results(tmp_path):
    study, plan, _, _ = minimal_study(tmp_path)
    from nicsec.study_statistics import ANALYSIS_PLAN
    study["statistics"] = ANALYSIS_PLAN
    write_json(plan, study)
    jpeg = {"experiment_name": "jpeg_one", "case_id": "one", "attack": "patch-scramble", "group": "jpeg_celeba", "dataset": "celeba",
            "level": "low", "qf": 5, "status": "success", "full_payload_collision": False, "original_bpp": 0.3}
    write_json(tmp_path / "jpeg-comparison.json", {"records": [jpeg]})
    fixed = {"patch_psnr_max": 65, "patch_ssim_max": 1, "image_psnr_min": 40, "image_ssim_min": 0.99}
    write_json(tmp_path / "jpeg-asr.json", {"analyses": [{"family": "joint", "selected": {"thresholds": fixed}}]})
    config = {"axes": {"patch_psnr_max": [20, 65], "patch_ssim_max": [0.5, 1],
                       "image_psnr_min": [20, 40], "image_ssim_min": [0.5, 0.99]}}
    write_json(tmp_path / "thresholds.json", config)
    result = nic_study.report(plan, tmp_path / "runs", tmp_path / "report")
    assert result["nic_trials"] == result["jpeg_trials"] == 1
    assert result["sweep"]["maximum_masking_asr"] == 0.5
    nic = next(g for g in result["groups"] if g["model_label"] == "FP-GDN")
    assert nic["exact_equality_rate"] == 1
    assert nic["asr_at_frozen_jpeg_rule"] == 0
    assert nic["asr_at_common_thresholds"] == 1
    assert result["statistics"]["comparison_count"] == 2
    assert (tmp_path / "report/statistics.json").is_file()
    with (tmp_path / "report/cases.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_missing_runs_do_not_become_zero_asr(tmp_path):
    study, plan, run, _ = minimal_study(tmp_path)
    (run / "result.json").unlink()
    progress = nic_study.progress(plan, tmp_path / "runs")
    assert progress["completed"] == 0
    assert progress["groups"][0]["exact_equality_rate"] is None
    with pytest.raises(ValueError, match="complete"):
        nic_study.report(plan, tmp_path / "runs", tmp_path / "report")


def test_scrambling_only_scheduler_never_starts_swapping(tmp_path, monkeypatch):
    plan = tmp_path / "plan"
    plan.mkdir()
    entries = [{"case_id": "one", "experiment_name": attack, "attack": attack, "config": {"device": "cuda:0"}}
               for attack in ("patch-scramble", "patch-swap")]
    write_json(plan / "study.json", {"source": {"files": {}}, "experiments": entries,
                                     "runtime_settings": {"torch_threads": 96, "torch_interop_threads": 96}})
    write_json(plan / "patch-scramble.json", {"experiments": [{"name": "patch-scramble", "device": "cuda:0"}]})
    monkeypatch.setattr(scheduler, "snapshot_source", lambda output: {})
    commands = []
    def fake_run(args, **kwargs):
        commands.append(copy.deepcopy(args))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)
    assert scheduler.run(plan, tmp_path / "output", attacks=("patch-scramble",)) == 0
    assert commands and all("patch-scramble" in args and "patch-swap" not in args for args in commands)


def test_limited_plan_pairs_cases_and_dedicates_four_gpus(tmp_path, monkeypatch):
    from nicsec.load_compression_models import model_urls

    parent = tmp_path / "parent"
    (parent / "cases").mkdir(parents=True)
    cases, entries = [], []
    image = tmp_path / "image.png"
    image.write_bytes(b"frozen-image")
    for case_id in ("celeba_one", "celeba_two"):
        dataset = "celeba"
        case = {"schema_version": 1, "id": case_id, "attack": "patch-scramble", "dataset": dataset,
                "original": {"path": str(image), "sha256": file_sha256(image)}, "image_size": 256,
                "tensor_sha256": "tensor", "patch_xywh": [1, 2, 16, 16],
                "config": {"device": "cuda:0"}}
        cases.append(case)
        write_json(parent / "cases" / f"{case_id}.json", case)
        entries.append({"experiment_name": f"fp_gdn_q1_{case_id}", "attack": "patch-scramble", "case_id": case_id,
                        "model_key": "fp_gdn", "dataset": dataset,
                        "config": {"device": "cuda:0", "lr": 0.001, "seed": 17, "patch_size": 8,
                                   "scramble_factor": 0.01, "compressor_type": "neural", "dataset": dataset,
                                   "image_size": 256, "batch_size": 1, "num_batches": 1, "num_patches": 1,
                                   "case_manifest": str(parent / "cases" / f"{case_id}.json")}})
    write_json(parent / "study.json", {"cases": cases, "experiments": entries,
                                        "runtime_settings": {}, "unavailable_models": {}})
    jpeg_rows = [{"attack": "patch-scramble", "case_id": case_id, "qf": q}
                 for case_id in ("celeba_one", "celeba_two", "excluded") for q in (1, 3, 6)]
    write_json(parent / "jpeg-comparison.json", {"records": jpeg_rows})
    for name in ("jpeg-asr.json", "thresholds.json"):
        write_json(parent / name, {})
    cached = tmp_path / "hub/checkpoints"
    cached.mkdir(parents=True)
    for model in nic_study.LIMITED_MODELS.values():
        for q in (1, 3, 6):
            name = Path(model_urls[model["architecture"]]["mse"][q]).name
            (cached / name).write_bytes(name.encode())
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(cached.parent))
    monkeypatch.setattr(nic_study, "snapshot_source", lambda output: {"files": {}})
    output = tmp_path / "limited"
    study = nic_study.prepare_limited(parent / "study.json", output, 1234567)
    assert len(study["experiments"]) == 24
    assert study["deadline_unix"] == 1234567
    assert study["matched_case_ids"] == ["celeba_one", "celeba_two"]
    assert {c["dataset"] for c in study["cases"]} == {"celeba"}
    assert list(study["models"]) == ["fp_gdn", "sh", "jahp", "attn"]
    for device, key in enumerate(study["models"]):
        rows = [e for e in study["experiments"] if e["model_key"] == key]
        assert len(rows) == 6
        assert {e["config"]["device"] for e in rows} == {f"cuda:{device}"}
        assert {e["config"]["num_steps"] for e in rows} == ({5000} if key == "fp_gdn" else {20000})
        assert {e["config"]["quality_factor"] for e in rows} == {1, 3, 6}
    assert len(json.loads((output / "jpeg-comparison.json").read_text())["records"]) == 6
    assert not (output / "patch-swap.json").exists()
