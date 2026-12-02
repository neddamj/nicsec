import csv
import hashlib
import json
import math
import random
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nicsec import bitrate
from nicsec import bitrate_report
from nicsec import __main__ as cli


def frozen_case(tmp_path, dataset="kodak"):
    image = tmp_path / "source.png"
    Image.fromarray(np.full((16, 16, 3), 102, dtype=np.uint8)).save(image)
    case = bitrate.freeze_case({"id": "case1", "attack": "patch-scramble", "dataset": dataset,
                               "original": {"path": str(image)}, "image_size": 16,
                               "transform": "pil_resize_to_tensor", "patch_xywh": [1, 2, 4, 4],
                               "config": {}}, tmp_path)
    path = tmp_path / "case.json"
    bitrate.write_json(path, case)
    return case, path


def test_payload_rates_count_every_stream_and_valid_pixels():
    rows = bitrate.payload_rates([[b"abcd", b"ab"], [b"xyz", b"abcd"]], [(2, 4), (4, 4)], [(16, 16), (16, 16)])
    assert [r["payload_bpp"] for r in rows] == [7, 3]
    assert rows[0]["stream_bytes"] == [4, 3]
    assert rows[0]["padded_height"] == 16
    observation = bitrate.payload_observation([[b"main"], [b"a"]], [[b"main"], [b"b"]], 16, 16)
    assert observation["full_payload_collision"] is False
    assert observation["original"]["payload_bpp"] == observation["adversarial"]["payload_bpp"]


@pytest.mark.parametrize("strings,sizes", [([], [(2, 2)]), ([[b"x"]], []), ([[b"x"], []], [(2, 2)]),
                                          ([[b"x"]], [(0, 2)]), ([[b"x"]], [(True, 2)]), ([["x"]], [(2, 2)])])
def test_payload_rates_reject_invalid_inputs(strings, sizes):
    with pytest.raises(ValueError):
        bitrate.payload_rates(strings, sizes)


def test_quality_selection_is_measured_preserves_baseline_and_flags_unmatched():
    rows = [{"qf": 1, "mean_bpp": 0.5}, {"qf": 5, "mean_bpp": 0.3}, {"qf": 8, "mean_bpp": 0.4}]
    assert bitrate.select_quality(rows, 0.4, 0.05)["qf"] == 8
    assert bitrate.select_quality(rows[:2], 0.4, 0.05)["qf"] == 1
    fixed = bitrate.select_quality(rows, 0.1, 0.05, fixed_quality=5)
    assert fixed["qf"] == 5 and fixed["status"] == "unmatched"
    assert bitrate.select_quality(rows, 10, 0.05)["matched"] is False
    with pytest.raises(ValueError):
        bitrate.select_quality(rows, math.nan, 0.05)


def test_replay_bypasses_kodak_batch_override_and_model_rng(tmp_path, monkeypatch):
    from nicsec import patch_scramble as scramble
    case, path = frozen_case(tmp_path)
    tensors = []
    boxes = []
    def fake_compressor(cfg, device):
        torch.rand(cfg["quality_factor"] * 3)
        random.random()
        return object()
    monkeypatch.setattr(scramble, "build_compressor", fake_compressor)
    for quality in (1, 3, 55):
        cfg = {**scramble.DEFAULT_CONFIG, "case_manifest": str(path), "dataset": "kodak",
               "image_size": 16, "batch_size": 1, "num_patches": 1, "quality_factor": quality}
        _, loader = scramble.build_run_inputs(cfg, "cpu")
        assert len(loader) == 1
        tensor, bbox = loader[0]
        assert tensor.shape == (1, 3, 16, 16)
        tensors.append(tensor)
        boxes.append(scramble.build_patches(cfg, bbox, 1, "cpu")[1])
    assert all(torch.equal(tensors[0], tensor) for tensor in tensors)
    assert all(box.tolist() == [case["patch_xywh"]] for box in boxes)
    assert hashlib.sha256(tensors[0].numpy().tobytes()).hexdigest() == case["tensor_sha256"]
    entry = {"name": "one", "compressor_type": "jpeg", "quality_factor": 5, "dataset": "kodak",
             "image_size": 16, "case_manifest": str(path), "batch_size": 1, "num_batches": 1,
             "num_patches": 1, "seed": 17, "device": "cpu"}
    validated = cli.validate_config({"experiments": [entry]}, require_reproducible=True)
    assert validated["experiments"][0]["case_manifest"] == str(path)
    assert cli._input_identities("patch-scramble", validated["experiments"][0])[1]["sha256"] == case["original"]["sha256"]
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(case["original"]["path"])
    with pytest.raises(cli.ConfigError, match="hash mismatch"):
        cli.validate_config({"experiments": [entry]})


def test_masking_payload_tracks_selected_and_terminal_without_extra_compressions(tmp_path):
    from nicsec import patch_scramble as scramble
    case, path = frozen_case(tmp_path)
    tensor, _ = bitrate.case_tensor(case)
    class Codec:
        calls = 0
        def compress(self, x):
            streams = [[[b"same"], [b"side"]], [[b"same"], [b"changed"]], [[b"different"], [b"side"]]]
            value = streams[self.calls]
            self.calls += 1
            return {"strings": value}
        def compress_till_rounding(self, x):
            return {"y_hat": [x]}
    codec, details = Codec(), {}
    cfg = {**scramble.DEFAULT_CONFIG, "case_manifest": str(path), "dataset": "kodak",
           "image_size": 16, "num_steps": 1, "num_patches": 1}
    best, _ = scramble.run_attack(cfg, [(tensor.unsqueeze(0), torch.tensor([case["patch_xywh"]]))],
                                  codec, "cpu", details=details)
    assert codec.calls == 3
    assert best is not None
    assert details["final_hamming"] > 0
    assert details["payload"]["selected"]["full_payload_collision"] is False
    assert details["payload"]["selected"]["original_stream_sha256"][0] == details["payload"]["selected"]["adversarial_stream_sha256"][0]
    assert details["payload"]["terminal"]["original_stream_sha256"][0] != details["payload"]["terminal"]["adversarial_stream_sha256"][0]


def test_paper_transcription_matches_table_6():
    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "nicsec/docs/paper_nic_reference.json").read_text())
    assert len(reference["masking"]) == 24 and len(reference["historical_jpeg"]) == 3
    rows = reference["masking"] + reference["historical_jpeg"]
    by_model_and_quality = {(row["model"], row["nic_quality"]): row for row in rows}
    assert len(by_model_and_quality) == 27

    # Table 6 values extracted from the manuscript, independent of the JSON.
    with (root / "tests/fixtures/paper_table_6.csv").open(newline="", encoding="utf-8") as source:
        table = list(csv.DictReader(source))
    assert len(table) == 27
    for expected in table:
        row = by_model_and_quality.pop((expected["model"], int(expected["nic_quality"])))
        for metric in bitrate_report.MASKING_METRICS:
            assert row[metric] == {
                "mean": float(expected[f"{metric}_mean"]),
                "std": float(expected[f"{metric}_std"]),
            }
    assert not by_model_and_quality


def test_study_snapshot_includes_table_fixture_without_manuscripts(tmp_path):
    snapshot = bitrate.snapshot_source(tmp_path)

    with tarfile.open(tmp_path / "source.tar.gz") as archive:
        files = archive.getnames()
    fixture = "tests/fixtures/paper_table_6.csv"
    assert fixture in files
    assert fixture in snapshot["files"]
    assert not any(Path(name).suffix.lower() in {".pdf", ".tex"} for name in files)


def test_distribution_keeps_missing_infinite_and_single_observations():
    assert bitrate_report.distribution([1, 3, None]) == {"count": 2, "missing_count": 1, "infinite_count": 0,
                                                       "nan_count": 0, "mean": 2, "std": math.sqrt(2)}
    assert bitrate_report.distribution([math.inf, 1])["mean"] is None
    assert bitrate_report.distribution([1])["std"] is None


def test_report_records_failures_and_missing_without_loading_codecs(tmp_path, monkeypatch):
    case, _ = frozen_case(tmp_path)
    selection = {"qf": 5, "mean_bpp": 0.3, "target_bpp": 0.1, "relative_error": 2,
                 "tolerance": 0.05, "matched": False, "status": "unmatched", "fixed_baseline": True}
    entries = [{"experiment_name": name, "case_id": case["id"], "attack": "patch-scramble", "dataset": "kodak",
                "group": "mask", "level": "low", "selection": selection, "config": {"quality_factor": 5}}
               for name in ("failed", "missing")]
    study = {"cases": [case], "experiments": entries, "selections": {"mask": {"low": selection}}, "limitations": []}
    study_path = tmp_path / "study.json"
    bitrate.write_json(study_path, study)
    run = tmp_path / "masking/runs/failed"
    run.mkdir(parents=True)
    bitrate.write_json(run / "result.json", {"status": "failed", "experiment_name": "failed", "error": "failure"})
    bitrate.write_json(run / "manifest.json", {"attack": "patch-scramble", "config": {"quality_factor": 5}})
    root = Path(__file__).resolve().parents[1]
    def forbidden(*args, **kwargs):
        raise AssertionError("reports must not load tensors or codecs")
    monkeypatch.setattr(bitrate, "case_tensor", forbidden)
    monkeypatch.setattr(bitrate, "calibrate", forbidden)
    result = bitrate_report.build_report(study_path, tmp_path / "masking", tmp_path / "swapping",
                                         root / "nicsec/docs/paper_nic_reference.json", tmp_path / "report")
    summary = result["summaries"][0]
    assert summary["attempted"] == 2 and summary["failed"] == 1 and summary["incomplete"] == 1
    assert summary["exact_bitstream_equality_rate"] is None
    assert summary["collision_metrics"]["patch_psnr"]["count"] == 0
    assert result["masking_historical_comparisons"][0]["jpeg_minus_published_nic_patch_psnr"] is None
    assert result["masking_historical_comparisons"][0]["published_nic_reported_pair_equality_rate"] == 1
    assert result["masking_historical_comparisons"][0]["published_nic_attempt_equality_rate"] is None
    with pytest.raises(FileExistsError):
        bitrate_report.build_report(study_path, tmp_path / "masking", tmp_path / "swapping",
                                    root / "nicsec/docs/paper_nic_reference.json", tmp_path / "report")


def test_report_rejects_changed_quality_and_missing_payload(tmp_path):
    case, _ = frozen_case(tmp_path)
    entry = {"attack": "patch-scramble", "experiment_name": "one", "config": {"quality_factor": 7}}
    result = {"status": "success", "experiment_name": "one"}
    manifest = {"attack": "patch-scramble", "config": {"quality_factor": 8}}
    with pytest.raises(ValueError, match="config mismatch"):
        bitrate_report.verify_result(entry, case, result, manifest)
    manifest["config"]["quality_factor"] = 7
    with pytest.raises(ValueError, match="payload evidence missing"):
        bitrate_report.verify_result(entry, case, result, manifest)
