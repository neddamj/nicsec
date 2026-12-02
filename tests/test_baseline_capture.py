import hashlib
import json

import pytest

from nicsec.baseline_capture import (
    build_manifest,
    capture_attack,
    enabled_experiments,
    prepare_seeded_config,
    prepare_manifest_inputs,
    serialize_trace,
    verify_manifest_inputs,
    write_immutable_json,
)


def test_capture_calls_once_and_records_trace(tmp_path):
    calls = []

    def attack(value):
        calls.append(value)
        return {"value": value, "bits": b"abc"}

    path = tmp_path / "result.json"
    result = capture_attack(attack, 3, trace={"loss": [1.0, 0.5]}, result_path=path)
    assert result["value"] == 3
    assert calls == [3]
    payload = json.loads(path.read_text())
    assert payload["result"]["bits"]["bytes"] == 3
    assert payload["trace"]["loss"] == [1.0, 0.5]


def test_manifest_checksums_inputs_and_config(tmp_path):
    item = tmp_path / "input.bin"
    item.write_bytes(b"fixture")
    manifest = build_manifest({"name": "x"}, repo=tmp_path, inputs=[item], seed=7, device="cpu")
    assert manifest["seed"] == 7
    assert manifest["inputs"][0]["sha256"]
    assert manifest["config"] == {"name": "x"}
    assert manifest["runtime"]["device"] == "cpu"


def test_seeded_copy_preserves_source_and_enabled_matrix(tmp_path):
    source = tmp_path / "config.json"
    source.write_text(json.dumps({"output_root": "old", "experiments": [
        {"name": "a", "enabled": True}, {"name": "b", "enabled": False}
    ]}))
    destination = tmp_path / "frozen.json"
    prepare_seeded_config(source, destination, seed=19, output_root="frozen-out", device="cuda:0")
    assert json.loads(source.read_text())["experiments"][0].get("seed") is None
    frozen = json.loads(destination.read_text())
    assert frozen["output_root"] == "frozen-out"
    assert all(item["seed"] == 19 for item in frozen["experiments"])
    assert all(item["device"] == "cuda:0" for item in frozen["experiments"])
    assert [x["name"] for x in enabled_experiments(frozen)] == ["a"]


def test_immutable_json_refuses_replacement(tmp_path):
    path = tmp_path / "manifest.json"
    write_immutable_json(path, {"x": 1})
    with pytest.raises(FileExistsError):
        write_immutable_json(path, {"x": 2})


def test_trace_serialization_omits_callbacks_and_digests_tensors():
    import torch

    trace = {
        "resolved_config": {"device": "cpu"},
        "callback": lambda *_: None,
        "events": [{"phase": "pre_update", "tensor": torch.arange(4).reshape(1, 1, 2, 2)}],
    }
    encoded = serialize_trace(trace)
    assert "callback" not in encoded
    tensor = encoded["events"][0]["tensor"]
    assert tensor["shape"] == [1, 1, 2, 2]
    assert tensor["dtype"] == "int64"
    assert tensor["sha256"]


def test_manifest_inputs_can_be_verified_and_prepared_without_replacement(tmp_path):
    source_root = tmp_path / "source"
    source = source_root / "data" / "input.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fixture")
    manifest = {
        "inputs": [{
            "path": "data/input.bin",
            "exists": True,
            "bytes": source.stat().st_size,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }],
        "checkpoints": [],
    }

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    assert verify_manifest_inputs(manifest, repo=source_root)["passed"]
    output = tmp_path / "prepared"
    report = prepare_manifest_inputs(manifest_path=manifest_path, output=output, repo=source_root)
    assert report["passed"]
    assert (output / "data" / "input.bin").read_bytes() == b"fixture"
    assert (output / "preparation.json").is_file()
