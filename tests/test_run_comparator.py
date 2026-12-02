import json

from nicsec.baseline_capture import compare_run_directories


def _write_run(root, *, artifact_name, artifact_bytes=b"png-bytes", config=None, inputs=None):
    run = root / "runs" / "one"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    artifact = artifacts / artifact_name
    artifact.write_bytes(artifact_bytes)
    (run / "result.json").write_text(
        json.dumps(
            {
                "status": "success",
                "final_hamming": 0,
                "best_png_path": str(artifact),
                "artifacts": {"best_png_path": str(artifact)},
            }
        )
    )
    resolved_config = {
        "lr": 0.001,
        "boxA": [1, 2, 3, 4],
        "output_dir": str(artifacts),
        "data_root": str(run / "data"),
    }
    if config:
        resolved_config.update(config)
    manifest = {
        "schema_version": 3,
        "attack": "patch-scramble",
        "experiment_name": "one",
        "config": resolved_config,
        "config_path": str(run / "config.json"),
        "output_dir": str(run),
        "command": ["nicsec", "run", "--output", str(root)],
        "timing": {"started_at": "2026-01-01T00:00:00Z", "ended_at": "2026-01-01T00:00:01Z"},
        "execution": {"seed": 17, "device": "cpu"},
        "seed": 17,
        "device": "cpu",
        "inputs": inputs or [
            {
                "role": "selected_image",
                "order": 0,
                "path": str(run / "data" / "image.png"),
                "kind": "file",
                "exists": True,
                "bytes": 3,
                "sha256": "input-digest",
            }
        ],
        "model": {"compressor": "jpeg", "model_id": "my_mbt2018_mean", "quality": 1, "checkpoint": None},
        "runtime": {"python": "3.12.12", "packages": {"torch": "2.9.1"}, "cuda_available": False},
    }
    (run / "manifest.json").write_text(json.dumps(manifest))


def test_identical_runs_ignore_timestamped_artifact_names_and_run_paths(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    _write_run(reference, artifact_name="best_20260101_000000.png")
    _write_run(candidate, artifact_name="best_20260101_000001.png")

    report = compare_run_directories(reference, candidate)

    assert report["passed"] is True
    assert report["runs"][0]["mismatches"] == []


def test_changed_algorithm_config_or_input_identity_fails(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    _write_run(reference, artifact_name="best.png")
    _write_run(candidate, artifact_name="best.png", config={"lr": 0.002})

    report = compare_run_directories(reference, candidate)

    assert report["passed"] is False
    assert any(item["field"] == "manifest.config.lr" for item in report["runs"][0]["mismatches"])

    candidate = tmp_path / "candidate-input"
    _write_run(
        candidate,
        artifact_name="best.png",
        inputs=[
            {
                "role": "selected_image",
                "order": 0,
                "path": "somewhere-else/image.png",
                "kind": "file",
                "exists": True,
                "bytes": 4,
                "sha256": "different-input-digest",
            }
        ],
    )
    report = compare_run_directories(reference, candidate)
    assert any(item["field"].startswith("manifest.inputs") for item in report["runs"][0]["mismatches"])


def test_changed_artifact_bytes_fail_even_when_result_and_role_match(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    _write_run(reference, artifact_name="best_20260101_000000.png", artifact_bytes=b"reference")
    _write_run(candidate, artifact_name="best_20260101_000001.png", artifact_bytes=b"candidate")

    report = compare_run_directories(reference, candidate)

    assert report["passed"] is False
    assert any(item["field"] == "artifacts.best_png_path" for item in report["runs"][0]["mismatches"])


def test_declared_artifact_paths_fail_when_both_files_are_missing(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    _write_run(reference, artifact_name="best_20260101_000000.png")
    _write_run(candidate, artifact_name="best_20260101_000001.png")
    next((reference / "runs" / "one" / "artifacts").iterdir()).unlink()
    next((candidate / "runs" / "one" / "artifacts").iterdir()).unlink()

    report = compare_run_directories(reference, candidate)

    assert report["passed"] is False
    mismatch = next(item for item in report["runs"][0]["mismatches"] if item["field"] == "artifacts.best_png_path")
    assert mismatch["expected"]["exists"] is False
    assert mismatch["observed"]["exists"] is False


def test_manifest_required_artifact_must_be_declared_by_result(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    for root in (reference, candidate):
        _write_run(root, artifact_name="best.png")
        run = root / "runs" / "one"
        result = json.loads((run / "result.json").read_text())
        result.pop("best_png_path")
        result.pop("artifacts")
        (run / "result.json").write_text(json.dumps(result))
        manifest = json.loads((run / "manifest.json").read_text())
        manifest["expected_artifacts"] = ["best_png_path"]
        (run / "manifest.json").write_text(json.dumps(manifest))

    report = compare_run_directories(reference, candidate)

    assert report["passed"] is False
    mismatch = next(item for item in report["runs"][0]["mismatches"] if item["field"] == "artifacts.best_png_path")
    assert mismatch["expected"] == {"required": True, "path_declared": False}
    assert mismatch["observed"] == {"required": True, "path_declared": False}


def test_legacy_result_only_directories_remain_comparable(tmp_path):
    reference = tmp_path / "reference" / "runs" / "one"
    candidate = tmp_path / "candidate" / "runs" / "one"
    reference.mkdir(parents=True)
    candidate.mkdir(parents=True)
    payload = {"status": "success", "final_hamming": 0}
    (reference / "result.json").write_text(json.dumps(payload))
    (candidate / "result.json").write_text(json.dumps(payload))

    assert compare_run_directories(reference.parent.parent, candidate.parent.parent)["passed"] is True
