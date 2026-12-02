import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import nicsec.__main__ as cli


def _write_swap_config(tmp_path, **overrides):
    train = tmp_path / "train"
    train.mkdir()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    Image.fromarray(image, mode="RGB").save(train / "base.png")
    Image.fromarray(image, mode="RGB").save(train / "target.png")
    experiment = {
        "name": "one",
        "data_root": str(tmp_path),
        "base_name": "base.png",
        "tgt_name": "target.png",
        "save_name": "adv.png",
        "image_size": 8,
        "compressor": "jpeg",
        "model_id": "my_mbt2018_mean",
        "quality": 6,
        "lr": 0.1,
        "num_steps": 1,
        "patch_coef": 0.5,
        "bg_coef": 0,
        "tv_coef": 0,
        "sim_coef": 0,
        "viz_name": None,
        "boxA": [0, 0, 2, 2],
        "boxB": [4, 4, 6, 6],
        "device": "cpu",
        "seed": 17,
    }
    experiment.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"continue_on_error": False, "experiments": [experiment]}))
    return path


def test_validate_rejects_invalid_config_without_running_attack(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"experiments": [{"name": "bad", "compressor": "unknown"}]}))
    assert cli.main(["validate", "--config", str(path)]) == cli.EXIT_INVALID_CONFIG


def test_run_writes_terminal_result_and_refuses_overwrite(tmp_path, monkeypatch):
    config_path = _write_swap_config(tmp_path)
    from nicsec import run_patch_swap_experiments as runner

    monkeypatch.setattr(
        runner,
        "run_experiment_subprocess",
        lambda config: ({"status": "success", "collision_found": False, "final_hamming": 3}, "worker\n"),
    )
    output = tmp_path / "run"
    assert cli.main(["run", "patch-swap", "--config", str(config_path), "--output", str(output)]) == 0
    result_path = output / "runs" / "one" / "result.json"
    result = json.loads(result_path.read_text())
    assert result["status"] == "success"
    assert result["final_hamming"] == 3
    assert result["error"] is None
    assert not list(output.rglob("*.tmp"))
    assert cli.main(["run", "patch-swap", "--config", str(config_path), "--output", str(output)]) == cli.EXIT_INVALID_CONFIG


def test_analyze_reports_incomplete_runs_and_is_read_only(tmp_path, capsys):
    run_dir = tmp_path / "run"
    unfinished = run_dir / "runs" / "unfinished"
    unfinished.mkdir(parents=True)
    (unfinished / "manifest.json").write_text("{}")
    before = hashlib.sha256((unfinished / "manifest.json").read_bytes()).hexdigest()

    assert cli.main(["analyze", str(run_dir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_count"] == 0
    assert report["incomplete_results"] == [str(unfinished)]
    assert hashlib.sha256((unfinished / "manifest.json").read_bytes()).hexdigest() == before


def test_analyze_bundled_saved_result(capsys):
    example = Path(__file__).resolve().parents[1] / "examples" / "saved-result"

    assert cli.main(["analyze", str(example)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_count"] == 1
    assert report["status_counts"] == {"success": 1}
    assert report["metrics"]["patch_psnr"]["mean"] == 28.0


def test_analyze_rejects_mixed_comparison_settings(tmp_path, capsys):
    run_dir = tmp_path / "run"
    for name, quality in (("first", 1), ("second", 2)):
        child = run_dir / "runs" / name
        child.mkdir(parents=True)
        (child / "manifest.json").write_text(
            json.dumps({"attack": "patch-swap", "config": {"quality": quality, "compressor": "jpeg"}})
        )
        (child / "result.json").write_text(
            json.dumps({"status": "success", "collision_found": False, "experiment_name": name})
        )

    assert cli.main(["analyze", str(run_dir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["comparison"]["valid"] is False
    assert report["metrics"] == {}
    assert len(report["comparison"]["groups"]) == 2


def test_reference_preflight_has_a_nonzero_mismatch_exit(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"runtime": {"python": "3.0.0", "cuda_available": True}, "execution": {"device": "cuda:0"}})
    )
    assert cli.main(["preflight", "--manifest", str(manifest)]) == cli.EXIT_REFERENCE_MISMATCH


def test_standalone_preflight_does_not_require_an_experiment_seed(tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runtime": {}, "execution": {"device": "cpu", "seed": 17}}))
    assert cli.main(["preflight", "--manifest", str(manifest), "--device", "cpu"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not any(item.startswith("seed:") for item in report["mismatches"])


def test_reference_manifest_preflight_checks_every_selected_experiment(tmp_path, monkeypatch):
    config_path = _write_swap_config(tmp_path, name="first")
    config = json.loads(config_path.read_text())
    second = dict(config["experiments"][0])
    second["name"] = "second"
    second["seed"] = 18
    config["experiments"].append(second)
    config_path.write_text(json.dumps(config))

    calls = []

    def fake_preflight(path, device, seed):
        calls.append((path, device, seed))
        return {"passed": True, "mismatches": []}

    monkeypatch.setattr(cli, "_check_reference_manifest", fake_preflight)
    assert cli.main(
        [
            "run",
            "patch-swap",
            "--config",
            str(config_path),
            "--output",
            str(tmp_path / "run"),
            "--dry-run",
            "--reference-manifest",
            str(tmp_path / "manifest.json"),
        ]
    ) == 0
    assert calls == [
        (str(tmp_path / "manifest.json"), "cpu", 17),
        (str(tmp_path / "manifest.json"), "cpu", 18),
    ]


def test_reference_manifest_implies_explicit_reproducibility(tmp_path):
    config_path = _write_swap_config(tmp_path)
    config = json.loads(config_path.read_text())
    del config["experiments"][0]["seed"]
    config_path.write_text(json.dumps(config))
    assert cli.main(
        [
            "validate",
            "--config",
            str(config_path),
            "--reference-manifest",
            str(tmp_path / "manifest.json"),
        ]
    ) == cli.EXIT_INVALID_CONFIG


def test_compare_command_reports_exact_mismatches(tmp_path, capsys):
    reference = tmp_path / "reference" / "runs" / "one"
    candidate = tmp_path / "candidate" / "runs" / "one"
    reference.mkdir(parents=True)
    candidate.mkdir(parents=True)
    (reference / "result.json").write_text(json.dumps({"status": "success", "final_hamming": 0}))
    (candidate / "result.json").write_text(json.dumps({"status": "success", "final_hamming": 1}))
    report_path = tmp_path / "comparison.json"

    assert cli.main(
        ["compare", "--reference", str(reference.parent.parent), "--candidate", str(candidate.parent.parent), "--report", str(report_path)]
    ) == cli.EXIT_RUN_FAILED
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is False
    assert report["runs"][0]["mismatches"][0]["field"] == "final_hamming"
    assert json.loads(report_path.read_text())["passed"] is False
