"""Opt-in comparisons against the small, versioned Phase 0 attack fixtures.

The default suite validates fixture metadata and checks the hashes of local
reference files. It never downloads data or loads a checkpoint. Set
``NICSEC_RUN_GOLDEN=1`` to execute the short GPU comparisons.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
import torch

from nicsec.baseline_capture import reference_preflight


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "phase0"
RUN_GOLDEN = os.environ.get("NICSEC_RUN_GOLDEN") == "1"
GPU_GOLDEN_AVAILABLE = RUN_GOLDEN and torch.cuda.is_available()


def _load(name: str) -> dict:
    return json.loads((FIXTURE_ROOT / name).read_text(encoding="utf-8"))


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _saved_image_tensor_sha256(tensor: torch.Tensor) -> str:
    array = (
        tensor.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0) * 255
    ).to(torch.uint8).contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _assert_result_fields(candidate: dict, reference: dict) -> None:
    for key, expected in reference.items():
        assert key in candidate, f"candidate result is missing {key}"
        assert candidate[key] == expected, key


def _assert_neural_fields(candidate: dict, reference: dict) -> None:
    """Compare neural outputs exactly on the preflight-approved runtime."""
    for key, expected in reference.items():
        assert key in candidate, f"candidate result is missing {key}"
        actual = candidate[key]
        assert actual == expected, key


def _assert_neural_trace_fields(candidate: dict, reference: dict) -> None:
    _assert_neural_fields(candidate, reference)


def _assert_trace_fields(trace: dict, reference: dict) -> None:
    events = {event["event"]: event for event in trace["events"]}
    for event_name, expected in reference.items():
        actual = events[event_name]
        for key, value in expected.items():
            if key == "adversarial_tensor_sha256":
                tensor = actual["adversarial_tensor"]
                if isinstance(tensor, dict):
                    assert tensor["sha256"] == value
                else:
                    assert _tensor_sha256(tensor) == value
            elif isinstance(value, dict) and "sha256" in value:
                tensor = actual[key]
                assert _tensor_sha256(tensor) == value["sha256"]
                assert list(tensor.shape) == value["shape"]
                assert str(tensor.dtype).removeprefix("torch.") == value["dtype"]
            else:
                assert actual[key] == value, f"trace.{event_name}.{key}"


def test_reference_fixtures_are_versioned_and_complete():
    scramble = _load("patch_scramble_kodak_jpeg_1step_reference.json")
    swap = _load("patch_swap_docvqa_jpeg_1step_reference.json")
    neural = _load("patch_swap_docvqa_neural_q6_1step_reference.json")
    fixtures = (
        (scramble, "patch_scramble_kodak_jpeg_1step_capture.json"),
        (swap, "patch_swap_docvqa_jpeg_1step_capture.json"),
        (neural, "patch_swap_docvqa_neural_q6_1step_capture.json"),
    )
    for fixture, capture_name in fixtures:
        assert fixture["schema_version"] == 3
        assert fixture["config"]
        assert fixture["result"]
        assert fixture["attack"] in {"patch_scramble", "patch_swap"}
        assert fixture["capture"]["source_commit"] == "5a529660f8495d025dab11fd9bc25d754967012d"
        assert fixture["capture"]["process_isolation"] == "fresh subprocess"
        assert fixture["config"]["seed"] == 17
        assert "<" not in fixture["capture"]["capture_command"]
        assert f'--config "$NICSEC_REPO/tests/fixtures/phase0/{capture_name}"' in fixture["capture"]["capture_command"]
        capture_experiment = _load(capture_name)["experiments"][0]
        for key, value in fixture["config"].items():
            if key not in {"data_root", "device", "output_dir"}:
                assert capture_experiment[key] == value, f"{capture_name}:{key}"
        assert "expected_artifacts" in fixture
        assert fixture["trace_contract"]["timing"] == ["before_optimizer_step", "after_optimizer_step"]

    assert scramble["best_adversarial_sha256"]
    assert swap["adversarial_sha256"]
    assert swap["saved_image_sha256"]
    assert "trace" in scramble and "trace" in swap and "trace" in neural

    manifest = _load("reference_manifest.json")
    assert manifest["schema_version"] == 3
    assert manifest["reference"]["reference_commit"] == "5a529660f8495d025dab11fd9bc25d754967012d"
    assert manifest["environment"]["environment_yml_sha256"] == hashlib.sha256(
        (REPO_ROOT / "environment.yml").read_bytes()
    ).hexdigest()
    assert manifest["environment"]["lock_file"] == "environment-reference-linux-64.yml"
    assert manifest["environment"]["lock_sha256"] == hashlib.sha256(
        (REPO_ROOT / manifest["environment"]["lock_file"]).read_bytes()
    ).hexdigest()
    assert manifest["runtime"]["cpu_threads"] > 0
    assert manifest["determinism"]["seed"] == 17
    assert manifest["model_mode"] == "train"
    assert manifest["entropy_backend"] == "compressai.entropy_models"
    assert manifest["precision"]["model_dtype"] == "torch.float32"
    assert manifest["thread_settings"]["torch_threads"] == 96
    assert len(manifest["imagenette_order"]) == 8
    assert len([item for item in manifest["inputs"] if item["role"] == "imagenette_matrix_input"]) == 8
    assert len([item for item in manifest["inputs"] if item["role"].startswith("docvqa_")]) == 12
    assert manifest["preparation"] == [
        "load inputs in the listed order",
        "convert RGB images to float tensors in [0, 1]",
        "resize to 64x64 with the repository image preprocessing",
        "seed Python, NumPy, and Torch with 17",
        "run one optimizer step with the recorded configuration",
    ]
    for item in manifest["inputs"]:
        relative_path = Path(item["path"])
        assert not relative_path.is_absolute()
        assert ".." not in relative_path.parts
        assert item["exists"] and item["bytes"] > 0
        assert len(bytes.fromhex(item["sha256"])) == 32
        if relative_path.parts[0] != "data":
            _assert_manifest_input(REPO_ROOT / relative_path, item)


def _assert_manifest_input(path, item):
    assert item["exists"] and path.is_file()
    assert item["bytes"] == path.stat().st_size
    assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_available_reference_dataset_files_match_manifest():
    missing = []
    for item in _load("reference_manifest.json")["inputs"]:
        relative_path = Path(item["path"])
        if relative_path.parts[0] != "data":
            continue
        path = REPO_ROOT / relative_path
        if not path.exists():
            missing.append(item["path"])
            continue
        _assert_manifest_input(path, item)
    if missing:
        pytest.skip(f"{len(missing)} reference dataset files are absent; see the research input guide")


@pytest.mark.golden
@pytest.mark.skipif(
    not GPU_GOLDEN_AVAILABLE,
    reason="set NICSEC_RUN_GOLDEN=1 with a CUDA-capable PyTorch runtime for GPU golden runs",
)
def test_patch_scramble_matches_versioned_gpu_fixture(tmp_path, monkeypatch):
    reference = _load("patch_scramble_kodak_jpeg_1step_reference.json")
    monkeypatch.chdir(REPO_ROOT / "nicsec")
    import sys

    sys.path.insert(0, str(REPO_ROOT / "nicsec"))
    import patch_scramble

    cfg = dict(reference["config"])
    cfg["output_dir"] = str(tmp_path / "artifacts")
    cfg["device"] = os.environ.get("NICSEC_GOLDEN_DEVICE", cfg["device"])
    preflight = reference_preflight(_load("reference_manifest.json"), device=cfg["device"], raise_on_mismatch=False)
    assert preflight["passed"], preflight["mismatches"]
    trace = {}
    candidate = patch_scramble.run_patch_scramble(cfg, trace=trace)

    for key, expected in reference["result"].items():
        actual = candidate[key]
        assert actual == expected, key
    selected = next(event for event in trace["events"] if event["event"] == "batch_finished")
    assert _tensor_sha256(selected["best_result"]["x_adv"]) == reference["best_adversarial_sha256"]
    assert "callback" not in trace["resolved_config"]
    _assert_trace_fields(trace, reference["trace"])
    for event in trace["events"]:
        if event["event"] in {"pre_update", "post_update"}:
            assert event["phase"] == event["event"]
            assert event["timing"] in {"before_optimizer_step", "after_optimizer_step"}


@pytest.mark.golden
@pytest.mark.skipif(
    not GPU_GOLDEN_AVAILABLE,
    reason="set NICSEC_RUN_GOLDEN=1 with a CUDA-capable PyTorch runtime for GPU golden runs",
)
def test_patch_swap_matches_versioned_gpu_fixture(tmp_path):
    reference = _load("patch_swap_docvqa_jpeg_1step_reference.json")
    source_root = REPO_ROOT / "data" / "docvqa"
    local_root = tmp_path / "docvqa"
    (local_root / "train").mkdir(parents=True)
    for name in (reference["config"]["base_name"], reference["config"]["tgt_name"]):
        shutil.copy2(source_root / "train" / name, local_root / "train" / name)

    import sys

    sys.path.insert(0, str(REPO_ROOT / "nicsec"))
    import patch_swap

    cfg = dict(reference["config"])
    cfg["data_root"] = str(local_root) + "/"
    cfg["output_dir"] = str(tmp_path / "artifacts")
    cfg["device"] = os.environ.get("NICSEC_GOLDEN_DEVICE", "cuda:0")
    preflight = reference_preflight(_load("reference_manifest.json"), device=cfg["device"], raise_on_mismatch=False)
    assert preflight["passed"], preflight["mismatches"]
    trace = {}
    candidate = patch_swap.run_patch_swap(cfg, trace=trace)

    _assert_result_fields(candidate, reference["result"])
    _assert_trace_fields(trace, reference["trace"])
    finished = next(event for event in trace["events"] if event["event"] == "finished")
    assert _tensor_sha256(finished["adversarial_tensor"]) == reference["adversarial_sha256"]
    assert hashlib.sha256(Path(candidate["saved_image_path"]).read_bytes()).hexdigest() == reference["saved_image_sha256"]
    for event in trace["events"]:
        if event["event"] == "pre_update":
            assert {"loss_tgt", "loss_swap", "loss_bg", "loss_tv", "loss_sim"} <= set(event)
            assert event["phase"] == "pre_update"
            assert event["timing"] == "before_optimizer_step"


@pytest.mark.golden
@pytest.mark.skipif(
    not GPU_GOLDEN_AVAILABLE,
    reason="set NICSEC_RUN_GOLDEN=1 with a CUDA-capable PyTorch runtime for GPU golden runs",
)
@pytest.mark.parametrize("mutation", ("objective", "rounding", "box", "clamp"))
def test_patch_swap_golden_rejects_production_semantic_mutations(tmp_path, monkeypatch, mutation):
    """The mutation gate executes production behavior, rather than editing fixture data."""
    reference = _load("patch_swap_docvqa_jpeg_1step_reference.json")
    source_root = REPO_ROOT / "data" / "docvqa"
    local_root = tmp_path / "docvqa"
    (local_root / "train").mkdir(parents=True)
    for name in (reference["config"]["base_name"], reference["config"]["tgt_name"]):
        shutil.copy2(source_root / "train" / name, local_root / "train" / name)

    import sys

    sys.path.insert(0, str(REPO_ROOT / "nicsec"))
    import patch_swap

    cfg = dict(reference["config"])
    cfg["data_root"] = str(local_root) + "/"
    cfg["output_dir"] = str(tmp_path / "artifacts")
    cfg["device"] = os.environ.get("NICSEC_GOLDEN_DEVICE", "cuda:0")
    preflight = reference_preflight(_load("reference_manifest.json"), device=cfg["device"], raise_on_mismatch=False)
    assert preflight["passed"], preflight["mismatches"]

    baseline = patch_swap.run_patch_swap(dict(cfg))
    _assert_result_fields(baseline, reference["result"])
    if mutation == "objective":
        original_optimize = patch_swap.optimize_patch_swap

        def mutated_optimize(state, run_cfg, device, observation=None):
            mutated_cfg = dict(run_cfg)
            # TV is nonzero at the initial state, so this changes the first-step gradient.
            mutated_cfg["tv_coef"] = 0.25
            return original_optimize(state, mutated_cfg, device, observation)

        monkeypatch.setattr(patch_swap, "optimize_patch_swap", mutated_optimize)
    elif mutation == "rounding":
        original_round = patch_swap.torch.round

        def mutated_round(value, *args, **kwargs):
            return original_round(value, *args, **kwargs) + 1

        monkeypatch.setattr(patch_swap.torch, "round", mutated_round)
    else:
        original_clamp = patch_swap.clamp_box_xyxy

        def mutated_clamp(box, size):
            x1, y1, x2, y2 = original_clamp(box, size)
            if mutation == "box":
                return x1, y1, min(size, x1 + x2), min(size, y1 + y2)
            return x1, y1, min(size, x2 + 1), y2

        monkeypatch.setattr(patch_swap, "clamp_box_xyxy", mutated_clamp)

    mutated = patch_swap.run_patch_swap(dict(cfg, output_dir=str(tmp_path / "mutated")))
    assert mutated["status"] == "success"
    assert any(mutated[key] != baseline[key] for key in reference["result"])
    with pytest.raises(AssertionError):
        _assert_result_fields(mutated, reference["result"])


@pytest.mark.golden
@pytest.mark.skipif(
    not GPU_GOLDEN_AVAILABLE,
    reason="set NICSEC_RUN_GOLDEN=1 with a CUDA-capable PyTorch runtime for GPU golden runs",
)
def test_neural_patch_swap_matches_versioned_gpu_fixture(tmp_path, monkeypatch):
    """Run one genuine neural step using only the versioned local inputs/cache."""
    reference = _load("patch_swap_docvqa_neural_q6_1step_reference.json")
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / reference["checkpoint"]["filename"]
    if not checkpoint.is_file():
        pytest.skip("local neural checkpoint is unavailable; golden tests never download it")
    assert checkpoint.stat().st_size == reference["checkpoint"]["bytes"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == reference["checkpoint"]["sha256"]

    source_root = REPO_ROOT
    local_root = tmp_path / "docvqa"
    (local_root / "train").mkdir(parents=True)
    for item in reference["inputs"]:
        source = source_root / item["path"]
        assert source.is_file()
        assert source.stat().st_size == item["bytes"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == item["sha256"]
        shutil.copy2(source, local_root / "train" / Path(item["path"]).name)

    # A cache miss must fail this test instead of downloading an unrecorded model.
    def fail_download(*args, **kwargs):
        raise AssertionError("neural golden test attempted a checkpoint download")

    monkeypatch.setattr(torch.hub, "download_url_to_file", fail_download)

    import nicsec.patch_swap as patch_swap

    cfg = dict(reference["config"])
    cfg["data_root"] = str(local_root) + "/"
    cfg["output_dir"] = str(tmp_path / "artifacts")
    cfg["device"] = os.environ.get("NICSEC_GOLDEN_DEVICE", "cuda:0")
    preflight = reference_preflight(_load("reference_manifest.json"), device=cfg["device"], raise_on_mismatch=False)
    assert preflight["passed"], preflight["mismatches"]
    trace = {}
    candidate = patch_swap.run_patch_swap(cfg, trace=trace)

    _assert_neural_fields(candidate, reference["result"])
    assert hashlib.sha256(Path(candidate["saved_image_path"]).read_bytes()).hexdigest() == reference["saved_image_sha256"]
    _assert_trace_fields(trace, reference["trace"])
    finished = next(event for event in trace["events"] if event["event"] == "finished")
    assert _tensor_sha256(finished["adversarial_tensor"]) == reference["adversarial_sha256"]
    pre_update = next(event for event in trace["events"] if event["event"] == "pre_update")
    _assert_neural_trace_fields(pre_update, reference["trace"]["pre_update"])
    post_update = next(event for event in trace["events"] if event["event"] == "post_update")
    _assert_neural_trace_fields(post_update, reference["trace"]["post_update"])
