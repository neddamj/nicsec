import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from skimage.metrics import structural_similarity


REPO_ROOT = Path(__file__).resolve().parents[1]
NICSEC_ROOT = REPO_ROOT / "nicsec"
if str(NICSEC_ROOT) not in sys.path:
    sys.path.insert(0, str(NICSEC_ROOT))


@pytest.fixture(scope="module")
def patch_swap():
    return importlib.import_module("patch_swap")


def test_default_data_root_keeps_docvqa_coordinates(patch_swap, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert Path(patch_swap.CONFIG["data_root"]) == REPO_ROOT / "data" / "docvqa"
    assert patch_swap.CONFIG["data_root"].endswith(os.sep)
    assert patch_swap.CONFIG["boxA"] == patch_swap.CONFIG["boxB"] == [390, 395, 40, 30]


def _write_pair(root, base, target, size=8):
    train = Path(root) / "train"
    train.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(base, dtype=np.uint8), mode="RGB").save(train / "base.png")
    Image.fromarray(np.asarray(target, dtype=np.uint8), mode="RGB").save(train / "target.png")
    return train


class _FakeCompressor:
    def __init__(self, target=b"same", adv=None):
        self.target = target
        self.adv = adv
        self.compress_calls = 0

    def compress_till_rounding(self, x):
        return {"y_hat": [x]}

    def compress(self, x):
        self.compress_calls += 1
        if self.adv is None:
            value = self.target
        elif self.compress_calls <= 2:
            value = self.target
        else:
            value = self.adv
        return {"strings": [[value]]}


def _run_cfg(root, output_dir, **overrides):
    cfg = {
        "data_root": str(root),
        "base_name": "base.png",
        "tgt_name": "target.png",
        "save_name": "saved.png",
        "image_size": 8,
        "compressor": "neural",
        "model_id": "fake",
        "quality": 1,
        "lr": 0.1,
        "num_steps": 1,
        "patch_coef": 0.5,
        "bg_coef": 0,
        "tv_coef": 0,
        "sim_coef": 0,
        "viz_name": None,
        "output_dir": str(output_dir),
        "boxA": [0, 0, 2, 2],
        "boxB": [4, 4, 6, 6],
        "device": "cpu",
    }
    cfg.update(overrides)
    return cfg


def _install_fake_compressor(monkeypatch, patch_swap, fake):
    monkeypatch.setattr(patch_swap, "NeuralCompressor", lambda **_: fake)


def test_import_is_side_effect_free_and_run_is_callable(tmp_path):
    script = (
        "import sys; sys.path.insert(0, 'nicsec'); "
        "import patch_swap; assert callable(patch_swap.run_patch_swap); print('import-ok')"
    )
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = str(tmp_path / "mplconfig")
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert completed.stdout == "import-ok\n"
    assert completed.stderr == ""


def test_transform_uses_xyxy_and_clamp_rounds_inside_canvas(patch_swap):
    image = Image.fromarray(np.zeros((2, 4, 3), dtype=np.uint8), mode="RGB")
    boxes = torch.tensor([[0, 0, 2, 1], [2, 1, 4, 2]], dtype=torch.float32)
    transformed, resized = patch_swap.apply_det_transform(image, boxes, 8)
    assert transformed.shape == (3, 8, 8)
    assert torch.equal(resized, torch.tensor([[0, 0, 4, 4], [4, 4, 8, 8]], dtype=torch.float32))
    assert patch_swap.clamp_box_xyxy([-2.4, 3.6, 99, 7.4], 8) == (0, 4, 8, 7)
    assert patch_swap.clamp_box_xyxy([7.6, 7.6, 0, 0], 8) == (7, 7, 8, 8)


def test_patch_size_validation_happens_before_compressor(tmp_path, patch_swap):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    _write_pair(tmp_path, image, image)
    cfg = _run_cfg(tmp_path, tmp_path / "out", boxA=[0, 0, 2, 2], boxB=[4, 4, 5, 6])
    with pytest.raises(ValueError, match="same width and height"):
        patch_swap.run_patch_swap(cfg)


def test_total_variation_and_quality_metric_edges(patch_swap):
    x = torch.tensor([[[[0.0, 1.0], [2.0, 4.0]]]])
    assert patch_swap.total_variation(x).item() == pytest.approx(4.0)
    assert patch_swap.total_variation(torch.zeros(1, 1, 2, 2)).item() == 0

    assert patch_swap._resolve_ssim_win_size(8, 10, 11) == 7
    assert patch_swap._resolve_ssim_win_size(4, 4, 4) == 3
    with pytest.raises(ValueError):
        patch_swap._resolve_ssim_win_size(0, 4, 11)

    image = torch.rand(1, 3, 8, 8)
    assert patch_swap.ssim_torch(image, image).item() == pytest.approx(1.0)
    assert torch.isinf(patch_swap.psnr_torch(image, image))
    assert patch_swap.psnr_torch(torch.zeros_like(image), torch.ones_like(image)).item() == pytest.approx(0.0)
    with pytest.raises(ValueError):
        patch_swap.ssim_torch(image[0], image)
    with pytest.raises(ValueError):
        patch_swap.ssim_torch(image, image[:, :, :, :-1])


def test_loss_trace_covers_target_swap_background_and_tv(tmp_path, monkeypatch, patch_swap):
    base = np.zeros((8, 8, 3), dtype=np.uint8)
    base[:, 4:, :] = 255
    target = np.full((8, 8, 3), 64, dtype=np.uint8)
    _write_pair(tmp_path, base, target)
    fake = _FakeCompressor(target=b"target", adv=b"different")
    _install_fake_compressor(monkeypatch, patch_swap, fake)
    trace = {}
    cfg = _run_cfg(
        tmp_path,
        tmp_path / "out",
        num_steps=1,
        patch_coef=0.7,
        bg_coef=2.0,
        tv_coef=0.3,
        sim_coef=1.4,
    )
    result = patch_swap.run_patch_swap(cfg, trace=trace)
    assert result["status"] == "success"
    event = next(item for item in trace["events"] if item["event"] == "pre_update")
    x_base = torch.from_numpy(base).permute(2, 0, 1).float().div(255).unsqueeze(0)
    x_tgt = torch.from_numpy(target).permute(2, 0, 1).float().div(255).unsqueeze(0)
    target_loss = torch.mean((x_base - torch.round(x_tgt)) ** 2).item()
    patch_a = x_base[:, :, 0:2, 0:2]
    patch_b = x_base[:, :, 4:6, 4:6]
    swap_loss = (torch.mean((patch_a - patch_b) ** 2) + torch.mean((patch_b - patch_a) ** 2)).item()
    expected = target_loss + 0.7 * swap_loss + 0.3 * patch_swap.total_variation(x_base).item()
    assert event["loss_tgt"] == pytest.approx(target_loss)
    assert event["loss_swap"] == pytest.approx(swap_loss)
    assert event["loss_bg"] == pytest.approx(0.0)
    assert event["loss"] == pytest.approx(expected)


def test_trace_records_nonzero_similarity_tv_and_objective_components(
    tmp_path, monkeypatch, patch_swap
):
    """The trace exposes each legacy objective term, including after an update."""
    base = np.zeros((8, 8, 3), dtype=np.uint8)
    base[:, 4:, :] = 255
    target = np.full((8, 8, 3), 96, dtype=np.uint8)
    _write_pair(tmp_path, base, target)
    fake = _FakeCompressor(target=b"target", adv=b"different")
    _install_fake_compressor(monkeypatch, patch_swap, fake)

    # Keep the first post-update tensor so the expected step-1 terms are
    # calculated from the attack's actual state rather than copied from it.
    updated = []
    real_adam = patch_swap.torch.optim.Adam

    class RecordingAdam:
        def __init__(self, params, *args, **kwargs):
            self._params = list(params)
            self._optimizer = real_adam(self._params, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._optimizer, name)

        def step(self, *args, **kwargs):
            result = self._optimizer.step(*args, **kwargs)
            updated.append(self._params[0].detach().clone())
            return result

    monkeypatch.setattr(patch_swap.torch.optim, "Adam", RecordingAdam)
    trace = {}
    cfg = _run_cfg(
        tmp_path,
        tmp_path / "out",
        num_steps=2,
        patch_coef=0.7,
        bg_coef=0.0,
        tv_coef=0.3,
        sim_coef=1.4,
    )
    result = patch_swap.run_patch_swap(cfg, trace=trace)
    assert result["status"] == "success"
    event = next(item for item in trace["events"] if item["event"] == "pre_update" and item["step"] == 1)
    x = updated[0]
    x_base = torch.from_numpy(base).permute(2, 0, 1).float().div(255).unsqueeze(0)
    x_tgt = torch.from_numpy(target).permute(2, 0, 1).float().div(255).unsqueeze(0)
    patch_a = x[:, :, 0:2, 0:2]
    patch_b = x[:, :, 4:6, 4:6]
    base_a = x_base[:, :, 0:2, 0:2]
    base_b = x_base[:, :, 4:6, 4:6]
    loss_tgt = torch.mean((x - torch.round(x_tgt)) ** 2).item()
    loss_swap_a = torch.mean((patch_a - base_b) ** 2).item()
    loss_swap_b = torch.mean((patch_b - base_a) ** 2).item()
    loss_swap = loss_swap_a + loss_swap_b
    loss_tv = patch_swap.total_variation(x).item()
    loss_sim = torch.mean((x - x_base) ** 2).item()
    expected = loss_tgt + cfg["patch_coef"] * loss_swap + cfg["tv_coef"] * loss_tv + cfg["sim_coef"] * loss_sim
    assert loss_tv > 0
    assert loss_sim > 0
    assert event["loss_tgt"] == pytest.approx(loss_tgt)
    assert event["loss_swap_a"] == pytest.approx(loss_swap_a)
    assert event["loss_swap_b"] == pytest.approx(loss_swap_b)
    assert event["loss_swap"] == pytest.approx(loss_swap)
    assert event["loss_tv"] == pytest.approx(loss_tv)
    assert event["loss_sim"] == pytest.approx(loss_sim)
    assert event["loss"] == pytest.approx(expected)


def test_all_quality_metrics_match_independent_attack_result_calculation(
    tmp_path, monkeypatch, patch_swap
):
    base = np.zeros((8, 8, 3), dtype=np.uint8)
    base[:, 4:, :] = 255
    target = np.full((8, 8, 3), 96, dtype=np.uint8)
    _write_pair(tmp_path, base, target)
    _install_fake_compressor(monkeypatch, patch_swap, _FakeCompressor(target=b"target", adv=b"different"))

    captured = {}
    original_metrics = patch_swap.compute_patch_swap_metrics

    def capture_metrics(cfg, state, x_adv):
        captured["x_adv"] = x_adv.detach().clone()
        captured["state"] = state
        return original_metrics(cfg, state, x_adv)

    monkeypatch.setattr(patch_swap, "compute_patch_swap_metrics", capture_metrics)
    result = patch_swap.run_patch_swap(_run_cfg(tmp_path, tmp_path / "out"))
    x_adv = captured["x_adv"]
    state = captured["state"]
    x_base = state["x_base"].unsqueeze(0)
    x_tgt = state["x_tgt"]
    x_patch = x_adv[:, :, 0:2, 0:2]
    tgt_patch = x_tgt[:, :, 0:2, 0:2]
    base_patch = x_base[:, :, 0:2, 0:2]

    def reference_ssim(left, right):
        win_size = min(7, left.shape[-2], left.shape[-1])
        if win_size % 2 == 0:
            win_size -= 1
        values = []
        for left_i, right_i in zip(left.cpu().permute(0, 2, 3, 1).numpy(), right.cpu().permute(0, 2, 3, 1).numpy()):
            values.append(structural_similarity(
                left_i, right_i, data_range=1.0, channel_axis=2,
                gaussian_weights=True, sigma=1.5,
                    use_sample_covariance=False, win_size=win_size,
            ))
        return float(np.clip(np.mean(values), 0.0, 1.0))

    def reference_metrics(left, right):
        mse = torch.mean((left - right) ** 2).item()
        psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
        return mse, reference_ssim(left, right), psnr

    expected = {}
    for prefix, left, right in (
        ("patch_adv_tgt", x_patch, tgt_patch),
        ("whole_adv_tgt", x_adv, x_tgt),
        ("patch_adv_base", x_patch, base_patch),
        ("whole_adv_base", x_adv, x_base),
    ):
        mse, ssim, psnr = reference_metrics(left, right)
        expected[f"{prefix.replace('adv_', 'mse_adv_')}"] = mse
        expected[f"{prefix.replace('adv_', 'ssim_adv_')}"] = ssim
        expected[f"{prefix.replace('adv_', 'psnr_adv_')}"] = psnr

    for key, value in expected.items():
        assert result[key] == pytest.approx(value)


@pytest.mark.parametrize(
    ("base_value", "target_value", "expected_sign"),
    [(0, 255, 1), (255, 0, -1)],
)
def test_signed_background_term_is_legacy_behavior(
    tmp_path, monkeypatch, patch_swap, base_value, target_value, expected_sign
):
    base = np.full((8, 8, 3), base_value, dtype=np.uint8)
    target = np.full((8, 8, 3), target_value, dtype=np.uint8)
    _write_pair(tmp_path, base, target)
    fake = _FakeCompressor(target=b"target", adv=b"different")
    _install_fake_compressor(monkeypatch, patch_swap, fake)
    trace = {}
    cfg = _run_cfg(
        tmp_path,
        tmp_path / "out",
        num_steps=2,
        patch_coef=0,
        bg_coef=1,
        tv_coef=0,
        sim_coef=0,
    )
    result = patch_swap.run_patch_swap(cfg, trace=trace)
    assert result["status"] == "success"
    events = [item for item in trace["events"] if item["event"] == "pre_update"]
    assert events[0]["loss_bg"] == 0
    assert events[1]["loss_bg"] * expected_sign > 0


def test_hamming_bit_count_and_unequal_length_fallback(tmp_path, monkeypatch, patch_swap):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    _write_pair(tmp_path, image, image)
    fake = _FakeCompressor(target=b"\x00\x00", adv=b"\xff")
    _install_fake_compressor(monkeypatch, patch_swap, fake)
    trace = {}
    result = patch_swap.run_patch_swap(_run_cfg(tmp_path, tmp_path / "out", num_steps=1), trace=trace)
    assert result["final_hamming"] == 8
    post = next(item for item in trace["events"] if item["event"] == "post_update")
    assert post["hamming"] == 8


def test_zero_hamming_stops_after_first_update(tmp_path, monkeypatch, patch_swap):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    _write_pair(tmp_path, image, image)
    fake = _FakeCompressor(target=b"\x01", adv=b"\x01")
    _install_fake_compressor(monkeypatch, patch_swap, fake)
    trace = {}
    result = patch_swap.run_patch_swap(_run_cfg(tmp_path, tmp_path / "out", num_steps=5), trace=trace)
    assert result["collision_found"] is True
    assert result["stop_step"] == 0
    assert [item["step"] for item in trace["events"] if item["event"] == "post_update"] == [0]


def test_docvqa_metric_path_converts_xywh_only_for_metrics(
    tmp_path, monkeypatch, patch_swap
):
    docvqa_root = tmp_path / "docvqa"
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    _write_pair(docvqa_root, image, image)
    fake = _FakeCompressor(target=b"same")
    _install_fake_compressor(monkeypatch, patch_swap, fake)
    calls = []
    original_transform = patch_swap.apply_det_transform

    def recording_transform(img, boxes, image_size):
        calls.append(torch.as_tensor(boxes).clone())
        return original_transform(img, boxes, image_size)

    monkeypatch.setattr(patch_swap, "apply_det_transform", recording_transform)
    cfg = _run_cfg(
        str(docvqa_root) + "/",
        tmp_path / "out",
        boxA=[1, 2, 2, 3],
        boxB=[1, 2, 2, 3],
    )
    result = patch_swap.run_patch_swap(cfg)
    assert result["status"] == "success"
    assert torch.equal(calls[0][0], torch.tensor([1, 2, 2, 3], dtype=torch.float32))
    assert any(torch.equal(call.reshape(-1), torch.tensor([1, 2, 3, 5], dtype=torch.float32)) for call in calls)


def test_saved_image_and_visualization_paths(tmp_path, monkeypatch, patch_swap):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, 4:, :] = 255
    _write_pair(tmp_path, image, image)
    fake = _FakeCompressor(target=b"same")
    _install_fake_compressor(monkeypatch, patch_swap, fake)
    output_dir = tmp_path / "artifacts"
    result = patch_swap.run_patch_swap(
        _run_cfg(tmp_path, output_dir, viz_name="viz.png", save_name="adv.png")
    )
    saved = Path(result["saved_image_path"])
    viz = Path(result["viz_path"])
    assert saved == tmp_path / "train" / "adv.png"
    assert viz == output_dir / "viz.png"
    assert saved.is_file()
    assert viz.is_file()
    assert Image.open(saved).size == (8, 8)
