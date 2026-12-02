import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


# patch_scramble.py retains its legacy absolute imports (compressor, dataset).
# Make those local modules resolvable without importing any external data.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "nicsec"))

import patch_scramble as scramble  # noqa: E402


class ConstantBytesCompressor:
    """Tiny differentiable codec whose bitstream is stable for loop tests."""

    def __init__(self, rounding_offsets=None):
        self.rounding_offsets = list(rounding_offsets or [0.2])
        self.rounding_calls = 0

    def compress(self, x):
        return {"strings": [[b"target" for _ in range(x.shape[0])]]}

    def compress_bytes(self, x):
        return self.compress(x)["strings"][0]

    def compress_till_rounding(self, x):
        offset = self.rounding_offsets[min(self.rounding_calls, len(self.rounding_offsets) - 1)]
        self.rounding_calls += 1
        return {"y_hat": [x + offset]}


class SequencedBytesCompressor(ConstantBytesCompressor):
    """Return distinct bitstreams for target, loop, and terminal observations."""

    def __init__(self, encoded):
        super().__init__(rounding_offsets=[0.0])
        self.encoded = list(encoded)
        self.compress_calls = 0

    def compress(self, x):
        value = self.encoded[min(self.compress_calls, len(self.encoded) - 1)]
        self.compress_calls += 1
        return {"strings": [[value for _ in range(x.shape[0])]]}


def _fixed_patches(_cfg, _bboxes, batch_size, device):
    assert batch_size == 1
    patches = torch.tensor([[0, 0, 2, 2], [2, 2, 2, 2]], dtype=torch.int32, device=device)
    return 2, patches


def test_choose_device_seed_and_config_merge(monkeypatch):
    assert scramble.choose_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert scramble.choose_device() == "cpu"

    scramble.set_random_seed(17)
    observed = (random.random(), np.random.rand(), torch.rand(3))
    scramble.set_random_seed(17)
    repeated = (random.random(), np.random.rand(), torch.rand(3))
    assert observed[0] == repeated[0]
    assert observed[1] == repeated[1]
    assert torch.equal(observed[2], repeated[2])

    captured = {}

    monkeypatch.setattr(scramble, "set_cpu_threads", lambda: None)
    monkeypatch.setattr(scramble, "set_random_seed", lambda seed: captured.setdefault("seed", seed))
    monkeypatch.setattr(
        scramble,
        "build_compressor",
        lambda cfg, device: captured.update(compressor_cfg=dict(cfg), compressor_device=device) or object(),
    )
    monkeypatch.setattr(scramble, "build_transforms", lambda cfg: (None, None))
    monkeypatch.setattr(scramble, "build_dataloader", lambda cfg, image_tf, det_tf: [])
    monkeypatch.setattr(
        scramble,
        "run_attack",
        lambda cfg, dataloader, compressor, device, observation=None: (captured.update(attack_cfg=dict(cfg)) or None, 1),
    )

    result = scramble.run_patch_scramble(
        {"seed": 17, "device": "cpu", "num_steps": 0, "visualize": False,
         "save_visualization": False, "output_dir": None}
    )
    assert result["status"] == "success"
    assert captured["seed"] == 17
    assert captured["compressor_device"] == "cpu"
    assert captured["attack_cfg"]["num_steps"] == 0
    assert captured["attack_cfg"]["patch_size"] == scramble.DEFAULT_CONFIG["patch_size"]
    assert scramble.DEFAULT_CONFIG["num_steps"] == 5000


def test_seeded_image_patches_and_xywh_slice():
    cfg = {"dataset": "imagenette", "num_patches": 2, "patch_size": 2, "image_size": 10}
    scramble.set_random_seed(17)
    expected_centers = np.random.randint(2, high=8, size=(2, 2))
    expected = torch.tensor(
        [[c[0] - 2, c[1] - 2, 4, 4] for c in expected_centers], dtype=torch.int32
    )
    scramble.set_random_seed(17)
    _, patches = scramble.build_patches(cfg, None, batch_size=1, device="cpu")
    assert torch.equal(patches, expected)

    image = torch.arange(3 * 5 * 6, dtype=torch.float32).reshape(3, 5, 6)
    bbox = torch.tensor([2, 1, 3, 2], dtype=torch.int32)
    assert torch.equal(scramble.slice_patch_xywh(image, bbox), image[:, 1:3, 2:5])


def test_widerface_boxes_and_legacy_svhn_first_target_reuse():
    wider_cfg = {"dataset": "wider-face", "image_size": 32}
    wider_boxes = [torch.tensor([[1, 2, 3, 4], [9, 9, 2, 2]]), torch.tensor([[5, 6, 7, 8]])]
    _, wider_patches = scramble.build_patches(wider_cfg, wider_boxes, 2, "cpu")
    assert torch.equal(wider_patches, torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32))

    svhn_cfg = {"dataset": "svhn"}
    svhn_boxes = [
        {"boxes": torch.tensor([[1, 2, 3, 4]])},
        {"boxes": torch.tensor([[20, 21, 22, 23]])},
    ]
    _, svhn_patches = scramble.build_patches(svhn_cfg, svhn_boxes, 2, "cpu")
    assert torch.equal(
        svhn_patches,
        torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.int32),
    )


def test_expand_targets_repeats_each_base_item_per_patch():
    x_base = torch.tensor([[[[1.0]]], [[[2.0]]]])
    emb = [torch.tensor([[[[3.0]]], [[[4.0]]]])]
    emb_round = [torch.round(emb[0])]
    x_tgt, expanded, expanded_round = scramble.expand_targets(2, x_base, emb, emb_round)
    assert torch.equal(x_tgt.flatten(), torch.tensor([1.0, 1.0, 2.0, 2.0]))
    assert torch.equal(expanded[0].flatten(), torch.tensor([3.0, 3.0, 4.0, 4.0]))
    assert torch.equal(expanded_round[0], torch.round(expanded[0]))


def test_ssim_window_quality_and_psnr_contracts():
    assert scramble._resolve_ssim_win_size(8, 6, 11) == 5
    assert scramble._resolve_ssim_win_size(2, 8, 11) == 1
    with pytest.raises(ValueError):
        scramble._resolve_ssim_win_size(0, 4, 11)

    x = torch.full((1, 1, 5, 5), 0.25)
    y = torch.full((1, 1, 5, 5), 0.75)
    assert scramble.ssim_torch(x, x).item() == pytest.approx(1.0)
    assert 0.0 <= scramble.ssim_torch(x, y).item() < 1.0
    assert torch.isinf(scramble.psnr_torch(x, x))
    expected_psnr = 10 * torch.log10(torch.tensor(1.0 / 0.5**2))
    assert scramble.psnr_torch(x, y).item() == pytest.approx(expected_psnr.item())

    adv = torch.zeros((1, 6, 6))
    tgt = torch.ones((1, 6, 6))
    bbox = torch.tensor([1, 1, 3, 3])
    metrics = scramble.compute_patch_image_quality_metrics(adv, tgt, bbox)
    assert metrics["patch_mse"] == pytest.approx(1.0)
    assert metrics["whole_image_mse"] == pytest.approx(1.0)
    assert metrics["patch_psnr"] == pytest.approx(0.0)
    assert metrics["whole_image_psnr"] == pytest.approx(0.0)
    assert 0.0 <= metrics["patch_ssim"] <= 1.0
    assert 0.0 <= metrics["whole_image_ssim"] <= 1.0


def test_loss_sign_and_latent_element_normalization():
    emb_adv = [torch.full((2, 1, 2, 2), 2.0)]
    patches = torch.tensor([[0, 0, 2, 2], [2, 2, 2, 2]], dtype=torch.int32)
    x_tgt = torch.zeros((2, 1, 4, 4))
    x_adv = x_tgt.clone()
    x_adv[0, :, :2, :2] = 1.0
    x_adv[1, :, 2:, 2:] = 2.0
    total, loss_con = scramble.loss_and_metrics(
        emb_adv,
        {"emb_tgt_round": [torch.zeros_like(emb_adv[0])], "num_emb": 4, "x_tgt": x_tgt},
        x_adv,
        patches,
        scramble_factor=0.5,
    )
    assert torch.equal(loss_con, torch.tensor([1.0, 4.0]))
    # Each item has 4 elements with squared latent error 4: 4 each, then
    # subtract 0.5 * (1 + 4) from the summed target loss.
    assert total.item() == pytest.approx(8.0 - 2.5)


def test_max_latent_difference_and_unequal_length_hamming():
    a = [torch.tensor([[[[0.0, 2.0]], [[1.0, 0.0]]]])]
    b = [torch.tensor([[[[0.5, 1.0]], [[1.0, 1.0]]]])]
    assert torch.equal(scramble.max_channel_abs_diff(a, b), torch.tensor([1.0]))

    class Bytes:
        def compress_bytes(self, _x):
            return [b"\x00", b"\x01\x02"]

        def compress(self, _x):
            return {"strings": [[b"\x00", b"\x01\x02"]]}

    zero, encoded = scramble.compute_hamming_zero(
        Bytes(), torch.zeros((2, 1, 1, 1)), [b"\x00", b"\xff"], 2, 1, "cpu"
    )
    assert encoded == [b"\x00", b"\x01\x02"]
    assert torch.equal(zero, torch.tensor([0]))
    assert scramble._hamming_values(encoded, [b"\x00", b"\xff"], 2, 1) == [0, 16]


def test_attack_precheck_clamp_candidate_and_stale_latent(monkeypatch):
    monkeypatch.setattr(scramble, "build_patches", _fixed_patches)
    compressor = ConstantBytesCompressor(rounding_offsets=[0.2, 1.0, 0.2])
    x = torch.full((1, 1, 4, 4), 0.1)
    x[:, :, 2:, 2:] = 0.2
    trace = {"events": [], "step_stride": 1}
    cfg = {
        "dataset": "imagenette", "model_id": "fake", "quality_factor": 1,
        "lr": 2.0, "num_steps": 3, "num_batches": 1, "num_patches": 2,
        "scramble_factor": 0.05,
    }
    best, num_patches = scramble.run_attack(cfg, [(x, None)], compressor, "cpu", trace)

    assert num_patches == 2
    assert best is not None
    assert best["idx"] == 1  # largest pre-update contrast loss among zero-Hamming candidates
    finished = [e for e in trace["events"] if e["event"] == "batch_finished"][0]
    assert torch.all((finished["adversarial_tensor"] >= 0) & (finished["adversarial_tensor"] <= 1))
    first_post = [e for e in trace["events"] if e["event"] == "post_update" and e["step"] == 0][0]
    assert first_post["hamming"] == []  # stale pre-update latent failed the pre-check
    assert first_post["min_diff"] == pytest.approx(1.2)
    assert any(e["event"] == "post_update" and e["hamming_zero"] == [0, 1] for e in trace["events"])


def test_attack_theoretical_mse_stop_after_zero_hamming(monkeypatch):
    monkeypatch.setattr(
        scramble,
        "build_patches",
        lambda _cfg, _boxes, _batch_size, device: (1, torch.tensor([[0, 0, 2, 2]], dtype=torch.int32, device=device)),
    )
    compressor = ConstantBytesCompressor()
    x = torch.ones((1, 1, 4, 4))
    trace = {"events": [], "step_stride": 1}
    cfg = {
        "dataset": "imagenette", "model_id": "fake", "quality_factor": 1,
        "lr": 2.0, "num_steps": 5, "num_batches": 1, "num_patches": 1,
        "scramble_factor": 0.05,
    }
    best, _ = scramble.run_attack(cfg, [(x, None)], compressor, "cpu", trace)
    assert best is not None
    assert best["mse_in_patch"] == pytest.approx(1.0)
    assert best["mse_in_patch"] >= best["mse_in_theory"] * 2
    finished = [e for e in trace["events"] if e["event"] == "batch_finished"][0]
    assert finished["stop_step"] == 0


def test_attack_result_distinguishes_terminal_and_selected_candidates(monkeypatch):
    monkeypatch.setattr(
        scramble,
        "build_patches",
        lambda _cfg, _boxes, _batch_size, device: (1, torch.tensor([[0, 0, 2, 2]], dtype=torch.int32, device=device)),
    )
    # The loop observes a collision, but the terminal post-loop observation is
    # a different bitstream.  The two result digests must remain distinct.
    compressor = SequencedBytesCompressor([b"\x00", b"\x00", b"\x01"])
    x = torch.ones((1, 1, 4, 4))
    details = {}
    trace = {"events": [], "step_stride": 1}
    cfg = {
        "dataset": "imagenette", "model_id": "fake", "quality_factor": 1,
        "lr": 0.1, "num_steps": 1, "num_batches": 1, "num_patches": 1,
        "scramble_factor": 0.05,
    }

    best, _ = scramble.run_attack(cfg, [(x, None)], compressor, "cpu", trace, details)

    assert best is not None
    assert details["final_hamming"] == 1
    assert details["final_bitstream_sha256"] == scramble._sha256_bytes(b"\x01")
    assert details["selected_bitstream_sha256"] == scramble._sha256_bytes(b"\x00")
    finished = next(event for event in trace["events"] if event["event"] == "batch_finished")
    assert finished["final_hamming"] == details["final_hamming"]
    assert finished["final_bitstream_sha256"] == details["final_bitstream_sha256"]


def test_attack_records_terminal_candidate_without_optimizer_steps(monkeypatch):
    monkeypatch.setattr(
        scramble,
        "build_patches",
        lambda _cfg, _boxes, _batch_size, device: (1, torch.tensor([[0, 0, 2, 2]], dtype=torch.int32, device=device)),
    )
    compressor = SequencedBytesCompressor([b"\x00", b"\x03"])
    x = torch.ones((1, 1, 4, 4))
    details = {}
    cfg = {
        "dataset": "imagenette", "model_id": "fake", "quality_factor": 1,
        "lr": 0.1, "num_steps": 0, "num_batches": 1, "num_patches": 1,
        "scramble_factor": 0.05,
    }

    best, _ = scramble.run_attack(cfg, [(x, None)], compressor, "cpu", details=details)

    assert best is None
    assert details["final_hamming"] == 2
    assert details["final_bitstream_sha256"] == scramble._sha256_bytes(b"\x03")
    assert details["selected_bitstream_sha256"] is None


def test_attack_reuses_first_batch_targets(monkeypatch):
    calls = []
    original_prepare = scramble.prepare_targets

    def counting_prepare(compressor, x_tgt):
        calls.append(x_tgt.clone())
        return original_prepare(compressor, x_tgt)

    monkeypatch.setattr(scramble, "prepare_targets", counting_prepare)
    monkeypatch.setattr(
        scramble,
        "build_patches",
        lambda _cfg, _boxes, batch_size, device: (1, torch.tensor([[0, 0, 1, 1]], dtype=torch.int32, device=device)),
    )
    compressor = ConstantBytesCompressor()
    first = torch.full((1, 1, 2, 2), 0.1)
    second = torch.full((1, 1, 2, 2), 0.9)
    trace = {"events": []}
    cfg = {
        "dataset": "imagenette", "model_id": "fake", "quality_factor": 1,
        "lr": 0.1, "num_steps": 0, "num_batches": 2, "num_patches": 1,
        "scramble_factor": 0.05,
    }
    scramble.run_attack(cfg, [(first, None), (second, None)], compressor, "cpu", trace)
    assert len(calls) == 1
    assert torch.equal(calls[0], first)
    assert len([e for e in trace["events"] if e["event"] == "input_selected"]) == 1
