"""
Generate a colliding adversarial image from a target image by scrambling a patch.
Supports both direct single-run execution and programmatic batch orchestration.
"""
from __future__ import annotations

import os
import random
import time
from datetime import datetime
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import v2 as T
from torchvision.tv_tensors import BoundingBoxes, Image as TVImage
from tqdm.auto import tqdm

from compressor import JpegCompressor, NeuralCompressor
from dataset import KodakDataset, SVHNFullBBox, WiderFaceDataset, svhn_collate

# ---------------------------------------------------------------------------#
# Settings (edit these)
# ---------------------------------------------------------------------------#
DEFAULT_CONFIG = {
    "lr": 1e-3,
    "batch_size": 4,
    "num_batches": 1,
    "num_steps": 5000,
    "model_id": "my_bmshj2018_factorized_relu",  # "my_bmshj2018_factorized_relu", "my_bmshj2018_factorized", "my_mbt2018_mean", "my_cheng2020_anchor", "my_elic2022_chandelier"
    "checkpoint_path": None,
    "quality_factor": 20,
    "compressor_type": "jpeg",  # "neural" | "jpeg"
    "image_size": 128,
    "dataset": "imagenette",  # "imagenette", "svhn", "wider-face", "celeba", "kodak"
    "num_patches": 1,
    "patch_size": 4,
    "scramble_factor": 0.05,
    "visualize": True,
    "save_visualization": True,
    "output_dir": "../outputs/patch_scramble",
    "device": "cuda",  # "cuda" | "mps" | "cpu" | None (auto)
    "seed": None,
}

# Backward-compatible in-file config users can still edit.
CONFIG = dict(DEFAULT_CONFIG)

LPIPS_BACKBONE = "alex"
LPIPS_PATCH_SIZE = 64

# ---------------------------------------------------------------------------#
# Utilities
# ---------------------------------------------------------------------------#
def choose_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def set_cpu_threads():
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)

def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_compressor(cfg, device: str):
    if cfg["compressor_type"] == "neural":
        return NeuralCompressor(
            cfg["model_id"],
            cfg["quality_factor"],
            device=device,
            checkpoint_path=cfg.get("checkpoint_path"),
        )
    return JpegCompressor(
        differentiable=True,
        quality_factor=cfg["quality_factor"],
        image_size=cfg["image_size"],
        device=device,
    )

def build_lpips_metric(device: str):
    try:
        import lpips
    except ImportError as exc:
        raise ImportError(
            "LPIPS tracking requires the 'lpips' package. Install it before running patch_scramble.py."
        ) from exc

    metric = lpips.LPIPS(net=LPIPS_BACKBONE)
    metric = metric.to(device)
    metric.eval()
    return metric

def build_transforms(cfg):
    image_tf = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
    ])

    det_tf = T.Compose([
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Resize((cfg["image_size"], cfg["image_size"])),
    ])

    def apply_det_transform(img, target):
        boxes = BoundingBoxes(
            target["boxes"],
            format="XYXY",
            canvas_size=(img.height, img.width),
        )
        img_tv = TVImage(img)
        img_tv, boxes = det_tf(img_tv, boxes)
        target = dict(target)
        target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)
        return img_tv.data, target

    return image_tf, apply_det_transform

def build_dataloader(cfg, image_tf, det_tf):
    if cfg["dataset"] == "celeba":
        ds = datasets.CelebA(root="../data", split="train", transform=image_tf, download=True)
        return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)

    if cfg["dataset"] == "imagenette":
        ds = datasets.Imagenette(root="../data", split="train", transform=image_tf)
        return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)

    if cfg["dataset"] == "kodak":
        ds = KodakDataset(root="../data/kodak", transform=image_tf)
        return DataLoader(ds, batch_size=24, shuffle=True)  # keep original bump

    if cfg["dataset"] == "wider-face":
        pipeline = WiderFaceDataset(
            image_size=cfg["image_size"],
            batch_size=cfg["batch_size"],
            min_ratio=0.04,
            max_ratio=0.05,
            split="validation",
        )
        return pipeline.get_dataloader(shuffle=True)

    if cfg["dataset"] == "svhn":
        train_ds = SVHNFullBBox(
            root="../data/svhn_full/train_extracted",
            split="train",
            transform=det_tf,
        )
        return DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=svhn_collate)

    raise ValueError(f"Unknown dataset: {cfg['dataset']}")

# ---------------------------------------------------------------------------#
# Core helpers
# ---------------------------------------------------------------------------#
def prepare_targets(compressor, x_tgt: torch.Tensor):
    with torch.no_grad():
        bytes_tgt_list = compressor.compress_bytes(x_tgt)
        temp = compressor.compress_till_rounding(x_tgt)
        emb_tgt = temp["y_hat"]
        emb_tgt_round = [torch.round(item) for item in emb_tgt]
        num_emb = sum(e[0].numel() for e in emb_tgt_round)
    return bytes_tgt_list, emb_tgt, emb_tgt_round, num_emb

def build_patches(cfg, bboxes, batch_size: int, device: str):
    """Return num_patches, patches[B*num_patches, 4] in XYWH."""
    if cfg["dataset"] == "wider-face":
        num_patches = 1
        patches = torch.zeros((batch_size * num_patches, 4), dtype=torch.int32, device=device)
        for i in range(batch_size):
            patches[i * num_patches:(i + 1) * num_patches] = bboxes[i][:num_patches]
        return num_patches, patches

    if cfg["dataset"] == "svhn":
        num_patches = 1
        patches = torch.zeros((batch_size * num_patches, 4), dtype=torch.int32, device=device)
        for i in range(batch_size):
            patches[i * num_patches:(i + 1) * num_patches] = bboxes[0]["boxes"][:num_patches]
        return num_patches, patches

    num_patches = cfg["num_patches"]
    patch_size = cfg["patch_size"]
    centers = np.random.randint(patch_size, high=cfg["image_size"] - patch_size, size=(num_patches, 2))
    patches_list = [
        [c[0] - patch_size, c[1] - patch_size, 2 * patch_size, 2 * patch_size]
        for c in centers
    ]
    patches = torch.tensor(patches_list, device=device).repeat(batch_size, 1)
    return num_patches, patches

def expand_targets(num_patches, x_tgt_base, emb_tgt, emb_tgt_round):
    x_tgt = x_tgt_base.repeat_interleave(num_patches, dim=0)
    emb_tgt = [e.repeat_interleave(num_patches, dim=0) for e in emb_tgt]
    emb_tgt_round = [e.repeat_interleave(num_patches, dim=0) for e in emb_tgt_round]
    return x_tgt, emb_tgt, emb_tgt_round

def slice_patch_xywh(image: torch.Tensor, bbox_xywh: torch.Tensor) -> torch.Tensor:
    x = int(bbox_xywh[0].item())
    y = int(bbox_xywh[1].item())
    w = int(bbox_xywh[2].item())
    h = int(bbox_xywh[3].item())
    return image[:, y:y + h, x:x + w]

def _resolve_ssim_win_size(height: int, width: int, kernel_size: int) -> int:
    win_size = min(int(kernel_size), int(height), int(width))
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 1:
        raise ValueError("ssim_torch expects images with positive spatial dimensions")
    return win_size

@torch.no_grad()
def ssim_torch(x, y, kernel_size=11, sigma=1.5, c1=0.01 ** 2, c2=0.03 ** 2):
    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("ssim_torch expects tensors shaped (N,C,H,W)")
    if x.shape != y.shape:
        raise ValueError("ssim_torch expects x and y to have the same shape")

    _ = c1, c2
    _, _, height, width = x.shape
    win_size = _resolve_ssim_win_size(height, width, kernel_size)
    x_np = x.detach().to(device="cpu", dtype=torch.float32).permute(0, 2, 3, 1).numpy()
    y_np = y.detach().to(device="cpu", dtype=torch.float32).permute(0, 2, 3, 1).numpy()

    scores = []
    for x_i, y_i in zip(x_np, y_np):
        score = structural_similarity(
            x_i,
            y_i,
            data_range=1.0,
            channel_axis=2,
            gaussian_weights=True,
            sigma=sigma,
            use_sample_covariance=False,
            win_size=win_size,
        )
        scores.append(float(score))

    mean_score = float(np.mean(scores))
    clamped_score = float(np.clip(mean_score, 0.0, 1.0))
    return torch.tensor(clamped_score, device=x.device, dtype=x.dtype)

@torch.no_grad()
def psnr_torch(x, y, max_val=1.0):
    mse = F.mse_loss(x, y)
    if mse == 0:
        return torch.tensor(float("inf"), device=x.device, dtype=x.dtype)
    return 10 * torch.log10(max_val ** 2 / mse)

@torch.no_grad()
def lpips_score(lpips_metric, x_a: torch.Tensor, x_b: torch.Tensor) -> float:
    x_a = x_a.to(dtype=torch.float32).mul(2.0).sub(1.0)
    x_b = x_b.to(dtype=torch.float32).mul(2.0).sub(1.0)
    return float(lpips_metric(x_a, x_b).mean().item())

@torch.no_grad()
def compute_patch_image_quality_metrics(
    x_adv: torch.Tensor,
    x_tgt: torch.Tensor,
    bbox: torch.Tensor,
    lpips_metric,
) -> dict:
    patch_adv = slice_patch_xywh(x_adv, bbox)
    patch_tgt = slice_patch_xywh(x_tgt, bbox)
    patch_adv_b = patch_adv.unsqueeze(0)
    patch_tgt_b = patch_tgt.unsqueeze(0)
    x_adv_b = x_adv.unsqueeze(0)
    x_tgt_b = x_tgt.unsqueeze(0)
    patch_adv_lpips = F.interpolate(
        patch_adv_b,
        size=(LPIPS_PATCH_SIZE, LPIPS_PATCH_SIZE),
        mode="bilinear",
        align_corners=False,
    )
    patch_tgt_lpips = F.interpolate(
        patch_tgt_b,
        size=(LPIPS_PATCH_SIZE, LPIPS_PATCH_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    return {
        "patch_mse": float(F.mse_loss(patch_adv, patch_tgt).item()),
        "patch_ssim": float(ssim_torch(patch_adv_b, patch_tgt_b).item()),
        "patch_psnr": float(psnr_torch(patch_adv_b, patch_tgt_b).item()),
        "patch_lpips": float(lpips_score(lpips_metric, patch_adv_lpips, patch_tgt_lpips)),
        "whole_image_mse": float(F.mse_loss(x_adv, x_tgt).item()),
        "whole_image_ssim": float(ssim_torch(x_adv_b, x_tgt_b).item()),
        "whole_image_psnr": float(psnr_torch(x_adv_b, x_tgt_b).item()),
        "whole_image_lpips": float(lpips_score(lpips_metric, x_adv_b, x_tgt_b)),
    }

def loss_and_metrics(emb_adv, target_info, x_adv, patches, scramble_factor):
    device = x_adv.device
    b2 = patches.shape[0]
    layers = len(emb_adv)

    loss_tgt = torch.zeros((b2,), device=device)
    for i in range(layers):
        diff = emb_adv[i] - target_info["emb_tgt_round"][i]
        loss_tgt += torch.sum(diff * diff, dim=tuple(range(1, diff.dim())))
    loss_tgt = loss_tgt / target_info["num_emb"]

    loss_con = torch.zeros((b2,), device=device)
    for i in range(b2):
        xs = slice_patch_xywh(x_adv[i], patches[i])
        xt = slice_patch_xywh(target_info["x_tgt"][i], patches[i])
        loss_con[i] = torch.mean((xs - xt) ** 2)

    total_loss = torch.sum(loss_tgt - scramble_factor * loss_con)
    return total_loss, loss_con

def max_channel_abs_diff(tensors_a: List[torch.Tensor], tensors_b: List[torch.Tensor]):
    device = tensors_a[0].device
    b2 = tensors_a[0].shape[0]
    min_diff = torch.zeros((b2,), device=device)
    for a, b in zip(tensors_a, tensors_b):
        min_diff = torch.maximum(min_diff, torch.amax(torch.abs(a - b), dim=tuple(range(1, a.dim()))))
    return min_diff


def compute_hamming_zero(compressor, x_adv, bytes_tgt_list, num_patches: int, base_batch: int, device: str):
    bytes_adv_list = compressor.compress_bytes(x_adv)
    hamm = []
    for i in range(base_batch):
        for adv_bytes in bytes_adv_list[i * num_patches:(i + 1) * num_patches]:
            if len(bytes_tgt_list[i]) != len(adv_bytes):
                hamm.append(len(adv_bytes) * 8)
                continue
            hamming_dist = sum(bin(tb ^ ab).count("1") for tb, ab in zip(bytes_tgt_list[i], adv_bytes))
            hamm.append(hamming_dist)
    hamm = torch.tensor(hamm, device=device)
    return torch.where(hamm == 0)[0], bytes_adv_list

# ---------------------------------------------------------------------------#
# Main attack loop
# ---------------------------------------------------------------------------#
def run_attack(cfg, dataloader: DataLoader, compressor, lpips_metric, device: str):
    best_result = None
    target_info = None
    num_patches = int(cfg.get("num_patches", 1))
    steps_range = range(cfg["num_steps"])

    for batch_idx, (x_src, bboxes) in enumerate(dataloader):
        if cfg["dataset"] == "svhn":
            x_src = torch.stack(x_src)

        if target_info is None:
            x_tgt_base = x_src.clone().to(device)
            bytes_tgt, emb_tgt, emb_tgt_round, num_emb = prepare_targets(compressor, x_tgt_base)
            num_patches, patches = build_patches(cfg, bboxes, x_tgt_base.shape[0], device)
            x_tgt, emb_tgt, emb_tgt_round = expand_targets(num_patches, x_tgt_base, emb_tgt, emb_tgt_round)
            target_info = dict(
                x_tgt=x_tgt,
                emb_tgt=emb_tgt,
                emb_tgt_round=emb_tgt_round,
                bytes_tgt=bytes_tgt,
                num_emb=num_emb,
                num_patches=num_patches,
                patches=patches,
                base_batch=x_tgt_base.shape[0],
            )

        base_batch = target_info["base_batch"]
        num_patches = target_info["num_patches"]
        patches = target_info["patches"]
        batch_patches = base_batch * num_patches

        tqdm.write(
            f'batch {batch_idx}: model={cfg["model_id"]}, qf={cfg["quality_factor"]}, lr={cfg["lr"]}, '
            f'gpu={device}, num_patches={num_patches}, date={datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
        )

        x_adv = x_src.clone().to(device).repeat_interleave(num_patches, dim=0)
        x_adv.requires_grad = True
        optimizer = torch.optim.Adam([x_adv], lr=cfg["lr"])

        progress = tqdm(steps_range, desc=f"batch{batch_idx}", leave=False)

        def set_progress_state(loss_val: float, h0: str, mindiff: float | None = None, mse: float | None = None):
            state = {"loss": f"{loss_val:.4f}", "h0": h0}
            if mse is None:
                state["mindiff"] = f"{mindiff:.3f}"
            else:
                state["mse"] = f"{mse:.3f}"
            progress.set_postfix(state)

        def build_best_result(idx: int, bytes_adv_list):
            bbox = patches[idx]
            patch_tgt = slice_patch_xywh(target_info["x_tgt"][idx], bbox)
            patch_adv = slice_patch_xywh(x_adv[idx], bbox)
            mse_in_theory = torch.mean(1 / 12 + (patch_tgt - 0.5) ** 2).item()
            mse_in_patch = torch.mean((patch_tgt - patch_adv) ** 2).item()
            best_x_adv = x_adv[idx].detach().clone()
            best_x_tgt = target_info["x_tgt"][idx].detach().clone()
            quality_metrics = compute_patch_image_quality_metrics(best_x_adv, best_x_tgt, bbox, lpips_metric)
            best_data = dict(
                idx=idx,
                loss_con=float(loss_con[idx].item()),
                mse_in_patch=float(quality_metrics["patch_mse"]),
                patch_ssim=float(quality_metrics["patch_ssim"]),
                patch_psnr=float(quality_metrics["patch_psnr"]),
                patch_lpips=float(quality_metrics["patch_lpips"]),
                whole_image_mse=float(quality_metrics["whole_image_mse"]),
                whole_image_ssim=float(quality_metrics["whole_image_ssim"]),
                whole_image_psnr=float(quality_metrics["whole_image_psnr"]),
                whole_image_lpips=float(quality_metrics["whole_image_lpips"]),
                mse_in_theory=float(mse_in_theory),
                x_adv=best_x_adv,
                x_tgt=best_x_tgt,
                bbox=bbox.clone(),
                bytes_adv=bytes_adv_list[idx],
                bytes_tgt=target_info["bytes_tgt"][idx // num_patches],
            )
            return best_data, mse_in_patch

        for _ in progress:
            temp = compressor.compress_till_rounding(x_adv)
            emb_adv = temp["y_hat"]

            loss, loss_con = loss_and_metrics(
                emb_adv, target_info, x_adv, patches, cfg["scramble_factor"]
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                x_adv.clamp_(0, 1)

            with torch.no_grad():
                min_diff = max_channel_abs_diff(emb_adv, target_info["emb_tgt_round"])
                if min_diff.min() > 0.5:
                    set_progress_state(loss.item(), f"0/{batch_patches}", mindiff=min_diff.min().item())
                    continue

                hamm0_list, bytes_adv_list = compute_hamming_zero(
                    compressor, x_adv, target_info["bytes_tgt"], num_patches, base_batch, device
                )

                if len(hamm0_list) == 0:
                    set_progress_state(loss.item(), f"0/{batch_patches}", mindiff=min_diff.min().item())
                    continue

                idx_tensor = hamm0_list[torch.argmax(loss_con[hamm0_list])]
                idx = int(idx_tensor.item())
                best_result, mse_in_patch = build_best_result(idx, bytes_adv_list)
                set_progress_state(loss.item(), f"{len(hamm0_list)}/{batch_patches}", mse=mse_in_patch)

                if mse_in_patch >= best_result["mse_in_theory"] * 2:
                    break

        progress.close()
        if batch_idx >= cfg["num_batches"] - 1:
            break

    return best_result, num_patches

# ---------------------------------------------------------------------------#
# Visualization
# ---------------------------------------------------------------------------#
def visualize_best(best_result, num_patches: int, save_path: str | None = None, show: bool = True):
    if best_result is None:
        print("No collision found; nothing to visualize.")
        return

    x_adv_np = best_result["x_adv"].permute(1, 2, 0).cpu().numpy()
    x_tgt_np = best_result["x_tgt"].permute(1, 2, 0).cpu().numpy()
    bbox = best_result["bbox"].cpu().numpy()
    whole_image_mse = best_result.get("whole_image_mse")
    if whole_image_mse is None:
        whole_image_mse = float(np.mean(np.square(x_adv_np - x_tgt_np)))

    print(
        f'best colliding adv image is # {best_result["idx"]} '
        f'(image {best_result["idx"] // num_patches}, patch {best_result["idx"] % num_patches}), '
        f'Patch MSE={best_result["mse_in_patch"]:.4f}, '
        f'whole image MSE={whole_image_mse:.4f}'
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.imshow(x_adv_np)
    ax1.axis("off")
    ax1.set_title("adv: " + best_result["bytes_adv"].hex()[:15] + "...")

    ax2.imshow(x_tgt_np)
    from matplotlib.patches import Rectangle

    rect = Rectangle((bbox[0], bbox[1]), bbox[2], bbox[3], linewidth=1, edgecolor="red", facecolor="none")
    ax2.add_patch(rect)
    ax2.axis("off")
    ax2.set_title("tgt: " + best_result["bytes_tgt"].hex()[:15] + "...")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        print(f"saved visualization to {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

def run_patch_scramble(cfg: dict) -> dict:
    """Run one patch-scramble experiment and return a flat result dict."""
    start_time = time.monotonic()
    run_cfg = dict(DEFAULT_CONFIG)
    if cfg:
        run_cfg.update(dict(cfg))

    result = {
        "status": "failed",
        "error": "",
        "elapsed_sec": 0.0,
        "collision_found": False,
        "best_idx": None,
        "image_idx": None,
        "patch_idx": None,
        "patch_mse": None,
        "patch_ssim": None,
        "patch_psnr": None,
        "patch_lpips": None,
        "whole_image_mse": None,
        "whole_image_ssim": None,
        "whole_image_psnr": None,
        "whole_image_lpips": None,
        "mse_theory": None,
        "best_png_path": None,
    }

    try:
        seed = run_cfg.get("seed")
        if seed is not None:
            set_random_seed(int(seed))

        device = choose_device(run_cfg["device"])
        run_cfg["device"] = device
        if device == "cpu":
            set_cpu_threads()
        print("device:", device)

        lpips_metric = build_lpips_metric(device)
        compressor = build_compressor(run_cfg, device)
        print("compressor:", type(compressor).__name__)

        image_tf, det_tf = build_transforms(run_cfg)
        dataloader = build_dataloader(run_cfg, image_tf, det_tf)
        print("dataset:", run_cfg["dataset"])

        best_result, num_patches = run_attack(run_cfg, dataloader, compressor, lpips_metric, device)

        save_path = None
        if run_cfg.get("save_visualization", True) and run_cfg.get("output_dir"):
            os.makedirs(run_cfg["output_dir"], exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(run_cfg["output_dir"], f"best_{timestamp}.png")

        if run_cfg.get("visualize", False) or save_path:
            visualize_best(
                best_result,
                num_patches,
                save_path=save_path,
                show=bool(run_cfg.get("visualize", False)),
            )

        if save_path and os.path.exists(save_path):
            result["best_png_path"] = save_path

        result["status"] = "success"
        result["collision_found"] = best_result is not None

        if best_result is not None:
            idx = int(best_result["idx"])
            result["best_idx"] = idx
            result["image_idx"] = int(idx // num_patches)
            result["patch_idx"] = int(idx % num_patches)
            metric_map = {
                "patch_mse": "mse_in_patch",
                "patch_ssim": "patch_ssim",
                "patch_psnr": "patch_psnr",
                "patch_lpips": "patch_lpips",
                "whole_image_mse": "whole_image_mse",
                "whole_image_ssim": "whole_image_ssim",
                "whole_image_psnr": "whole_image_psnr",
                "whole_image_lpips": "whole_image_lpips",
                "mse_theory": "mse_in_theory",
            }
            for out_key, best_key in metric_map.items():
                result[out_key] = float(best_result[best_key])
            print(
                "best quality metrics: "
                f"patch(MSE={result['patch_mse']:.4f}, SSIM={result['patch_ssim']:.4f}, "
                f"PSNR={result['patch_psnr']:.2f}dB, LPIPS={result['patch_lpips']:.4f}), "
                f"whole(MSE={result['whole_image_mse']:.4f}, SSIM={result['whole_image_ssim']:.4f}, "
                f"PSNR={result['whole_image_psnr']:.2f}dB, LPIPS={result['whole_image_lpips']:.4f})"
            )

    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"

    result["elapsed_sec"] = float(time.monotonic() - start_time)
    return result

def main():
    result = run_patch_scramble(CONFIG)
    if result["status"] != "success":
        raise SystemExit(result["error"] or "patch scramble run failed")

if __name__ == "__main__":
    main()
