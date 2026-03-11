"""
Two-patch swap collision attack.
Swaps the content of boxA <-> boxB while matching the target bitstream.
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T
from torchvision.tv_tensors import BoundingBoxes, Image as TVImage
from tqdm import tqdm

from compressor import JpegCompressor, NeuralCompressor
from dataset import SVHNFullBBox

# ---------------------------------------------------------------------
# Config (edit manually)
# ---------------------------------------------------------------------
docvqa_coords = {
    1: [70, 20, 80, 40],
    2: [100, 100, 80, 30],
    3: [295, 225, 35, 30],
    4: [400, 30, 80, 20],
    5: [380, 110, 90, 30],
    6: [390, 395, 40, 30],
    7: [60, 20, 80, 40],
    8: [180, 90, 80, 20],
    9: [230, 100, 80, 20],
    10: [200, 150, 40, 35]
}
img_id = 3
dataset = "docvqa"
DEFAULT_CONFIG = {
    "data_root": f"/home/jmadden2/Documents/Research/nicsec/data/{dataset}/",
    "base_name": f"{img_id}_edit.png",      # appearance starts from this
    "tgt_name": f"{img_id}.png",             # supplies target bitstream
    "save_name": f"{img_id}_swapped.png", 
    "image_size": 512,
    "compressor": "neural",
    "model_id": "my_elic2022_chandelier",  # compressor model
    "checkpoint_path": "/home/jmadden2/Documents/Research/nicsec/ckpt_weights/ELIC_0004_ft_3980_Plateau.pth.tar",
    "quality": 1,
    "lr": 1e-3,
    "num_steps": 10000,
    "patch_coef": 0.5,                        # weight for swap losses
    "bg_coef": 0,                             # weight for keeping background near base image
    "tv_coef": 0,                             # helps hide seams
    "sim_coef": 0.0,                          # weight for overall similarity to base image
    "viz_name": f"{img_id}_viz.png",        # saved grid of base/target/adv with bitstreams; set to None to skip
    "output_dir": f"../outputs/patch_swap/{dataset}",
    # Set boxes in ORIGINAL pixel coords (x1,y1,x2,y2). If None, auto choices:
    "boxA": [100, 100, 50, 50],               # default: SVHN first digit bbox
    "boxB": [100, 100, 50, 50],               # default: boxA shifted right by its width
}

if DEFAULT_CONFIG["data_root"].endswith("docvqa/"):
    DEFAULT_CONFIG["boxA"] = docvqa_coords.get(img_id, None)
    DEFAULT_CONFIG["boxB"] = docvqa_coords.get(img_id, None)

CONFIG = dict(DEFAULT_CONFIG)

LPIPS_BACKBONE = "alex"
LPIPS_PATCH_SIZE = 64


def det_transform(image_size):
    return T.Compose([
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Resize((image_size, image_size)),
    ])


def apply_det_transform(img, boxes_xyxy, image_size):
    boxes = BoundingBoxes(boxes_xyxy, format="XYXY", canvas_size=(img.height, img.width))
    img_tv = TVImage(img)
    img_tv, boxes = det_transform(image_size)(img_tv, boxes)
    return img_tv.data, torch.as_tensor(boxes, dtype=torch.float32)


def load_svhn_bbox(data_root, name):
    ds = SVHNFullBBox(root=data_root, split="train", transform=None)
    for rec in ds.records:
        if rec["name"] == name:
            return rec["boxes"][0]  # first digit bbox
    raise ValueError(f"bbox for {name} not found")


def clamp_box_xyxy(box, size):
    # Accept tensor or list; convert to python floats before rounding
    if torch.is_tensor(box):
        box_vals = [float(b) for b in box]
    else:
        box_vals = list(box)
    x1 = max(0, min(size - 1, int(round(box_vals[0]))))
    y1 = max(0, min(size - 1, int(round(box_vals[1]))))
    x2 = max(x1 + 1, min(size, int(round(box_vals[2]))))
    y2 = max(y1 + 1, min(size, int(round(box_vals[3]))))
    return x1, y1, x2, y2


def total_variation(x):
    return (
        torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
        + torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    )


# ---------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------
def _resolve_ssim_win_size(height: int, width: int, kernel_size: int) -> int:
    win_size = min(int(kernel_size), int(height), int(width))
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 1:
        raise ValueError("ssim_torch expects images with positive spatial dimensions")
    return win_size


@torch.no_grad()
def ssim_torch(x, y, kernel_size=11, sigma=1.5, c1=0.01 ** 2, c2=0.03 ** 2):
    """
    Structural Similarity Index for tensors in [0,1].
    Inputs: x, y shaped (N, C, H, W) on same device.
    Returns scalar tensor.
    """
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
        return torch.tensor(float("inf"), device=x.device)
    return 10 * torch.log10(max_val ** 2 / mse)


def build_lpips_metric(device: str):
    try:
        import lpips
    except ImportError as exc:
        raise ImportError(
            "LPIPS tracking requires the 'lpips' package. Install it before running patch_swap.py."
        ) from exc

    metric = lpips.LPIPS(net=LPIPS_BACKBONE)
    metric = metric.to(device)
    metric.eval()
    return metric


@torch.no_grad()
def lpips_score(lpips_metric, x_a: torch.Tensor, x_b: torch.Tensor) -> float:
    x_a = x_a.to(dtype=torch.float32).mul(2.0).sub(1.0)
    x_b = x_b.to(dtype=torch.float32).mul(2.0).sub(1.0)
    return float(lpips_metric(x_a, x_b).mean().item())


def first_hex_digits(bts, num=30):
    hx = bts.hex()
    return hx[:num] if hx else "(empty bitstream)"


def save_trips_with_bitstreams(x_base, x_tgt, x_adv, bytes_base, bytes_tgt, bytes_adv, out_path):
    """
    Save a single image containing base / target / adversarial images with their bitstreams above.
    Inputs are tensors shaped (C,H,W) on CPU.
    """
    imgs = [x_base, x_tgt, x_adv]
    labels = [
        f"base: {first_hex_digits(bytes_base, num=30)}...",
        f"target: {first_hex_digits(bytes_tgt, num=30)}...",
        f"adv: {first_hex_digits(bytes_adv, num=30)}...",
    ]

    np_imgs = [img.detach().clamp(0, 1).permute(1, 2, 0).numpy() for img in imgs]

    fig, axes = plt.subplots(1, 3, figsize=(18, 10))

    for ax_img, img, label in zip(axes, np_imgs, labels):
        ax_img.imshow(img)
        ax_img.axis("off")
        ax_img.set_title(label, fontsize=9, pad=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_patch_swap(cfg: dict) -> dict:
    start_time = time.monotonic()
    run_cfg = dict(DEFAULT_CONFIG)
    if cfg:
        run_cfg.update(dict(cfg))

    result = {
        "status": "failed",
        "error": "",
        "elapsed_sec": 0.0,
        "collision_found": False,
        "final_hamming": None,
        "stop_step": None,
        "patch_mse_adv_tgt": None,
        "patch_ssim_adv_tgt": None,
        "patch_psnr_adv_tgt": None,
        "patch_lpips_adv_tgt": None,
        "whole_mse_adv_tgt": None,
        "whole_ssim_adv_tgt": None,
        "whole_psnr_adv_tgt": None,
        "whole_lpips_adv_tgt": None,
        "patch_mse_adv_base": None,
        "patch_ssim_adv_base": None,
        "patch_psnr_adv_base": None,
        "patch_lpips_adv_base": None,
        "whole_mse_adv_base": None,
        "whole_ssim_adv_base": None,
        "whole_psnr_adv_base": None,
        "whole_lpips_adv_base": None,
        "saved_image_path": None,
        "viz_path": None,
    }

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", device)
        lpips_metric = build_lpips_metric(device)

        image_size = run_cfg["image_size"]
        root_dir = os.path.join(run_cfg["data_root"], "train")

        img_base = Image.open(os.path.join(root_dir, run_cfg["base_name"])).convert("RGB")
        img_tgt = Image.open(os.path.join(root_dir, run_cfg["tgt_name"])).convert("RGB")

        if run_cfg["boxA"] is None:
            boxA_orig = load_svhn_bbox(run_cfg["data_root"], run_cfg["base_name"])
        else:
            boxA_orig = torch.tensor(run_cfg["boxA"], dtype=torch.float32)

        if run_cfg["boxB"] is None:
            w = boxA_orig[2] - boxA_orig[0]
            boxB_orig = boxA_orig.clone()
            boxB_orig[0] += w
            boxB_orig[2] += w
        else:
            boxB_orig = torch.tensor(run_cfg["boxB"], dtype=torch.float32)

        boxes_stack = torch.stack([boxA_orig, boxB_orig], dim=0)
        x_base, boxes_resized = apply_det_transform(img_base, boxes_stack, image_size)
        x_tgt, _ = apply_det_transform(img_tgt, boxes_stack, image_size)
        boxA_rs, boxB_rs = boxes_resized[0], boxes_resized[1]

        xA1, yA1, xA2, yA2 = clamp_box_xyxy(boxA_rs, image_size)
        xB1, yB1, xB2, yB2 = clamp_box_xyxy(boxB_rs, image_size)

        if (xA2 - xA1 != xB2 - xB1) or (yA2 - yA1 != yB2 - yB1):
            raise ValueError("boxA and boxB must have same width and height after resize.")

        if run_cfg["compressor"] == "neural":
            compressor = NeuralCompressor(
                model_id=run_cfg["model_id"],
                quality_factor=run_cfg["quality"],
                device=device,
                checkpoint_path=run_cfg.get("checkpoint_path"),
            )
        else:
            compressor = JpegCompressor(
                differentiable=True,
                quality_factor=run_cfg["quality"],
                image_size=run_cfg["image_size"],
                device=device,
            )

        with torch.no_grad():
            x_tgt = x_tgt.unsqueeze(0).to(device)
            bytes_tgt = compressor.compress_bytes(x_tgt)[0]
            emb_tgt = compressor.compress_till_rounding(x_tgt)["y_hat"]
            emb_tgt_round = [torch.round(e) for e in emb_tgt]
            num_emb = sum(e.numel() for e in emb_tgt_round)
            bytes_base = compressor.compress_bytes(x_base.unsqueeze(0).to(device))[0]

        x_adv = x_base.unsqueeze(0).to(device).clone().requires_grad_(True)
        x_base = x_base.to(device)

        opt = torch.optim.Adam([x_adv], lr=run_cfg["lr"])

        final_hamming = None
        stop_step = None

        pbar = tqdm(range(run_cfg["num_steps"]), desc="Optimizing", dynamic_ncols=True)
        for it in pbar:
            temp = compressor.compress_till_rounding(x_adv)
            emb_adv = temp["y_hat"]

            loss_tgt = torch.zeros((1,), device=device)
            for ea, et in zip(emb_adv, emb_tgt_round):
                loss_tgt += torch.sum((ea - et) ** 2, dim=tuple(range(1, ea.dim())))
            loss_tgt = loss_tgt / num_emb

            loss_sim = F.mse_loss(x_adv, x_base.unsqueeze(0))

            patchA_adv = x_adv[0, :, yA1:yA2, xA1:xA2]
            patchB_adv = x_adv[0, :, yB1:yB2, xB1:xB2]
            patchA_base = x_base[:, yA1:yA2, xA1:xA2]
            patchB_base = x_base[:, yB1:yB2, xB1:xB2]

            loss_swapA = torch.mean((patchA_adv - patchB_base) ** 2)
            loss_swapB = torch.mean((patchB_adv - patchA_base) ** 2)

            bg_mask = torch.ones_like(x_adv)
            bg_mask[:, :, yA1:yA2, xA1:xA2] = 0
            bg_mask[:, :, yB1:yB2, xB1:xB2] = 0
            loss_bg = torch.sum(bg_mask * (x_adv - x_base)) / bg_mask.sum().clamp(min=1)

            loss_tv = total_variation(x_adv)

            loss = (
                loss_tgt
                + run_cfg["patch_coef"] * (loss_swapA + loss_swapB)
                + run_cfg["bg_coef"] * loss_bg
                + run_cfg["tv_coef"] * loss_tv
                + run_cfg["sim_coef"] * loss_sim
            )

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x_adv.clamp_(0, 1)

            with torch.no_grad():
                bytes_adv = compressor.compress_bytes(x_adv)[0]
                if len(bytes_adv) == len(bytes_tgt):
                    hamm = sum(bin(b1 ^ b2).count("1") for b1, b2 in zip(bytes_adv, bytes_tgt))
                else:
                    hamm = len(bytes_adv) * 8
                min_diff = torch.zeros((1,), device=device)
                for ea, et in zip(emb_adv, emb_tgt_round):
                    min_diff = torch.maximum(
                        min_diff,
                        torch.amax(torch.abs(ea - et), dim=tuple(range(1, ea.dim()))),
                    )

            final_hamming = int(hamm)
            stop_step = int(it)
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "tgt": f"{loss_tgt.item():.4f}",
                "swap": f"{(loss_swapA + loss_swapB).item():.4f}",
                "bg": f"{loss_bg.item():.4f}",
                "H": int(hamm),
                "minD": f"{min_diff.item():.4f}",
            })
            if hamm == 0:
                pbar.write("Hamming distance zero achieved; stopping.")
                break

        with torch.no_grad():
            bytes_adv_final = compressor.compress_bytes(x_adv)[0]
            if final_hamming is None:
                if len(bytes_adv_final) == len(bytes_tgt):
                    final_hamming = int(
                        sum(bin(b1 ^ b2).count("1") for b1, b2 in zip(bytes_adv_final, bytes_tgt))
                    )
                else:
                    final_hamming = int(len(bytes_adv_final) * 8)

        with torch.no_grad():
            x_base_b = x_base.unsqueeze(0)
            ssim_boxA_rs = boxA_rs
            if run_cfg["data_root"].endswith("docvqa/") and run_cfg["boxA"] is not None:
                boxA_xywh = torch.as_tensor(run_cfg["boxA"], dtype=torch.float32)
                boxA_xyxy = torch.tensor(
                    [
                        boxA_xywh[0],
                        boxA_xywh[1],
                        boxA_xywh[0] + boxA_xywh[2],
                        boxA_xywh[1] + boxA_xywh[3],
                    ],
                    dtype=torch.float32,
                )
                _, boxA_ssim_resized = apply_det_transform(img_base, boxA_xyxy.unsqueeze(0), image_size)
                ssim_boxA_rs = boxA_ssim_resized[0]
            xA1_ssim, yA1_ssim, xA2_ssim, yA2_ssim = clamp_box_xyxy(ssim_boxA_rs, image_size)

            whole_mse_adv_tgt = float(F.mse_loss(x_adv, x_tgt).item())
            whole_ssim_adv_tgt = float(ssim_torch(x_adv, x_tgt).item())
            whole_psnr_adv_tgt = float(psnr_torch(x_adv, x_tgt).item())

            whole_mse_adv_base = float(F.mse_loss(x_adv, x_base_b).item())
            whole_ssim_adv_base = float(ssim_torch(x_adv, x_base_b).item())
            whole_psnr_adv_base = float(psnr_torch(x_adv, x_base_b).item())

            patch_adv = x_adv[:, :, yA1_ssim:yA2_ssim, xA1_ssim:xA2_ssim]
            patch_tgt = x_tgt[:, :, yA1_ssim:yA2_ssim, xA1_ssim:xA2_ssim]
            patch_base = x_base_b[:, :, yA1_ssim:yA2_ssim, xA1_ssim:xA2_ssim]
            patch_adv_lpips = F.interpolate(
                patch_adv,
                size=(LPIPS_PATCH_SIZE, LPIPS_PATCH_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            patch_tgt_lpips = F.interpolate(
                patch_tgt,
                size=(LPIPS_PATCH_SIZE, LPIPS_PATCH_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            patch_base_lpips = F.interpolate(
                patch_base,
                size=(LPIPS_PATCH_SIZE, LPIPS_PATCH_SIZE),
                mode="bilinear",
                align_corners=False,
            )

            patch_mse_adv_tgt = float(F.mse_loss(patch_adv, patch_tgt).item())
            patch_ssim_adv_tgt = float(ssim_torch(patch_adv, patch_tgt).item())
            patch_psnr_adv_tgt = float(psnr_torch(patch_adv, patch_tgt).item())
            patch_lpips_adv_tgt = float(lpips_score(lpips_metric, patch_adv_lpips, patch_tgt_lpips))

            patch_mse_adv_base = float(F.mse_loss(patch_adv, patch_base).item())
            patch_ssim_adv_base = float(ssim_torch(patch_adv, patch_base).item())
            patch_psnr_adv_base = float(psnr_torch(patch_adv, patch_base).item())
            patch_lpips_adv_base = float(lpips_score(lpips_metric, patch_adv_lpips, patch_base_lpips))

            whole_lpips_adv_tgt = float(lpips_score(lpips_metric, x_adv, x_tgt))
            whole_lpips_adv_base = float(lpips_score(lpips_metric, x_adv, x_base_b))

        print("Quality metrics:")
        print(
            f"  adv-target whole: SSIM={whole_ssim_adv_tgt:.4f}; "
            f"PSNR={whole_psnr_adv_tgt:.2f}dB; LPIPS={whole_lpips_adv_tgt:.4f}"
        )
        print(
            f"  adv-target patch A: SSIM={patch_ssim_adv_tgt:.4f}; "
            f"PSNR={patch_psnr_adv_tgt:.2f}dB; LPIPS={patch_lpips_adv_tgt:.4f}"
        )
        print(
            f"  adv-base whole: SSIM={whole_ssim_adv_base:.4f}; "
            f"PSNR={whole_psnr_adv_base:.2f}dB; LPIPS={whole_lpips_adv_base:.4f}"
        )
        print(
            f"  adv-base patch A: SSIM={patch_ssim_adv_base:.4f}; "
            f"PSNR={patch_psnr_adv_base:.2f}dB; LPIPS={patch_lpips_adv_base:.4f}"
        )

        viz_path = None
        if run_cfg.get("viz_name"):
            output_dir, viz_path = run_cfg["output_dir"], run_cfg["viz_name"]
            os.makedirs(output_dir, exist_ok=True)
            if not os.path.isabs(viz_path):
                viz_path = os.path.join(output_dir, viz_path)
            save_trips_with_bitstreams(
                x_base.detach().cpu(),
                x_tgt.detach().cpu().squeeze(0),
                x_adv.detach().cpu().squeeze(0),
                bytes_base,
                bytes_tgt,
                bytes_adv_final,
                viz_path,
            )
            print(f"Saved visualization to {viz_path}")

        out_img = (x_adv.detach().cpu().squeeze(0).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        saved_image_path = os.path.join(root_dir, run_cfg["save_name"])
        Image.fromarray(out_img).save(saved_image_path)

        print(f"\nSaved optimized image to {saved_image_path}")

        result["status"] = "success"
        result["collision_found"] = bool(final_hamming == 0)
        result["final_hamming"] = final_hamming
        result["stop_step"] = stop_step
        result["patch_mse_adv_tgt"] = patch_mse_adv_tgt
        result["patch_ssim_adv_tgt"] = patch_ssim_adv_tgt
        result["patch_psnr_adv_tgt"] = patch_psnr_adv_tgt
        result["patch_lpips_adv_tgt"] = patch_lpips_adv_tgt
        result["whole_mse_adv_tgt"] = whole_mse_adv_tgt
        result["whole_ssim_adv_tgt"] = whole_ssim_adv_tgt
        result["whole_psnr_adv_tgt"] = whole_psnr_adv_tgt
        result["whole_lpips_adv_tgt"] = whole_lpips_adv_tgt
        result["patch_mse_adv_base"] = patch_mse_adv_base
        result["patch_ssim_adv_base"] = patch_ssim_adv_base
        result["patch_psnr_adv_base"] = patch_psnr_adv_base
        result["patch_lpips_adv_base"] = patch_lpips_adv_base
        result["whole_mse_adv_base"] = whole_mse_adv_base
        result["whole_ssim_adv_base"] = whole_ssim_adv_base
        result["whole_psnr_adv_base"] = whole_psnr_adv_base
        result["whole_lpips_adv_base"] = whole_lpips_adv_base
        result["saved_image_path"] = saved_image_path
        result["viz_path"] = viz_path

    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"

    result["elapsed_sec"] = float(time.monotonic() - start_time)
    print(f"Total time {result['elapsed_sec']:.1f}s")
    return result


def main():
    result = run_patch_swap(CONFIG)
    if result["status"] != "success":
        raise SystemExit(result["error"] or "patch swap run failed")


if __name__ == "__main__":
    main()
