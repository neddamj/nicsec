"""
Two-patch swap collision attack.
Swaps the content of boxA <-> boxB while matching the target bitstream.
"""
import os
from datetime import datetime

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T
from torchvision.tv_tensors import BoundingBoxes, Image as TVImage
from tqdm import tqdm

from compressor import NeuralCompressor, JpegCompressor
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
}
img_id = 6
dataset = "docvqa"
CONFIG = {
    "data_root": f"/home/jmadden2/Documents/Research/nicsec/data/{dataset}/",
    "base_name": f"{img_id}_edit.png",      # appearance starts from this
    "tgt_name":  f"{img_id}.png",           # supplies target bitstream
    "save_name": f"{img_id}_swapped.png",
    "image_size": 512,
    "compressor": "neural",
    "model_id": "my_bmshj2018_factorized",  # compressor model
    "quality": 1,
    "lr": 1e-3,
    "num_steps": 10000,
    "patch_coef": 0.5,                      # weight for swap losses
    "bg_coef": 0,                           # weight for keeping background near base image
    "tv_coef": 0,                        # helps hide seams
    "sim_coef": 0.0,                        # weight for overall similarity to base image
    "viz_name": f"{img_id}_viz.png",        # saved grid of base/target/adv with bitstreams; set to None to skip
    "output_dir": f"../outputs/patch_swap/{dataset}",
    # Set boxes in ORIGINAL pixel coords (x1,y1,x2,y2). If None, auto choices:
    "boxA": [100, 100, 50, 50],             # default: SVHN first digit bbox
    "boxB": [100, 100, 50, 50],             # default: boxA shifted right by its width
}

if CONFIG["data_root"].endswith("docvqa/"):
    CONFIG["boxA"] = docvqa_coords.get(img_id, None)
    CONFIG["boxB"] = docvqa_coords.get(img_id, None)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

def det_transform(image_size):
    return T.Compose([
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Resize((image_size, image_size))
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
    x2 = max(x1 + 1, min(size,     int(round(box_vals[2]))))
    y2 = max(y1 + 1, min(size,     int(round(box_vals[3]))))
    return x1, y1, x2, y2

def total_variation(x):
    return (torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])) +
            torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])))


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

    # Bottom row: images
    for ax_img, img, label in zip(axes, np_imgs, labels):
        ax_img.imshow(img)
        ax_img.axis("off")
        ax_img.set_title(label, fontsize=9, pad=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
cfg = CONFIG
image_size = cfg["image_size"]
root_dir = os.path.join(cfg["data_root"], "train")

# Load images
img_base = Image.open(os.path.join(root_dir, cfg["base_name"])).convert("RGB")
img_tgt  = Image.open(os.path.join(root_dir, cfg["tgt_name"])).convert("RGB")

# Boxes in original coords
if cfg["boxA"] is None:
    boxA_orig = load_svhn_bbox(cfg["data_root"], cfg["base_name"])
else:
    boxA_orig = torch.tensor(cfg["boxA"], dtype=torch.float32)

if cfg["boxB"] is None:
    w = boxA_orig[2] - boxA_orig[0]
    boxB_orig = boxA_orig.clone()
    boxB_orig[0] += w
    boxB_orig[2] += w
else:
    boxB_orig = torch.tensor(cfg["boxB"], dtype=torch.float32)

# Resize images + boxes consistently
boxes_stack = torch.stack([boxA_orig, boxB_orig], dim=0)
x_base, boxes_resized = apply_det_transform(img_base, boxes_stack, image_size)
x_tgt,  _             = apply_det_transform(img_tgt,  boxes_stack, image_size)
boxA_rs, boxB_rs = boxes_resized[0], boxes_resized[1]

# Clamp to ints inside canvas
xA1, yA1, xA2, yA2 = clamp_box_xyxy(boxA_rs, image_size)
xB1, yB1, xB2, yB2 = clamp_box_xyxy(boxB_rs, image_size)

# Sanity: same size patches
if (xA2 - xA1 != xB2 - xB1) or (yA2 - yA1 != yB2 - yB1):
    raise ValueError("boxA and boxB must have same width and height after resize.")

# Compressor + targets
if cfg["compressor"] == "neural":
    compressor = NeuralCompressor(model_id=cfg["model_id"], quality_factor=cfg["quality"], device=device)
else:
    compressor = JpegCompressor(differentiable=True, quality_factor=cfg["quality"], image_size=cfg["image_size"], device=device)

with torch.no_grad():
    x_tgt = x_tgt.unsqueeze(0).to(device)
    bytes_tgt = compressor.compress(x_tgt)["strings"][0][0]
    emb_tgt = compressor.compress_till_rounding(x_tgt)["y_hat"]
    emb_tgt_round = [torch.round(e) for e in emb_tgt]
    num_emb = sum(e.numel() for e in emb_tgt_round)
    bytes_base = compressor.compress(x_base.unsqueeze(0).to(device))["strings"][0][0]

# Initialize adversarial image
x_adv = x_base.unsqueeze(0).to(device).clone().requires_grad_(True)
x_base = x_base.to(device)

opt = torch.optim.Adam([x_adv], lr=cfg["lr"])
start = datetime.now()

pbar = tqdm(range(cfg["num_steps"]), desc="Optimizing", dynamic_ncols=True)
for it in pbar:
    temp = compressor.compress_till_rounding(x_adv)
    emb_adv = temp["y_hat"]

    loss_tgt = torch.zeros((1,), device=device)
    for ea, et in zip(emb_adv, emb_tgt_round):
        loss_tgt += torch.sum((ea - et) ** 2, dim=tuple(range(1, ea.dim())))
    loss_tgt = loss_tgt / num_emb

    loss_sim = F.mse_loss(x_adv, x_base.unsqueeze(0))

    # Swap losses
    patchA_adv = x_adv[0, :, yA1:yA2, xA1:xA2]
    patchB_adv = x_adv[0, :, yB1:yB2, xB1:xB2]
    patchA_base = x_base[:, yA1:yA2, xA1:xA2]
    patchB_base = x_base[:, yB1:yB2, xB1:xB2]

    loss_swapA = torch.mean((patchA_adv - patchB_base) ** 2)  # A should look like original B
    loss_swapB = torch.mean((patchB_adv - patchA_base) ** 2)  # B should look like original A

    # Background fidelity (outside both patches)
    bg_mask = torch.ones_like(x_adv)
    bg_mask[:, :, yA1:yA2, xA1:xA2] = 0
    bg_mask[:, :, yB1:yB2, xB1:xB2] = 0
    loss_bg = torch.sum(bg_mask * (x_adv - x_base)) / bg_mask.sum().clamp(min=1)

    loss_tv = total_variation(x_adv)

    loss = (
        loss_tgt
        + cfg["patch_coef"] * (loss_swapA + loss_swapB)
        + cfg["bg_coef"] * loss_bg
        + cfg["tv_coef"] * loss_tv
        + cfg["sim_coef"] * loss_sim
    )

    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        x_adv.clamp_(0, 1)

    # Hamming distance check
    with torch.no_grad():
        bytes_adv = compressor.compress(x_adv)["strings"][0][0]
        if len(bytes_adv) == len(bytes_tgt):
            hamm = sum(bin(b1 ^ b2).count("1") for b1, b2 in zip(bytes_adv, bytes_tgt))
        else:
            hamm = len(bytes_adv) * 8
        min_diff = torch.zeros((1,), device=device)
        for ea, et in zip(emb_adv, emb_tgt_round):
            min_diff = torch.maximum(min_diff,
                                     torch.amax(torch.abs(ea - et), dim=tuple(range(1, ea.dim()))))
    pbar.set_postfix({
        "loss": f"{loss.item():.4f}",
        "tgt": f"{loss_tgt.item():.4f}",
        "swap": f"{(loss_swapA+loss_swapB).item():.4f}",
        "bg": f"{loss_bg.item():.4f}",
        "H": int(hamm),
        "minD": f"{min_diff.item():.4f}",
    })
    if hamm == 0:
        pbar.write("Hamming distance zero achieved; stopping.")
        break

# Final bitstream + visualization
with torch.no_grad():
    bytes_adv_final = compressor.compress(x_adv)["strings"][0][0]

# Quality metrics (adv vs target/base, image-level + patch-level)
with torch.no_grad():
    x_base_b = x_base.unsqueeze(0)
    ssim_boxA_rs = boxA_rs
    if cfg["data_root"].endswith("docvqa/") and cfg["boxA"] is not None:
        # DocVQA coords are configured as XYWH; convert to XYXY for patch metrics only.
        boxA_xywh = torch.as_tensor(cfg["boxA"], dtype=torch.float32)
        boxA_xyxy = torch.tensor(
            [boxA_xywh[0], boxA_xywh[1], boxA_xywh[0] + boxA_xywh[2], boxA_xywh[1] + boxA_xywh[3]],
            dtype=torch.float32,
        )
        _, boxA_ssim_resized = apply_det_transform(img_base, boxA_xyxy.unsqueeze(0), image_size)
        ssim_boxA_rs = boxA_ssim_resized[0]
    xA1_ssim, yA1_ssim, xA2_ssim, yA2_ssim = clamp_box_xyxy(ssim_boxA_rs, image_size)

    whole_ssim_adv_tgt = float(ssim_torch(x_adv, x_tgt).item())
    whole_psnr_adv_tgt = float(psnr_torch(x_adv, x_tgt).item())
    whole_ssim_adv_base = float(ssim_torch(x_adv, x_base_b).item())
    whole_psnr_adv_base = float(psnr_torch(x_adv, x_base_b).item())

    patch_adv = x_adv[:, :, yA1_ssim:yA2_ssim, xA1_ssim:xA2_ssim]
    patch_tgt = x_tgt[:, :, yA1_ssim:yA2_ssim, xA1_ssim:xA2_ssim]
    patch_base = x_base_b[:, :, yA1_ssim:yA2_ssim, xA1_ssim:xA2_ssim]

    patch_ssim_adv_tgt = float(ssim_torch(patch_adv, patch_tgt).item())
    patch_psnr_adv_tgt = float(psnr_torch(patch_adv, patch_tgt).item())

    patch_ssim_adv_base = float(ssim_torch(patch_adv, patch_base).item())
    patch_psnr_adv_base = float(psnr_torch(patch_adv, patch_base).item())

print("Quality metrics:")
print(f"  adv-target whole: SSIM={whole_ssim_adv_tgt:.4f}; PSNR={whole_psnr_adv_tgt:.2f}dB")
print(f"  adv-target patch A: SSIM={patch_ssim_adv_tgt:.4f}; PSNR={patch_psnr_adv_tgt:.2f}dB")
print(f"  adv-base whole: SSIM={whole_ssim_adv_base:.4f}; PSNR={whole_psnr_adv_base:.2f}dB")
print(f"  adv-base patch A: SSIM={patch_ssim_adv_base:.4f}; PSNR={patch_psnr_adv_base:.2f}dB")

if cfg.get("viz_name"):
    output_dir, viz_path = cfg["output_dir"], cfg["viz_name"]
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

# Save
out_img = (x_adv.detach().cpu().squeeze(0).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
Image.fromarray(out_img).save(os.path.join(root_dir, cfg["save_name"]))
print(f"\nSaved optimized image to {os.path.join(root_dir, cfg['save_name'])}")
print(f"Total time {(datetime.now()-start).total_seconds():.1f}s")
