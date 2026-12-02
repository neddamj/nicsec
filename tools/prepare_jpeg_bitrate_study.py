"""Prepare the approved 50-CelebA/50-SVHN masking and six-DocVQA study."""
from pathlib import Path
import argparse
import json
import random

import h5py
from PIL import Image


def swap_box_in_edited_pixels(box_xywh, original_size, edited_size):
    """The optimizer transforms boxes using the edited source image dimensions."""
    x, y, width, height = box_xywh
    scale_x = edited_size[0] / original_size[0]
    scale_y = edited_size[1] / original_size[1]
    return [round(x * scale_x), round(y * scale_y),
            round((x + width) * scale_x), round((y + height) * scale_y)]


def prepare(root, output):
    rng = random.Random(17)
    common = {"model_id": "my_mbt2018_mean", "lr": 0.001, "seed": 17, "device": "cuda:0"}
    cases = []
    partition = root / "data/celeba/list_eval_partition.txt"
    names = sorted(line.split()[0] for line in partition.read_text().splitlines() if line.split()[1] == "0")
    for name in sorted(rng.sample(names, 50)):
        x, y = rng.randrange(240), rng.randrange(240)
        cases.append({"id": f"celeba_{Path(name).stem}", "attack": "patch-scramble", "dataset": "celeba",
                      "split": "train", "original": {"path": str(root / "data/celeba/img_align_celeba" / name)},
                      "image_size": 256, "transform": "pil_resize_to_tensor", "patch_xywh": [x, y, 16, 16],
                      "config": {**common, "num_steps": 5000, "patch_size": 8, "scramble_factor": 0.01}})
    train = root / "data/svhn_full/train_extracted/train"
    with h5py.File(train / "digitStruct.mat", "r") as annotations:
        names, boxes = annotations["digitStruct/name"], annotations["digitStruct/bbox"]
        for index in rng.sample(range(len(names)), len(names)):
            name = "".join(chr(int(c[0])) for c in annotations[names[index][0]][:])
            bbox = annotations[boxes[index][0]]
            def first(field):
                values = bbox[field]
                return float(values[0][0]) if len(values) == 1 else float(annotations[values[0][0]][0][0])
            left, top, width, height = (first(f) for f in ("left", "top", "width", "height"))
            path = train / name
            with Image.open(path) as image:
                w, h = image.size
            x1, y1 = max(0, round(left * 256 / w)), max(0, round(top * 256 / h))
            x2, y2 = min(256, round((left + width) * 256 / w)), min(256, round((top + height) * 256 / h))
            if min(x2 - x1, y2 - y1) < 3:
                continue
            cases.append({"id": f"svhn_{Path(name).stem}", "attack": "patch-scramble", "dataset": "svhn",
                          "split": "train", "original": {"path": str(path)}, "image_size": 256,
                          "transform": "v2_float_resize", "patch_xywh": [x1, y1, x2 - x1, y2 - y1],
                          "annotation": {"path": str(train / "digitStruct.mat"), "index": index,
                                         "first_digit_xywh": [left, top, width, height]},
                          "config": {**common, "num_steps": 5000, "patch_size": 8, "scramble_factor": 0.01}})
            if len(cases) == 100:
                break
    source = json.loads((root / "nicsec/configs/patch_swap_experiments.json").read_text())
    for cfg in source["experiments"]:
        name = Path(cfg["tgt_name"]).stem
        with Image.open(root / "data/docvqa/train" / cfg["tgt_name"]) as original:
            with Image.open(root / "data/docvqa/train" / cfg["base_name"]) as edited:
                box = swap_box_in_edited_pixels(cfg["boxA"], original.size, edited.size)
        cases.append({"id": f"docvqa_{name}", "attack": "patch-swap", "dataset": "docvqa", "split": "train",
                      "original": {"path": str(root / "data/docvqa/train" / cfg["tgt_name"])},
                      "edited": {"path": str(root / "data/docvqa/train" / cfg["base_name"])},
                      "image_size": 512, "transform": "v2_float_resize", "boxA_xyxy": box, "boxB_xyxy": box,
                      "config": {**common, "num_steps": 10000, "patch_coef": 0.5, "bg_coef": 0,
                                 "tv_coef": 0, "sim_coef": 0.0}})
    for index, case in enumerate(cases):
        case["config"]["device"] = f"cuda:{index % 4}"
    study = {"schema_version": 1, "seed": 17, "tolerance": 0.05,
             "runtime": {"device": "cuda:0", "devices": [f"cuda:{i}" for i in range(4)],
                         "torch_threads": 96, "torch_interop_threads": 96},
             "selection": "Seed 17; 50 CelebA training images and 50 SVHN training images; first annotated SVHN digit; six existing DocVQA pairs",
             "limitations": ["Masking uses 50 CelebA and 50 SVHN cases, not the paper's unknown six-dataset mixture.",
                              "JPEG limits are 5000 masking steps and 10000 swapping steps. Published NIC budgets differ by architecture.",
                              "DocVQA source boxes are converted from original-image XYWH to edited-image XYXY, including resolution scaling. Existing matrices are unchanged.",
                              "Masking QFs are calibrated separately for each resize pipeline; the case sets are frozen before calibration."],
             "cases": cases}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(study, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(Path(__file__).resolve().parents[1], args.output)
