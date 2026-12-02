"""Measure codec payload rates and freeze a JPEG bitrate study."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path


RATE_DEFINITION = "8 * sum(stream byte lengths) / valid image pixels; excludes external metadata"
JPEG_CODEC = "local DiffJPEG differentiable=True; int32 coefficients; zlib"
LEVEL_TARGETS = {"low": 0.1, "medium": 0.4, "high": 1.0}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def payload_rates(strings, image_sizes, padded_sizes=None):
    """Return one rate per image, counting every stream at that image index."""
    if not isinstance(strings, list) or not strings:
        raise ValueError("strings must be a non-empty list of stream batches")
    count = len(image_sizes)
    if not count or any(not isinstance(s, list) or len(s) != count for s in strings):
        raise ValueError("each stream must contain one byte string per image")
    if padded_sizes is not None and len(padded_sizes) != count:
        raise ValueError("padded_sizes must contain one size per image")
    rows = []
    for i, size in enumerate(image_sizes):
        if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
            raise ValueError("image dimensions must be positive integers")
        height, width = size
        if any(not isinstance(s[i], bytes) for s in strings):
            raise ValueError("encoded streams must contain bytes")
        lengths = [len(s[i]) for s in strings]
        row = {"height": height, "width": width, "stream_bytes": lengths,
               "payload_bytes": sum(lengths), "payload_bpp": 8 * sum(lengths) / (height * width)}
        if padded_sizes is not None:
            padded = padded_sizes[i]
            if (len(padded) != 2 or any(type(n) is not int for n in padded)
                    or padded[0] < height or padded[1] < width):
                raise ValueError("padded dimensions must contain the valid image")
            row["padded_height"], row["padded_width"] = padded
        rows.append(row)
    return rows


def payload_observation(original, adversarial, height, width):
    """Compare all streams for one candidate, without re-encoding a tensor."""
    before = payload_rates(original, [(height, width)])[0]
    after = payload_rates(adversarial, [(height, width)])[0]
    return {"rate_definition": RATE_DEFINITION, "original": before, "adversarial": after,
            "full_payload_collision": original == adversarial,
            "original_stream_sha256": [hashlib.sha256(s[0]).hexdigest() for s in original],
            "adversarial_stream_sha256": [hashlib.sha256(s[0]).hexdigest() for s in adversarial]}


def image_streams(strings, index):
    return [[stream[index]] for stream in strings]


def select_quality(measurements, target_bpp, tolerance, fixed_quality=None):
    if not math.isfinite(target_bpp) or target_bpp <= 0:
        raise ValueError("target_bpp must be positive and finite")
    if not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise ValueError("tolerance must be finite and in [0, 1)")
    if not measurements or any(not math.isfinite(row["mean_bpp"]) or row["mean_bpp"] < 0
                               or type(row["qf"]) is not int or not 1 <= row["qf"] <= 99
                               for row in measurements):
        raise ValueError("calibration requires finite rates and integer QFs 1 through 99")
    candidates = [r for r in measurements if fixed_quality is None or r["qf"] == fixed_quality]
    if not candidates:
        raise ValueError("fixed quality is absent from calibration")
    selected = min(candidates, key=lambda r: (abs(r["mean_bpp"] - target_bpp), r["qf"]))
    error = abs(selected["mean_bpp"] - target_bpp) / target_bpp
    return {"qf": selected["qf"], "target_bpp": target_bpp, "mean_bpp": selected["mean_bpp"],
            "relative_error": error, "tolerance": tolerance,
            "matched": error <= tolerance, "status": "matched" if error <= tolerance else "unmatched",
            "fixed_baseline": fixed_quality is not None}


def load_case(path):
    """Read a single frozen case and verify its source image bytes."""
    path = Path(path).resolve()
    case = json.loads(path.read_text())
    if case.get("schema_version") != 1 or case.get("attack") != "patch-scramble":
        raise ValueError("case manifest must describe one schema-version-1 masking case")
    source = Path(case["original"]["path"])
    if not source.is_absolute():
        source = path.parent / source
    if file_sha256(source) != case["original"]["sha256"]:
        raise ValueError(f"case image hash mismatch: {source}")
    case["original"] = {**case["original"], "path": str(source.resolve())}
    patch = case["patch_xywh"]
    size = case["image_size"]
    if (len(patch) != 4 or any(type(n) is not int for n in patch)
            or min(patch[:2]) < 0 or min(patch[2:]) < 1
            or patch[0] + patch[2] > size or patch[1] + patch[3] > size):
        raise ValueError("case patch must be an integer XYWH box inside the processed image")
    return case


def case_tensor(case):
    """Apply a declared existing resize pipeline, then check the frozen tensor."""
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms import v2 as T

    size = case["image_size"]
    if case["transform"] == "pil_resize_to_tensor":
        transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    elif case["transform"] == "v2_float_resize":
        transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Resize((size, size))])
    else:
        raise ValueError(f"unknown case transform: {case['transform']}")
    with Image.open(case["original"]["path"]) as image:
        tensor = transform(image.convert("RGB"))
    digest = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
    expected = case.get("tensor_sha256")
    if expected is not None and digest != expected:
        raise ValueError(f"processed tensor hash mismatch: {case['id']}")
    return tensor, digest


def freeze_case(case, base_dir):
    """Resolve image identities once, before any codec is constructed."""
    frozen = json.loads(json.dumps(case))
    frozen["schema_version"] = 1
    for role in ("original", "edited"):
        if role in frozen:
            path = (base_dir / frozen[role]["path"]).resolve()
            frozen[role] = {"path": str(path), "sha256": file_sha256(path)}
    tensor, digest = case_tensor(frozen)
    frozen["tensor_sha256"] = digest
    frozen["dtype"] = str(tensor.dtype)
    frozen["processed_shape"] = list(tensor.shape)
    if "annotation" in frozen:
        annotation = (base_dir / frozen["annotation"]["path"]).resolve()
        frozen["annotation"].update(path=str(annotation), sha256=file_sha256(annotation))
    if "edited" in frozen:
        _, edited_digest = case_tensor({**frozen, "original": frozen["edited"], "tensor_sha256": None})
        frozen["edited_tensor_sha256"] = edited_digest
    return frozen


def snapshot_source(output):
    """Preserve the actual study source, including uncommitted files."""
    from .baseline_capture import source_metadata

    root = Path(__file__).resolve().parents[1]
    paths = [root / "AGENTS.md", root / "environment.yml",
             root / "environment-reference-linux-64.yml", root / "ruff.toml", root / "pytest.ini"]
    paths += [p for directory in ("nicsec", "tests", "tools") for p in (root / directory).rglob("*")
              if p.is_file() and "__pycache__" not in p.parts
              and p.suffix in {".py", ".json", ".md", ".csv"} and "results" not in p.parts]
    paths = sorted(set(paths))
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
    return {"git": source_metadata(root), "files": {str(p.relative_to(root)): file_sha256(p) for p in paths},
            "archive_sha256": file_sha256(output / "source.tar.gz")}


def experiment_config(case, case_path, quality, name):
    cfg = {**case["config"], "name": name, "enabled": True,
           "save_visualization": True, "visualize": False}
    if case["attack"] == "patch-scramble":
        cfg.update(case_manifest=str(case_path), quality_factor=quality,
                   compressor_type="jpeg", batch_size=1, num_batches=1, num_patches=1,
                   image_size=case["image_size"], dataset=case["dataset"])
    else:
        original, edited = Path(case["original"]["path"]), Path(case["edited"]["path"])
        if original.parent != edited.parent or original.parent.name != "train":
            raise ValueError("swapping images must share the existing data_root/train layout")
        cfg.update(compressor="jpeg", quality=quality, image_size=case["image_size"],
                   data_root=str(original.parent.parent), base_name=edited.name, tgt_name=original.name,
                   save_name="adversarial.png", viz_name="comparison.png",
                   boxA=case["boxA_xyxy"], boxB=case["boxB_xyxy"])
    return cfg


def calibrate(study_path, output):
    import torch
    from .__main__ import _runtime_identity, validate_config
    from .diffjpeg.diffjpeg import DiffJPEG

    study_path, output = Path(study_path).resolve(), Path(output).resolve()
    study = json.loads(study_path.read_text())
    if study.get("schema_version") != 1 or not study.get("cases"):
        raise ValueError("study must contain schema_version 1 and non-empty cases")
    ids = [case["id"] for case in study["cases"]]
    if len(ids) != len(set(ids)) or any(not name or Path(name).name != name for name in ids):
        raise ValueError("case IDs must be unique filenames")
    device = study["runtime"]["device"]
    torch.set_num_threads(study["runtime"]["torch_threads"])
    torch.set_num_interop_threads(study["runtime"]["torch_interop_threads"])
    if device.startswith("cuda"):
        torch.empty(1, device=device)
    cases = [freeze_case(c, study_path.parent) for c in study["cases"]]
    if any(c["image_size"] % 16 for c in cases):
        raise ValueError("DiffJPEG study dimensions must be multiples of 16")
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    source = snapshot_source(output)
    groups = {}
    for case in cases:
        write_json(output / "cases" / f"{case['id']}.json", case)
        key = f"{case['attack']}_{case['transform']}_{case['image_size']}"
        groups.setdefault(key, {"attack": case["attack"], "cases": [], "measurements": []})["cases"].append(case)
    selections = {}
    for key, group in groups.items():
        tensors = [case_tensor(c)[0].unsqueeze(0).to(device) for c in group["cases"]]
        size = group["cases"][0]["image_size"]
        with torch.no_grad():
            for quality in range(1, 100):
                codec = DiffJPEG(size, size, differentiable=True, quality=quality).to(device)
                rows = []
                for case, tensor in zip(group["cases"], tensors):
                    rate = payload_rates(codec.compress(tensor)["strings"], [(size, size)])[0]
                    rows.append({"case_id": case["id"], **rate})
                rates = [r["payload_bpp"] for r in rows]
                group["measurements"].append({"qf": quality, "mean_bpp": statistics.mean(rates),
                    "std_bpp": statistics.stdev(rates) if len(rates) > 1 else None,
                    "min_bpp": min(rates), "max_bpp": max(rates),
                    "total_bits_per_total_pixels": 8 * sum(r["payload_bytes"] for r in rows) / (len(rows) * size * size),
                    "cases": rows})
                if quality % 10 == 0:
                    print(f"{key}: calibrated QF{quality}/99", flush=True)
        selections[key] = {level: select_quality(group["measurements"], target, study["tolerance"],
                          fixed_quality=5 if level == "low" else None)
                          for level, target in LEVEL_TARGETS.items()}
        del tensors
    experiments = {"patch-scramble": [], "patch-swap": []}
    links = []
    for key, group in groups.items():
        for case in group["cases"]:
            for level, selection in selections[key].items():
                name = f"{case['id']}_{level}_q{selection['qf']}"
                cfg = experiment_config(case, output / "cases" / f"{case['id']}.json", selection["qf"], name)
                experiments[case["attack"]].append(cfg)
                links.append({"experiment_name": name, "case_id": case["id"], "attack": case["attack"],
                              "dataset": case["dataset"], "group": key, "level": level,
                              "selection": selection, "config": cfg})
    for attack, entries in experiments.items():
        if not entries:
            continue
        cfg = {"continue_on_error": True, "experiments": entries}
        validate_config(cfg, attack=attack, require_reproducible=True)
        write_json(output / f"{attack}.json", cfg)
        smoke = json.loads(json.dumps(cfg))
        # One case at every selected quality tests config wiring without changing QFs.
        smoke["experiments"] = smoke["experiments"][:3]
        for cfg in smoke["experiments"]:
            cfg["num_steps"] = 1
        write_json(output / f"{attack}-smoke.json", smoke)
    report = {"schema_version": 1, "study_source": str(study_path), "study_sha256": file_sha256(study_path),
              "codec": JPEG_CODEC, "rate_definition": RATE_DEFINITION, "target_kind": "nominal_paper_bpp",
              "runtime": _runtime_identity(), "runtime_settings": study["runtime"], "source": source,
              "limitations": study["limitations"], "groups": groups, "selections": selections,
              "cases": cases, "experiments": links}
    write_json(output / "study.json", report)
    print(json.dumps(selections, indent=2), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("calibrate")
    command.add_argument("--study", required=True)
    command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    calibrate(args.study, args.output)


if __name__ == "__main__":
    main()
