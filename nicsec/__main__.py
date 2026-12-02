"""Agent-facing command line interface for the nicsec experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any


EXIT_INTERNAL_ERROR = 1
EXIT_INVALID_CONFIG = 2
EXIT_RUN_FAILED = 3
EXIT_REFERENCE_MISMATCH = 4
MANIFEST_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1

SCRAMBLE_MODELS = {
    "my_bmshj2018_factorized_relu",
    "my_bmshj2018_factorized",
    "my_bmshj2018_hyperprior",
    "my_mbt2018",
    "my_mbt2018_mean",
    "my_cheng2020_anchor",
    "my_cheng2020_attn",
}
MODEL_MAX_QUALITY = {
    "my_bmshj2018_factorized_relu": 8,
    "my_bmshj2018_factorized": 8,
    "my_bmshj2018_hyperprior": 8,
    "my_mbt2018": 8,
    "my_mbt2018_mean": 8,
    "my_cheng2020_anchor": 6,
    "my_cheng2020_attn": 6,
}
SCRAMBLE_DATASETS = {"celeba", "imagenette", "kodak", "svhn", "wider-face"}
SCRAMBLE_FIELDS = {
    "case_manifest",
    "lr",
    "batch_size",
    "num_batches",
    "num_steps",
    "model_id",
    "quality_factor",
    "compressor_type",
    "image_size",
    "dataset",
    "num_patches",
    "patch_size",
    "scramble_factor",
    "visualize",
    "save_visualization",
    "output_dir",
    "data_root",
    "device",
    "seed",
    "allow_download",
    "legacy_output",
    "checkpoint_path",
    "checkpoint_sha256",
}
SWAP_FIELDS = {
    "data_root",
    "base_name",
    "tgt_name",
    "save_name",
    "image_size",
    "compressor",
    "model_id",
    "quality",
    "lr",
    "num_steps",
    "patch_coef",
    "bg_coef",
    "tv_coef",
    "sim_coef",
    "visualize",
    "save_visualization",
    "viz_name",
    "output_dir",
    "boxA",
    "boxB",
    "device",
    "seed",
    "allow_download",
    "legacy_output",
    "checkpoint_path",
    "checkpoint_sha256",
}
CONTROL_FIELDS = {"name", "enabled", "save_visualization"}
TOP_LEVEL_FIELDS = {"experiments", "output_root", "continue_on_error"}
PATH_FIELDS = {"data_root", "output_dir", "checkpoint_path", "case_manifest"}
DEVICE_PATTERN = re.compile(r"^(?:cpu|mps|cuda(?::[0-9]+)?)$")
TERMINAL_STATUSES = {"success", "failed", "skipped"}
_SEED_NOT_SUPPLIED = object()
PACKAGE_DISTRIBUTIONS = {
    "torch": "torch",
    "torchvision": "torchvision",
    "compressai": "compressai",
    "numpy": "numpy",
    "Pillow": "Pillow",
    "scikit-image": "scikit-image",
}


class ConfigError(ValueError):
    """A user-editable configuration is invalid."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_number(config: dict[str, Any], key: str, *, minimum: float | None = None) -> None:
    value = config.get(key)
    if not _is_number(value):
        raise ConfigError(f"{key} must be a finite number")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}")


def _require_integer(config: dict[str, Any], key: str, *, minimum: int | None = None) -> None:
    value = config.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{key} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}")


def _resolve_path(value: Any, base_dir: Path, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty path string")
    trailing_separator = value.endswith(("/", os.sep))
    path = Path(value).expanduser()
    resolved = (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
    result = str(resolved)
    if trailing_separator and not result.endswith(os.sep):
        result += os.sep
    return result


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return safe or "experiment"


def _validate_device(value: Any, *, check_device: bool) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not DEVICE_PATTERN.fullmatch(value):
        raise ConfigError("device must be cpu, mps, cuda, or cuda:<index>")
    if not check_device or value == "cpu":
        return

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - the attack environment includes torch
        raise ConfigError(f"cannot check device {value!r}: PyTorch is unavailable") from exc

    if value == "mps":
        available = bool(torch.backends.mps.is_available())
        if not available:
            raise ConfigError("requested device mps is not available")
        return

    if not torch.cuda.is_available():
        raise ConfigError(f"requested device {value} is not available")
    if ":" in value and int(value.split(":", 1)[1]) >= torch.cuda.device_count():
        raise ConfigError(f"requested device {value} is not available")


def _validate_filename(value: Any, field: str, *, allow_empty: bool = False) -> None:
    if value is None and allow_empty:
        return
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ConfigError(f"{field} must be a filename")
    if not value:
        return
    path = Path(value)
    if path.is_absolute() or path.name != value or value in {".", ".."}:
        raise ConfigError(f"{field} must be a filename, not a path")


def _validate_box(value: Any, field: str) -> None:
    if value is None:
        return
    if not isinstance(value, list) or len(value) != 4 or not all(_is_number(item) for item in value):
        raise ConfigError(f"{field} must be null or a list of four finite numbers")


def _validate_checkpoint(item: dict[str, Any], normalized: dict[str, Any], *, check_paths: bool) -> None:
    if "checkpoint_sha256" not in item and "checkpoint_path" not in item:
        return
    if "checkpoint_path" not in item:
        raise ConfigError("checkpoint_sha256 requires checkpoint_path")
    expected = item.get("checkpoint_sha256")
    if expected is not None and (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected)):
        raise ConfigError("checkpoint_sha256 must be a 64-character hexadecimal digest")
    path = Path(normalized["checkpoint_path"])
    if check_paths:
        if not path.is_file():
            raise ConfigError(f"checkpoint_path does not exist: {path}")
        actual = _sha256_file(path)
        if expected is not None and actual.lower() != expected.lower():
            raise ConfigError(f"checkpoint_sha256 does not match {path}")
        normalized["checkpoint_sha256"] = actual


def _validate_common(item: dict[str, Any], *, check_device: bool) -> None:
    if "enabled" in item and not isinstance(item["enabled"], bool):
        raise ConfigError("enabled must be a boolean")
    if "save_visualization" in item and not isinstance(item["save_visualization"], bool):
        raise ConfigError("save_visualization must be a boolean")
    if "visualize" in item and not isinstance(item["visualize"], bool):
        raise ConfigError("visualize must be a boolean")
    if "device" in item:
        _validate_device(item["device"], check_device=check_device)
    if "seed" in item and item["seed"] is not None:
        _require_integer(item, "seed")
    for key in ("allow_download", "legacy_output"):
        if key in item and not isinstance(item[key], bool):
            raise ConfigError(f"{key} must be a boolean")


def _check_data_root(path: str, field: str) -> Path:
    root = Path(path)
    if not root.is_dir():
        raise ConfigError(f"{field} does not exist or is not a directory: {root}")
    return root


def _validate_scramble(item: dict[str, Any], *, check_paths: bool, check_device: bool) -> dict[str, Any]:
    unknown = sorted(set(item) - (SCRAMBLE_FIELDS | CONTROL_FIELDS))
    if unknown:
        raise ConfigError(f"unknown patch-scramble field(s): {', '.join(unknown)}")
    _validate_common(item, check_device=check_device)

    required = {
        "lr": ("number", 0),
        "batch_size": ("integer", 1),
        "num_batches": ("integer", 1),
        "num_steps": ("integer", 0),
        "image_size": ("integer", 1),
        "num_patches": ("integer", 1),
        "patch_size": ("integer", 1),
        "scramble_factor": ("number", None),
    }
    for key, (kind, minimum) in required.items():
        if key not in item:
            continue
        if kind == "integer":
            _require_integer(item, key, minimum=minimum)
        else:
            _require_number(item, key, minimum=minimum)

    if "compressor_type" in item and item["compressor_type"] not in {"jpeg", "neural"}:
        raise ConfigError("compressor_type must be jpeg or neural")
    if "dataset" in item and item["dataset"] not in SCRAMBLE_DATASETS:
        raise ConfigError(f"unsupported patch-scramble dataset: {item['dataset']}")
    if "model_id" in item and item["model_id"] not in SCRAMBLE_MODELS:
        raise ConfigError(f"unsupported neural model_id: {item['model_id']}")
    if "quality_factor" in item:
        _require_integer(item, "quality_factor", minimum=1)
        if item.get("compressor_type") == "neural" and "model_id" in item:
            maximum = MODEL_MAX_QUALITY[item["model_id"]]
            if item["quality_factor"] > maximum:
                raise ConfigError(f"quality_factor must be <= {maximum} for {item['model_id']}")
        elif item["quality_factor"] > 100:
            raise ConfigError("quality_factor must be <= 100")
    if "image_size" in item and "patch_size" in item and item["image_size"] <= item["patch_size"]:
        raise ConfigError("image_size must be greater than patch_size")
    if "output_dir" in item:
        _resolve_path(item["output_dir"], Path.cwd(), "output_dir")

    normalized = dict(item)
    if "data_root" in item:
        normalized["data_root"] = _resolve_path(item["data_root"], Path.cwd(), "data_root")
    if "checkpoint_path" in item:
        _validate_checkpoint(item, normalized, check_paths=check_paths)
    if "case_manifest" in item:
        normalized["case_manifest"] = _resolve_path(item["case_manifest"], Path.cwd(), "case_manifest")
        if any(item.get(key, 1) != 1 for key in ("batch_size", "num_batches", "num_patches")):
            raise ConfigError("case replay requires batch_size, num_batches, and num_patches equal to 1")
        if check_paths:
            from .bitrate import load_case
            try:
                case = load_case(normalized["case_manifest"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ConfigError(f"invalid case manifest: {exc}") from exc
            if case["image_size"] != item.get("image_size") or case["dataset"] != item.get("dataset"):
                raise ConfigError("case manifest image_size and dataset must match the experiment")
    if check_paths:
        if item.get("case_manifest"):
            return normalized
        root = _check_data_root(normalized.get("data_root", str(Path.cwd())), "data_root")
        dataset = item.get("dataset", "imagenette")
        if dataset == "kodak" and not (root / "kodak").is_dir():
            raise ConfigError(f"Kodak dataset directory is missing under {root}")
        if dataset == "imagenette" and not (root / "imagenette2").is_dir():
            raise ConfigError(f"Imagenette dataset directory is missing under {root}")
        if dataset == "celeba" and not (root / "celeba").is_dir():
            raise ConfigError(f"CelebA dataset directory is missing under {root}")
        if dataset == "svhn" and not (root / "svhn_full" / "train_extracted" / "train").is_dir():
            raise ConfigError(f"SVHN dataset directory is missing under {root}")
        if dataset == "wider-face":
            raise ConfigError("wider-face requires a network-backed dataset and is not agent-safe offline")
    return normalized


def _validate_swap(item: dict[str, Any], *, check_paths: bool, check_device: bool) -> dict[str, Any]:
    unknown = sorted(set(item) - (SWAP_FIELDS | CONTROL_FIELDS))
    if unknown:
        raise ConfigError(f"unknown patch-swap field(s): {', '.join(unknown)}")
    _validate_common(item, check_device=check_device)

    for key in ("image_size", "num_steps"):
        if key in item:
            _require_integer(item, key, minimum=1)
    for key in ("lr", "patch_coef", "bg_coef", "tv_coef", "sim_coef"):
        if key in item:
            _require_number(item, key)
    if "compressor" in item and item["compressor"] not in {"jpeg", "neural"}:
        raise ConfigError("compressor must be jpeg or neural")
    if "model_id" in item and item["model_id"] not in SCRAMBLE_MODELS:
        raise ConfigError(f"unsupported neural model_id: {item['model_id']}")
    if "quality" in item:
        _require_integer(item, "quality", minimum=1)
        if item.get("compressor") == "neural" and "model_id" in item:
            maximum = MODEL_MAX_QUALITY[item["model_id"]]
            if item["quality"] > maximum:
                raise ConfigError(f"quality must be <= {maximum} for {item['model_id']}")
        elif item["quality"] > 100:
            raise ConfigError("quality must be <= 100")
    for key in ("base_name", "tgt_name", "save_name"):
        if key in item:
            _validate_filename(item[key], key)
    if "viz_name" in item:
        _validate_filename(item["viz_name"], "viz_name", allow_empty=True)
    for key in ("boxA", "boxB"):
        if key in item:
            _validate_box(item[key], key)

    normalized = dict(item)
    if "data_root" not in item:
        raise ConfigError("patch-swap requires data_root")
    normalized["data_root"] = _resolve_path(item["data_root"], Path.cwd(), "data_root")
    if "checkpoint_path" in item:
        _validate_checkpoint(item, normalized, check_paths=check_paths)
    if "output_dir" in item:
        _resolve_path(item["output_dir"], Path.cwd(), "output_dir")
    if check_paths:
        root = _check_data_root(normalized["data_root"], "data_root")
        train_root = root / "train"
        for key in ("base_name", "tgt_name"):
            if key in item and not (train_root / item[key]).is_file():
                raise ConfigError(f"{key} does not exist: {train_root / item[key]}")
    return normalized


def _detect_attack(items: list[dict[str, Any]]) -> str:
    kinds = set()
    for item in items:
        if {"compressor_type", "quality_factor", "scramble_factor", "dataset"} & set(item):
            kinds.add("patch-scramble")
        if {"compressor", "quality", "base_name", "tgt_name", "boxA", "boxB"} & set(item):
            kinds.add("patch-swap")
    if len(kinds) != 1:
        raise ConfigError("configuration must contain only patch-scramble or only patch-swap experiments")
    return kinds.pop()


def validate_config(
    config: dict[str, Any],
    *,
    config_path: str | Path | None = None,
    attack: str | None = None,
    check_paths: bool = True,
    check_device: bool = True,
    require_reproducible: bool = False,
) -> dict[str, Any]:
    """Validate and canonicalize a flat experiment-list configuration.

    Relative paths in config values are resolved against the config file's
    directory. The returned object is a copy suitable for a run manifest.
    No attack module or pretrained model is constructed.
    """
    if not isinstance(config, dict):
        raise ConfigError("config root must be a JSON object")
    unknown_top = sorted(set(config) - TOP_LEVEL_FIELDS)
    if unknown_top:
        raise ConfigError(f"unknown top-level field(s): {', '.join(unknown_top)}")
    experiments = config.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ConfigError("config must include a non-empty 'experiments' array")
    if "continue_on_error" in config and not isinstance(config["continue_on_error"], bool):
        raise ConfigError("continue_on_error must be a boolean")

    config_file = Path(config_path).expanduser().resolve() if config_path else None
    base_dir = config_file.parent if config_file else Path.cwd()
    prepared_items = []
    names = set()
    safe_names = set()
    for item in experiments:
        if not isinstance(item, dict):
            raise ConfigError("each experiment must be a JSON object")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("each experiment must have a non-empty string name")
        if name in names:
            raise ConfigError(f"duplicate experiment name: {name}")
        names.add(name)
        safe_name = _safe_name(name)
        if safe_name in safe_names:
            raise ConfigError(f"experiment names map to the same output directory: {name}")
        safe_names.add(safe_name)

        if attack is None:
            item_attack = _detect_attack([item])
        else:
            item_attack = attack
        if item_attack not in {"patch-scramble", "patch-swap"}:
            raise ConfigError("attack must be patch-scramble or patch-swap")

        # The validator receives a base directory explicitly; temporarily
        # normalize path values against it before applying attack-specific checks.
        candidate = dict(item)
        for key in PATH_FIELDS & candidate.keys():
            if candidate[key] is not None:
                candidate[key] = _resolve_path(candidate[key], base_dir, key)
        if item_attack == "patch-scramble":
            if "data_root" not in candidate:
                candidate["data_root"] = str((base_dir / "../../data").resolve())
            normalized = _validate_scramble(candidate, check_paths=check_paths, check_device=check_device)
        else:
            normalized = _validate_swap(candidate, check_paths=check_paths, check_device=check_device)
        if require_reproducible and (normalized.get("device") is None or normalized.get("seed") is None):
            raise ConfigError(f"{name} requires explicit device and seed for a reproducible run")
        normalized["name"] = name
        if "enabled" in item:
            normalized["enabled"] = item["enabled"]
        prepared_items.append(normalized)

    detected = attack or _detect_attack(experiments)
    if "output_root" in config:
        output_root = _resolve_path(config["output_root"], base_dir, "output_root")
    else:
        output_root = None
    result = {"experiments": prepared_items}
    if output_root is not None:
        result["output_root"] = output_root
    if "continue_on_error" in config:
        result["continue_on_error"] = config["continue_on_error"]
    result["attack"] = detected
    return result


def load_config(path: str | Path, **validation_options: Any) -> tuple[Path, dict[str, Any]]:
    """Read one JSON config and return its canonical validated form."""
    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            source = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file does not exist: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {config_path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    return config_path, validate_config(source, config_path=config_path, **validation_options)


def _load_json_object(path: str | Path, label: str) -> dict[str, Any]:
    source_path = Path(path).expanduser().resolve()
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {label} {source_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"{label} must contain a JSON object: {source_path}")
    return payload


def _check_reference_manifest(
    path: str | Path,
    device: str | None = None,
    seed: int | None | object = _SEED_NOT_SUPPLIED,
) -> dict[str, Any]:
    from .baseline_capture import reference_preflight

    manifest = _load_json_object(path, "reference manifest")
    report = reference_preflight(manifest, device=device, raise_on_mismatch=False)
    expected_execution = manifest.get("execution", {})
    expected_seed = expected_execution.get("seed", manifest.get("seed"))
    if expected_seed is not None and seed is not _SEED_NOT_SUPPLIED and seed != expected_seed:
        report["mismatches"].append(
            f"seed: expected {expected_seed!r}, observed {seed!r}"
        )
        report["passed"] = False
    return report


def _parse_only(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {part.strip() for part in raw.split(",") if part.strip()}


def select_experiments(config: dict[str, Any], only: str | None = None) -> list[dict[str, Any]]:
    requested = _parse_only(only)
    all_items = config["experiments"]
    all_names = {item["name"] for item in all_items}
    unknown = sorted(requested - all_names)
    if unknown:
        raise ConfigError(f"unknown experiment name(s): {', '.join(unknown)}")
    selected = [
        item for item in all_items
        if item.get("enabled", True) and (not requested or item["name"] in requested)
    ]
    return selected


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_identity(path: Path) -> dict[str, Any]:
    path = path.resolve()
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    if path.is_dir():
        for root, directories, files in os.walk(path):
            directories.sort()
            files.sort()
            root_path = Path(root)
            for name in files:
                file_path = root_path / name
                relative = file_path.relative_to(path).as_posix()
                try:
                    size = file_path.stat().st_size
                except OSError:
                    continue
                digest.update(f"{relative}\0{size}\n".encode("utf-8"))
                file_count += 1
                total_bytes += size
    return {
        "path": str(path),
        "kind": "directory",
        "exists": path.is_dir(),
        "file_count": file_count,
        "bytes": total_bytes,
        "inventory_sha256": digest.hexdigest(),
    }


def _file_identity(path: Path, role: str) -> dict[str, Any]:
    path = path.resolve()
    identity: dict[str, Any] = {"role": role, "path": str(path), "kind": "file", "exists": path.is_file()}
    if path.is_file():
        identity["bytes"] = path.stat().st_size
        identity["sha256"] = _sha256_file(path)
    return identity


def _input_identities(attack: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    if config.get("case_manifest"):
        from .bitrate import load_case
        path = Path(config["case_manifest"])
        case = load_case(path)
        return [_file_identity(path, "case_manifest"),
                dict(_file_identity(Path(case["original"]["path"]), "selected_image"), order=0,
                     tensor_sha256=case["tensor_sha256"], patch_xywh=case["patch_xywh"])]
    if attack == "patch-swap":
        root = Path(config["data_root"]) / "train"
        return [
            _file_identity(root / config.get("base_name", "6_edit.png"), "base_image"),
            _file_identity(root / config.get("tgt_name", "6.png"), "target_image"),
        ]

    def selected_imagenette_paths() -> list[Path]:
        root = Path(config["data_root"]) / "imagenette2" / "train"
        samples = [
            path
            for class_dir in sorted(root.iterdir()) if class_dir.is_dir()
            for path in sorted(class_dir.iterdir()) if path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
        ]
        seed = config.get("seed")
        if seed is None:
            return []
        try:
            import torch
        except ImportError:
            return []
        # Reproduce DataLoader(RandomSampler) order after patch-scramble seeds
        # the process, including the iterator's two global RNG draws.
        torch.manual_seed(int(seed))
        torch.empty((), dtype=torch.int64).random_()
        sampler_seed = torch.empty((), dtype=torch.int64).random_().item()
        generator = torch.Generator()
        generator.manual_seed(sampler_seed)
        indices = torch.randperm(len(samples), generator=generator).tolist()
        count = int(config.get("batch_size", 1)) * int(config.get("num_batches", 1))
        return [samples[index] for index in indices[:count]]

    dataset_roots = {
        "celeba": "celeba",
        "imagenette": "imagenette2",
        "kodak": "kodak",
        "svhn": os.path.join("svhn_full", "train_extracted"),
    }
    dataset = config.get("dataset", "imagenette")
    if dataset == "imagenette":
        selected = selected_imagenette_paths()
        if selected:
            return [
                dict(_file_identity(path, "selected_image"), order=index)
                for index, path in enumerate(selected)
            ]
    relative_root = dataset_roots.get(dataset, "")
    return [_directory_identity(Path(config["data_root"]) / relative_root)]


def _git_identity(repo_root: Path) -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_text = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        status = status_text.splitlines()
        return {"revision": revision, "dirty": bool(status), "status": status}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"revision": None, "dirty": None, "status": [], "error": f"{type(exc).__name__}: {exc}"}


def _runtime_identity() -> dict[str, Any]:
    versions = {}
    for label, distribution in PACKAGE_DISTRIBUTIONS.items():
        try:
            versions[label] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[label] = None
    identity = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
        "precision": {
            "torch_default_dtype": "torch.float32",
            "model_dtype": "torch.float32",
            "autocast": False,
        },
        "model_mode": "train",
        "entropy_backend": "compressai.entropy_models",
    }
    try:
        import torch

        requested_threads = os.environ.get("NICSEC_TORCH_THREADS")
        requested_interop = os.environ.get("NICSEC_TORCH_INTEROP_THREADS")
        if requested_threads and torch.get_num_threads() != int(requested_threads):
            torch.set_num_threads(int(requested_threads))
        if requested_interop and torch.get_num_interop_threads() != int(requested_interop):
            torch.set_num_interop_threads(int(requested_interop))
        identity.update(
            {
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_runtime": torch.version.cuda,
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
                "cpu_threads": torch.get_num_threads(),
                "cpu_interop_threads": torch.get_num_interop_threads(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "precision": {
                    "torch_default_dtype": str(torch.get_default_dtype()),
                    "model_dtype": "torch.float32",
                    "autocast": False,
                },
            }
        )
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            identity["cuda"] = {
                "device": torch.cuda.get_device_name(device),
                "capability": list(torch.cuda.get_device_capability(device)),
                "cuda_runtime": torch.version.cuda,
                "index": device,
            }
    except (ImportError, RuntimeError):
        identity["cuda_available"] = False
        identity["cuda_runtime"] = None
    try:
        import compressai

        identity["entropy_coder"] = compressai.get_entropy_coder()
    except (ImportError, AttributeError):
        identity["entropy_coder"] = None
    try:
        identity["nvidia_driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        identity["nvidia_driver"] = None
    try:
        distributions = {}
        for distribution in metadata.distributions():
            name = distribution.metadata.get("Name")
            if name:
                distributions[name.lower().replace("_", "-")] = distribution.version
        identity["resolved_packages"] = dict(sorted(distributions.items()))
    except Exception:  # pragma: no cover - package metadata is optional diagnostics
        identity["resolved_packages"] = {}
    return identity


def _model_identity(config: dict[str, Any]) -> dict[str, Any]:
    identity = {
        "compressor": config.get("compressor", config.get("compressor_type")),
        "model_id": config.get("model_id"),
        "quality": config.get("quality", config.get("quality_factor")),
    }
    checkpoint_path = config.get("checkpoint_path")
    if checkpoint_path:
        identity["checkpoint"] = _file_identity(Path(checkpoint_path), "checkpoint")
    elif identity["compressor"] == "neural":
        identity["checkpoint"] = _pretrained_checkpoint_identity(config)
    else:
        identity["checkpoint"] = None
    return identity


def _pretrained_checkpoint_identity(config: dict[str, Any]) -> dict[str, Any]:
    architecture_names = {
        "my_bmshj2018_factorized_relu": "bmshj2018-factorized",
        "my_bmshj2018_factorized": "bmshj2018-factorized",
        "my_bmshj2018_hyperprior": "bmshj2018-hyperprior",
        "my_mbt2018": "mbt2018",
        "my_mbt2018_mean": "mbt2018-mean",
        "my_cheng2020_anchor": "cheng2020-anchor",
        "my_cheng2020_attn": "cheng2020-attn",
    }
    model_id = config.get("model_id")
    quality = config.get("quality", config.get("quality_factor"))
    identity: dict[str, Any] = {"source": "pretrained_loader", "exists": False}
    try:
        loader_module = importlib.import_module(".load_compression_models", package=__package__)
        import torch

        architecture = architecture_names[model_id]
        url = loader_module.model_urls[architecture]["mse"][quality]
        path = Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name
        identity.update(_file_identity(path, "pretrained_checkpoint"))
        identity["url"] = url
    except (ImportError, KeyError, TypeError, AttributeError, OSError) as exc:
        identity["error"] = f"{type(exc).__name__}: {exc}"
    return identity


def _provenance(
    *,
    repo_root: Path,
    attack: str,
    experiment_name: str | None,
    config_path: Path,
    config: dict[str, Any],
    output_dir: Path,
    command: list[str],
    started_at: str,
    ended_at: str | None = None,
) -> dict[str, Any]:
    git = _git_identity(repo_root)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "attack": attack,
        "experiment_name": experiment_name,
        "config": config,
        "config_path": str(config_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "seed": config.get("seed"),
        "device": config.get("device"),
        "git": git,
        "git_revision": git["revision"],
        "git_dirty": git["dirty"],
        "runtime": _runtime_identity(),
        "model": _model_identity(config),
        "inputs": _input_identities(attack, config),
        "timing": {"started_at": started_at, "ended_at": ended_at},
        "start_time": started_at,
        "end_time": ended_at,
        "command": command,
    }


def _batch_provenance(
    *,
    repo_root: Path,
    attack: str,
    config_path: Path,
    config: dict[str, Any],
    selected: list[dict[str, Any]],
    output_dir: Path,
    command: list[str],
    started_at: str,
    ended_at: str | None = None,
) -> dict[str, Any]:
    git = _git_identity(repo_root)
    inputs = []
    for item in selected:
        inputs.extend(_input_identities(attack, item))
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "attack": attack,
        "experiment_name": None,
        "config": config,
        "config_path": str(config_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "selected_experiments": [item["name"] for item in selected],
        "seed": sorted({item.get("seed") for item in selected}, key=lambda value: str(value)),
        "device": sorted({item.get("device") for item in selected}, key=lambda value: str(value)),
        "git": git,
        "git_revision": git["revision"],
        "git_dirty": git["dirty"],
        "runtime": _runtime_identity(),
        "models": [_model_identity(item) for item in selected],
        "inputs": inputs,
        "timing": {"started_at": started_at, "ended_at": ended_at},
        "start_time": started_at,
        "end_time": ended_at,
        "command": command,
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    return str(value)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default, allow_nan=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _stable_error(value: Any) -> dict[str, str] | None:
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        message = value.get("message") or str(value)
        return {"type": str(value.get("type", "AttackError")), "message": str(message)}
    return {"type": "AttackError", "message": str(value)}


def _result_metrics(result: dict[str, Any]) -> dict[str, float | int]:
    return {
        key: value
        for key, value in result.items()
        if ("mse" in key or "psnr" in key or "ssim" in key)
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    }


def _stable_result(
    result: dict[str, Any],
    *,
    attack: str,
    experiment_name: str,
    config: dict[str, Any],
    started_at: str,
    ended_at: str,
) -> dict[str, Any]:
    stable = dict(result)
    status = stable.get("status")
    if status not in TERMINAL_STATUSES:
        status = "failed"
        stable.setdefault("error", "attack did not return a terminal status")
    error = _stable_error(stable.get("error"))
    artifact_paths = {
        key: value
        for key, value in stable.items()
        if key.endswith("_path") and isinstance(value, str) and value
    }
    selection = {
        key: stable.get(key)
        for key in ("best_idx", "image_idx", "patch_idx")
        if key in stable
    }
    boxes = {
        label: config[key]
        for label, key in (("A", "boxA"), ("B", "boxB"))
        if key in config
    }
    if boxes:
        selection["boxes"] = boxes
    collision_found = bool(stable.get("collision_found", False))
    hamming_distance = stable.get("final_hamming")
    stable.update(
        {
            "schema_version": RESULT_SCHEMA_VERSION,
            "experiment_name": experiment_name,
            "attack": attack,
            "status": status,
            "error": error,
            "error_message": error["message"] if error else "",
            "started_at": started_at,
            "ended_at": ended_at,
            "start_time": started_at,
            "end_time": ended_at,
            "collision": {"found": collision_found, "hamming_distance": hamming_distance},
            "hamming": {"distance": hamming_distance, "collision": collision_found},
            "selection": selection,
            "metrics": _result_metrics(stable),
            "artifacts": artifact_paths,
        }
    )
    return stable


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, default=_json_default)
    return value


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = ["experiment_name", "status", "collision_found", "error"]
    extra = sorted({key for row in rows for key in row if key not in columns})
    columns.extend(extra)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(row.get(key, "")) for key in columns})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _run_config_for_experiment(
    item: dict[str, Any], attack: str, artifacts_dir: Path, legacy_output: bool
) -> dict[str, Any]:
    run_config = {key: value for key, value in item.items() if key not in CONTROL_FIELDS}
    run_config["output_dir"] = str(artifacts_dir)
    run_config["save_visualization"] = bool(item.get("save_visualization", False))
    run_config["legacy_output"] = legacy_output
    run_config["allow_download"] = False
    if attack == "patch-swap" and not run_config["save_visualization"]:
        run_config["viz_name"] = None
    return run_config


def run_command(args: argparse.Namespace) -> int:
    config_path, config = load_config(
        args.config,
        attack=args.attack,
        require_reproducible=args.require_reproducible or bool(args.reference_manifest),
    )
    selected = select_experiments(config, args.only)
    if not selected:
        raise ConfigError("no enabled experiments selected")
    reference_manifest = getattr(args, "reference_manifest", None)
    if reference_manifest:
        mismatches = []
        for item in selected:
            preflight = _check_reference_manifest(
                reference_manifest,
                item.get("device"),
                item.get("seed"),
            )
            if not preflight["passed"]:
                mismatches.extend(f"{item['name']}: {mismatch}" for mismatch in preflight["mismatches"])
        if mismatches:
            raise ConfigError("reference environment preflight failed: " + "; ".join(mismatches))
    if args.dry_run:
        print("Dry run: selected experiments")
        for item in selected:
            print(json.dumps(item, indent=2, sort_keys=True))
        return 0
    if args.output is None:
        raise ConfigError("--output is required unless --dry-run is used")
    output_dir = Path(args.output).expanduser().resolve()
    if output_dir.exists():
        raise ConfigError(f"output directory already exists; refusing to overwrite: {output_dir}")

    output_dir.mkdir(parents=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir()
    repo_root = Path(__file__).resolve().parents[1]
    command = list(sys.argv)
    batch_started_at = _utc_now()
    batch_manifest = _batch_provenance(
        repo_root=repo_root,
        attack=args.attack,
        config_path=config_path,
        config=config,
        selected=selected,
        output_dir=output_dir,
        command=command,
        started_at=batch_started_at,
    )
    _atomic_json(output_dir / "manifest.json", batch_manifest)

    rows = []
    failures = 0
    continue_on_error = bool(config.get("continue_on_error", True))
    if args.attack == "patch-scramble":
        from . import run_patch_scramble_experiments as runner
    else:
        from . import run_patch_swap_experiments as runner

    with (output_dir / "run.log").open("w", encoding="utf-8") as batch_log:
        for item in selected:
            name = item["name"]
            run_dir = runs_dir / _safe_name(name)
            artifacts_dir = run_dir / "artifacts"
            run_dir.mkdir()
            artifacts_dir.mkdir()
            run_started_at = _utc_now()
            run_config = _run_config_for_experiment(
                item,
                args.attack,
                artifacts_dir,
                args.legacy_output or bool(item.get("legacy_output", False)),
            )
            run_manifest = _provenance(
                repo_root=repo_root,
                attack=args.attack,
                experiment_name=name,
                config_path=config_path,
                config=run_config,
                output_dir=run_dir,
                command=command,
                started_at=run_started_at,
            )
            _atomic_json(run_dir / "manifest.json", run_manifest)
            batch_log.write(f"Running: {name}\n")
            batch_log.write(json.dumps(run_config, sort_keys=True, default=_json_default) + "\n")
            batch_log.flush()
            try:
                result, child_log = runner.run_experiment_subprocess(run_config)
            except Exception as exc:  # noqa: BLE001 - one experiment must not corrupt the batch
                result = {
                    "status": "failed",
                    "collision_found": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                child_log = traceback.format_exc()
            if not isinstance(result, dict):
                result = {
                    "status": "failed",
                    "collision_found": False,
                    "error": "experiment worker returned a non-object result",
                }
            (run_dir / "run.log").write_text(child_log, encoding="utf-8")
            run_ended_at = _utc_now()
            result = _stable_result(
                result,
                attack=args.attack,
                experiment_name=name,
                config=run_config,
                started_at=run_started_at,
                ended_at=run_ended_at,
            )
            _atomic_json(run_dir / "result.json", result)
            run_manifest["timing"]["ended_at"] = run_ended_at
            run_manifest["end_time"] = run_ended_at
            run_manifest["result_status"] = result["status"]
            _atomic_json(run_dir / "manifest.json", run_manifest)
            row = dict(run_config)
            row.update(result)
            rows.append(row)
            batch_log.write(f"Finished: {name} | status={result.get('status')}\n")
            if result.get("status") != "success":
                failures += 1
                if not continue_on_error:
                    break

    _write_summary(output_dir / "summary.csv", rows)
    batch_manifest["timing"]["ended_at"] = _utc_now()
    batch_manifest["end_time"] = batch_manifest["timing"]["ended_at"]
    batch_manifest["result_status"] = "failed" if failures else "success"
    _atomic_json(output_dir / "manifest.json", batch_manifest)
    print(f"Run finished: {output_dir}")
    return EXIT_RUN_FAILED if failures else 0


def _result_files(run_dir: Path) -> list[Path]:
    direct = run_dir / "result.json"
    if direct.is_file():
        return [direct]
    runs_dir = run_dir / "runs"
    if not runs_dir.is_dir():
        return []
    return sorted(path / "result.json" for path in runs_dir.iterdir() if (path / "result.json").is_file())


def _metric_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    values: dict[str, list[float]] = {}
    for result in results:
        metric_values = dict(result.get("metrics", {})) if isinstance(result.get("metrics"), dict) else {}
        metric_values.update({key: value for key, value in result.items() if key not in metric_values})
        for key, value in metric_values.items():
            if not ("mse" in key or "psnr" in key or "ssim" in key):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                values.setdefault(key, []).append(float(value))
    return {
        key: {
            "count": len(items),
            "min": min(items),
            "max": max(items),
            "mean": sum(items) / len(items),
        }
        for key, items in sorted(values.items())
        if items
    }


def _analysis_result(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    result = payload.get("result") if isinstance(payload.get("result"), dict) else payload
    return result if isinstance(result, dict) else None


def _comparison_settings(manifest: dict[str, Any]) -> dict[str, Any] | None:
    config = manifest.get("config")
    if not isinstance(config, dict):
        return None
    ignored = {
        "output_dir",
        "save_name",
        "viz_name",
        "visualize",
        "save_visualization",
        "legacy_output",
        "allow_download",
    }
    settings = {
        key: value
        for key, value in config.items()
        if key not in ignored and key != "name"
    }
    settings["attack"] = manifest.get("attack")
    return settings


def _result_artifacts(result: dict[str, Any]) -> set[str]:
    paths = {
        str(value)
        for key, value in result.items()
        if key.endswith("_path") and isinstance(value, str) and value
    }
    artifacts = result.get("artifacts")
    if isinstance(artifacts, dict):
        paths.update(str(value) for value in artifacts.values() if isinstance(value, str) and value)
    return paths


def analyze_command(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise ConfigError(f"run directory does not exist: {run_dir}")
    result_paths = _result_files(run_dir)
    records = []
    incomplete = []
    if not (run_dir / "result.json").is_file() and (run_dir / "runs").is_dir():
        incomplete.extend(
            str(path)
            for path in sorted((run_dir / "runs").iterdir())
            if path.is_dir() and not (path / "result.json").is_file()
        )
    for result_path in result_paths:
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"cannot read result {result_path}: {exc}") from exc
        result = _analysis_result(payload)
        if not isinstance(result, dict) or result.get("status") not in TERMINAL_STATUSES:
            incomplete.append(str(result_path))
            continue
        manifest = {}
        manifest_path = result_path.parent / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"cannot read manifest {manifest_path}: {exc}") from exc
            if not isinstance(manifest, dict):
                raise ConfigError(f"manifest is not a JSON object: {manifest_path}")
        records.append({"result": result, "manifest": manifest, "path": result_path})

    completed = [record["result"] for record in records]
    statuses = Counter(result.get("status") for result in completed)
    collisions = sum(1 for result in completed if result.get("collision_found") is True)
    groups: dict[str, dict[str, Any]] = {}
    missing_manifest = False
    for record in records:
        settings = _comparison_settings(record["manifest"])
        if settings is None:
            missing_manifest = True
            group_key = "unknown"
            settings = {"unknown": True}
        else:
            group_key = json.dumps(settings, sort_keys=True)
        group = groups.setdefault(group_key, {"settings": settings, "records": []})
        group["records"].append(record)

    comparison_valid = len(groups) <= 1 and not missing_manifest
    comparison_groups = []
    for index, group in enumerate(groups.values(), start=1):
        group_results = [record["result"] for record in group["records"]]
        group_collisions = sum(1 for result in group_results if result.get("collision_found") is True)
        comparison_groups.append(
            {
                "id": index,
                "count": len(group_results),
                "experiments": [result.get("experiment_name") for result in group_results],
                "settings": group["settings"],
                "collision_rate": group_collisions / len(group_results) if group_results else None,
                "metrics": _metric_summary(group_results),
            }
        )
    comparison_reason = "compatible settings"
    comparison_issues = []
    if len(groups) > 1:
        comparison_reason = "mixed attack, dataset, compressor, model, quality, or run settings"
        comparison_issues.append(comparison_reason)
    if missing_manifest:
        comparison_reason = "one or more completed results have no manifest"
        comparison_issues.append(comparison_reason)
    report = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "run_dir": str(run_dir),
        "run_count": len(completed),
        "status_counts": dict(sorted(statuses.items())),
        "collision_count": collisions,
        "collision_rate": collisions / len(completed) if completed and comparison_valid else None,
        "collision_rate_by_group": {
            str(group["id"]): group["collision_rate"] for group in comparison_groups
        },
        "metrics": _metric_summary(completed) if comparison_valid else {},
        "metric_distributions_by_group": {
            str(group["id"]): group["metrics"] for group in comparison_groups
        },
        "failed_or_skipped": [
            {"experiment_name": result.get("experiment_name"), "status": result.get("status"), "error": result.get("error")}
            for result in completed
            if result.get("status") in {"failed", "skipped"}
        ],
        "incomplete_results": incomplete,
        "comparison": {
            "valid": comparison_valid,
            "reason": comparison_reason,
            "issues": comparison_issues,
            "groups": comparison_groups,
        },
        "artifacts": sorted({path for result in completed for path in _result_artifacts(result)}),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def preflight_command(args: argparse.Namespace) -> int:
    report = _check_reference_manifest(args.manifest, args.device)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else EXIT_REFERENCE_MISMATCH


def compare_command(args: argparse.Namespace) -> int:
    from .baseline_capture import compare_run_directories, write_immutable_json

    report = compare_run_directories(args.reference, args.candidate)
    if args.report:
        write_immutable_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else EXIT_RUN_FAILED


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nicsec",
        description="Validate, run, and analyze nicsec patch-collision experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate a flat JSON experiment config offline")
    validate.add_argument("--config", required=True, help="experiment JSON file")
    validate.add_argument("--only", help="comma-separated experiment names")
    validate.add_argument("--require-reproducible", action="store_true", help="require explicit device and seed")
    validate.add_argument("--reference-manifest", help="require the live runtime to match a reference manifest")

    run = commands.add_parser("run", help="run an attack in an isolated output directory")
    run_commands = run.add_subparsers(dest="attack", required=True)
    for attack, help_text in (
        ("patch-scramble", "run patch-scramble experiments"),
        ("patch-swap", "run patch-swap experiments"),
    ):
        attack_parser = run_commands.add_parser(attack, help=help_text)
        attack_parser.add_argument("--config", required=True, help="experiment JSON file")
        attack_parser.add_argument("--output", help="new batch output directory")
        attack_parser.add_argument("--only", help="comma-separated experiment names")
        attack_parser.add_argument("--dry-run", action="store_true", help="show selected experiments without running")
        attack_parser.add_argument("--legacy-output", action="store_true", help="allow patch-swap to write its legacy source-image path")
        attack_parser.add_argument("--require-reproducible", action="store_true", help="require explicit device and seed")
        attack_parser.add_argument("--reference-manifest", help="require the live runtime to match a reference manifest")

    analyze = commands.add_parser("analyze", help="read completed result artifacts without rerunning attacks")
    analyze.add_argument("run_dir", help="batch or single-run directory")
    preflight = commands.add_parser("preflight", help="compare the live runtime with a reference manifest")
    preflight.add_argument("--manifest", required=True, help="reference manifest JSON")
    preflight.add_argument("--device", help="device to inspect, defaulting to the manifest device")
    compare = commands.add_parser("compare", help="compare saved reference and candidate results exactly")
    compare.add_argument("--reference", required=True, help="reference batch or run directory")
    compare.add_argument("--candidate", required=True, help="candidate batch or run directory")
    compare.add_argument("--report", help="new JSON report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            _, config = load_config(
                args.config,
                require_reproducible=args.require_reproducible or bool(args.reference_manifest),
            )
            selected = select_experiments(config, args.only)
            if args.reference_manifest:
                mismatches = []
                for item in selected:
                    preflight = _check_reference_manifest(
                        args.reference_manifest,
                        item.get("device"),
                        item.get("seed"),
                    )
                    if not preflight["passed"]:
                        mismatches.extend(f"{item['name']}: {mismatch}" for mismatch in preflight["mismatches"])
                if mismatches:
                    raise ConfigError("reference environment preflight failed: " + "; ".join(mismatches))
            print(f"Valid configuration: {len(selected)} enabled experiment(s); attack={config['attack']}")
            return 0
        if args.command == "run":
            return run_command(args)
        if args.command == "analyze":
            return analyze_command(args)
        if args.command == "preflight":
            return preflight_command(args)
        if args.command == "compare":
            return compare_command(args)
        parser.error(f"unknown command: {args.command}")
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_INVALID_CONFIG
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports unexpected failures separately
        print(f"Internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
