"""Small, offline helpers for freezing and recording attack baselines.

The helpers in this module deliberately do not import either attack module.
They are intended to wrap an already supplied callable without changing its
arguments, return value, or execution order.
"""

from __future__ import annotations

import copy
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


REFERENCE_COMMIT = "5a529660f8495d025dab11fd9bc25d754967012d"


class ReferencePreflightError(RuntimeError):
    """The current process cannot certify a canonical reference comparison."""

    def __init__(self, report: dict[str, Any]):
        self.report = report
        super().__init__("reference environment preflight failed: " + "; ".join(report["mismatches"]))


def sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(("git", *args), text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_metadata(repo: os.PathLike[str] | str = ".") -> dict[str, Any]:
    """Return revision and cleanliness information for *repo*."""
    root = str(Path(repo).resolve())
    status = _git("-C", root, "status", "--porcelain")
    return {
        "repo": root,
        "commit": _git("-C", root, "rev-parse", "HEAD"),
        "clean": status == "",
        "status": status.splitlines() if status else [],
        "reference_commit": REFERENCE_COMMIT,
    }


def _value_metadata(value: Any) -> Any:
    """Make values JSON-safe while retaining compact array provenance."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, Mapping):
        return {str(key): _value_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_value_metadata(item) for item in value]
    # NumPy and torch tensors expose these properties without requiring imports.
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tobytes") and hasattr(value, "shape"):
        raw = value.tobytes()
        return {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    return repr(value)


def serialize_trace(trace: Any) -> Any:
    """Return a deterministic, JSON-safe representation of an attack trace.

    Attack traces intentionally retain raw tensors in memory so callers can
    make exact comparisons. Persisted traces use the same tensor metadata as
    manifests and omit callback objects, which are execution-only state.
    """
    if isinstance(trace, Mapping):
        return {
            str(key): serialize_trace(item)
            for key, item in trace.items()
            if key != "callback" and not str(key).startswith("_")
        }
    if isinstance(trace, (list, tuple)):
        return [serialize_trace(item) for item in trace]
    return _value_metadata(trace)


def runtime_metadata(device: str | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": device,
        "cpu_count": os.cpu_count(),
        "precision": {
            "torch_default_dtype": "torch.float32",
            "model_dtype": "torch.float32",
            "autocast": False,
        },
    }
    for package in ("torch", "torchvision", "compressai"):
        try:
            metadata[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            metadata[package] = None
    try:
        import torch  # type: ignore

        requested_threads = os.environ.get("NICSEC_TORCH_THREADS")
        requested_interop = os.environ.get("NICSEC_TORCH_INTEROP_THREADS")
        if requested_threads:
            try:
                torch.set_num_threads(int(requested_threads))
            except RuntimeError:
                pass
        if requested_interop:
            try:
                torch.set_num_interop_threads(int(requested_interop))
            except RuntimeError:
                pass
        metadata["torch"] = torch.__version__
        metadata["cuda_available"] = bool(torch.cuda.is_available())
        metadata["cuda_runtime"] = torch.version.cuda
        metadata["torch_threads"] = torch.get_num_threads()
        metadata["torch_interop_threads"] = torch.get_num_interop_threads()
        metadata["cpu_threads"] = metadata["torch_threads"]
        metadata["cpu_interop_threads"] = metadata["torch_interop_threads"]
        metadata["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        metadata["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        metadata["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        metadata["precision"]["torch_default_dtype"] = str(torch.get_default_dtype())
        if torch.cuda.is_available() and device and str(device).startswith("cuda"):
            index = torch.device(device).index
            index = 0 if index is None else index
            metadata["cuda"] = {
                "device": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "cuda_runtime": torch.version.cuda,
                "index": index,
            }
    except (ImportError, RuntimeError):
        metadata["torch"] = None
    try:
        driver = subprocess.check_output(
            ("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    metadata["nvidia_driver"] = driver.splitlines()[0] if driver else None
    try:
        import compressai  # type: ignore

        metadata["entropy_backend"] = "compressai.entropy_models"
        metadata["entropy_coder"] = compressai.get_entropy_coder()
    except (ImportError, AttributeError):
        metadata["entropy_backend"] = None
        metadata["entropy_coder"] = None
    metadata["model_mode"] = "train"
    try:
        distributions = {}
        for distribution in importlib_metadata.distributions():
            name = distribution.metadata.get("Name")
            if name:
                distributions[name.lower().replace("_", "-")] = distribution.version
        metadata["resolved_packages"] = dict(sorted(distributions.items()))
    except Exception:  # pragma: no cover - package metadata is optional diagnostics
        metadata["resolved_packages"] = {}
    return metadata


def reference_preflight(
    manifest: Mapping[str, Any],
    *,
    device: str | None = None,
    raise_on_mismatch: bool = True,
) -> dict[str, Any]:
    """Compare the live runtime with the exact environment recorded in a manifest."""
    expected_runtime = manifest.get("runtime", {})
    expected_execution = manifest.get("execution", {})
    actual = runtime_metadata(device or expected_runtime.get("device"))
    mismatches: list[str] = []

    def compare(label: str, expected: Any, observed: Any) -> None:
        if expected is not None and expected != observed:
            mismatches.append(f"{label}: expected {expected!r}, observed {observed!r}")

    expected_python = expected_runtime.get("python")
    if expected_python:
        expected_version = ".".join(re.findall(r"\d+", str(expected_python))[:3])
        compare("python", expected_version, platform.python_version())
    for key in ("torch", "torchvision", "compressai", "nvidia_driver", "cuda_available", "cuda_runtime"):
        compare(key, expected_runtime.get(key), actual.get(key))
    for key in ("torch_threads", "torch_interop_threads", "deterministic_algorithms", "cudnn_benchmark", "cudnn_deterministic"):
        compare(key, expected_runtime.get(key), actual.get(key))
    expected_packages = expected_runtime.get("resolved_packages", {})
    actual_packages = actual.get("resolved_packages", {})
    for package, expected in expected_packages.items():
        compare(f"package.{package}", expected, actual_packages.get(package))
    expected_precision = expected_runtime.get("precision", {})
    actual_precision = actual.get("precision", {})
    for key, expected in expected_precision.items():
        compare(f"precision.{key}", expected, actual_precision.get(key))
    expected_cuda = expected_runtime.get("cuda", {})
    actual_cuda = actual.get("cuda", {})
    for key in ("device", "capability", "cuda_runtime"):
        compare(f"cuda.{key}", expected_cuda.get(key), actual_cuda.get(key))
    compare("model_mode", manifest.get("model_mode", expected_runtime.get("model_mode")), actual.get("model_mode"))
    compare(
        "entropy_backend",
        manifest.get("entropy_backend", expected_runtime.get("entropy_backend")),
        actual.get("entropy_backend"),
    )
    compare(
        "entropy_coder",
        manifest.get("entropy_coder", expected_runtime.get("entropy_coder")),
        actual.get("entropy_coder"),
    )
    expected_device = expected_execution.get("device", expected_runtime.get("device"))
    compare("device", expected_device, device or expected_runtime.get("device"))

    report = {
        "schema_version": 1,
        "passed": not mismatches,
        "mismatches": mismatches,
        "expected": {"runtime": expected_runtime, "execution": expected_execution},
        "observed": actual,
    }
    if mismatches and raise_on_mismatch:
        raise ReferencePreflightError(report)
    return report


def _comparison_value(value: Any, key: str = "") -> Any:
    """Normalize only run-local fields before an exact result comparison.

    Artifact paths are intentionally replaced with a marker.  Their contents
    are compared separately by :func:`compare_run_directories`, where the
    artifact role is stable even when the filename contains a timestamp.
    """
    if isinstance(value, Mapping):
        return {
            str(item_key): _comparison_value(item_value, str(item_key))
            for item_key, item_value in value.items()
            if item_key not in {"elapsed_sec", "started_at", "ended_at", "start_time", "end_time"}
        }
    if isinstance(value, (list, tuple)):
        return [_comparison_value(item, key) for item in value]
    if isinstance(value, str) and (key.endswith("_path") or key == "output_dir"):
        return "<run-local-path>"
    return value


def compare_results(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Compare protected result fields exactly and return every mismatch."""
    expected = _comparison_value(reference)
    observed = _comparison_value(candidate)
    mismatches: list[dict[str, Any]] = []

    def walk(left: Any, right: Any, path: str) -> None:
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            for key in sorted(set(left) | set(right)):
                if key not in left:
                    mismatches.append({"field": f"{path}.{key}".strip("."), "expected": None, "observed": right[key]})
                elif key not in right:
                    mismatches.append({"field": f"{path}.{key}".strip("."), "expected": left[key], "observed": None})
                else:
                    walk(left[key], right[key], f"{path}.{key}".strip("."))
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                mismatches.append({"field": path, "expected": left, "observed": right})
                return
            for index, (left_item, right_item) in enumerate(zip(left, right)):
                walk(left_item, right_item, f"{path}[{index}]")
            return
        if left != right:
            mismatches.append({"field": path, "expected": left, "observed": right})

    walk(expected, observed, "")
    return {
        "schema_version": 1,
        "passed": not mismatches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _result_path_map(run_dir: os.PathLike[str] | str) -> dict[str, Path]:
    root = Path(run_dir)
    direct = root / "result.json"
    if direct.is_file():
        return {root.name: direct}
    runs = root / "runs"
    if not runs.is_dir():
        return {}
    return {
        path.parent.name: path
        for path in sorted(runs.glob("*/result.json"))
    }


_CONFIG_NONALGORITHMIC_KEYS = {
    "allow_download",
    "config_path",
    "data_root",
    "legacy_output",
    "output_dir",
    "save_name",
    "save_visualization",
    "visualize",
    "viz_name",
}
_MANIFEST_NONPROTECTED_KEYS = {
    "command",
    "config_path",
    "end_time",
    "output_dir",
    "start_time",
    "timing",
    "git",
    "git_dirty",
    "git_revision",
}


def _stable_config(value: Any, key: str = "") -> Any:
    """Return the algorithmic part of a resolved run configuration."""
    if isinstance(value, Mapping):
        return {
            str(item_key): _stable_config(item_value, str(item_key))
            for item_key, item_value in value.items()
            if str(item_key) not in _CONFIG_NONALGORITHMIC_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_stable_config(item, key) for item in value]
    if isinstance(value, str) and key.endswith("_path"):
        return "<run-local-path>"
    return value


def _stable_identity(value: Any) -> Any:
    """Keep content identity while ignoring machine/run-local file paths."""
    if isinstance(value, Mapping):
        identity = {}
        for key, item in value.items():
            key = str(key)
            if key == "path":
                # Records with no digest are still useful provenance.  Keep a
                # relative name in that legacy case, while hashed records are
                # identified by their content and role.
                if not any(name in value for name in ("sha256", "inventory_sha256")):
                    identity[key] = Path(str(item)).name
                continue
            identity[key] = _stable_identity(item)
        return identity
    if isinstance(value, (list, tuple)):
        return [_stable_identity(item) for item in value]
    return value


def _stable_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Select manifest provenance that must agree for an exact comparison."""
    protected: dict[str, Any] = {}
    for key, value in manifest.items():
        key = str(key)
        if key in _MANIFEST_NONPROTECTED_KEYS:
            continue
        if key == "config":
            protected[key] = _stable_config(value)
        elif key in {"inputs", "checkpoints", "model", "models", "runtime", "execution"}:
            protected[key] = _stable_identity(value)
        else:
            protected[key] = _stable_identity(value)
    # A run manifest historically used top-level seed/device, while newer
    # manifests also retain them under execution.  Preserve both when present.
    return protected


def _load_sibling_manifest(result_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    path = result_path.with_name("manifest.json")
    if not path.is_file():
        return None, None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)
    if not isinstance(value, dict):
        return None, "manifest must contain a JSON object"
    return value, None


def _artifact_paths(result: Mapping[str, Any]) -> dict[str, str]:
    """Collect artifact paths keyed by their stable result field/role."""
    paths: dict[str, str] = {}
    artifacts = result.get("artifacts")
    if isinstance(artifacts, Mapping):
        paths.update({str(key): str(value) for key, value in artifacts.items() if isinstance(value, str) and value})
    for key, value in result.items():
        if key.endswith("_path") and isinstance(value, str) and value:
            paths.setdefault(str(key), value)
    return paths


def _artifact_identity(result_path: Path, artifact_path: str) -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.is_absolute():
        path = result_path.parent / path
    identity: dict[str, Any] = {"exists": path.is_file()}
    if path.is_file():
        try:
            identity["bytes"] = path.stat().st_size
            identity["sha256"] = sha256_file(path)
        except OSError as exc:
            identity["error"] = str(exc)
    return identity


def _declared_artifact_roles(manifest: Mapping[str, Any] | None) -> set[str]:
    """Return stable artifact roles explicitly required by a run manifest."""
    if manifest is None:
        return set()
    value = manifest.get("expected_artifacts")

    def collect(item: Any) -> set[str]:
        if isinstance(item, str):
            return {item} if item.endswith("_path") else set()
        if isinstance(item, Mapping):
            roles = {str(key) for key in item if str(key).endswith("_path")}
            for nested in item.values():
                roles.update(collect(nested))
            return roles
        if isinstance(item, (list, tuple, set)):
            roles = set()
            for nested in item:
                roles.update(collect(nested))
            return roles
        return set()

    return collect(value)


def _compare_artifacts(
    reference_path: Path,
    candidate_path: Path,
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    reference_manifest: Mapping[str, Any] | None,
    candidate_manifest: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    reference_artifacts = _artifact_paths(reference)
    candidate_artifacts = _artifact_paths(candidate)
    required = _declared_artifact_roles(reference_manifest) | _declared_artifact_roles(candidate_manifest)
    mismatches: list[dict[str, Any]] = []
    for role in sorted(set(reference_artifacts) | set(candidate_artifacts) | required):
        if role not in reference_artifacts or role not in candidate_artifacts:
            mismatches.append({
                "field": f"artifacts.{role}",
                "expected": {
                    "required": role in required,
                    "path_declared": role in reference_artifacts,
                },
                "observed": {
                    "required": role in required,
                    "path_declared": role in candidate_artifacts,
                },
            })
            continue
        expected = _artifact_identity(reference_path, reference_artifacts[role])
        observed = _artifact_identity(candidate_path, candidate_artifacts[role])
        if not expected.get("exists") or not observed.get("exists") or expected != observed:
            mismatches.append({
                "field": f"artifacts.{role}",
                "expected": expected,
                "observed": observed,
            })
    return mismatches


def compare_run_directories(
    reference_dir: os.PathLike[str] | str,
    candidate_dir: os.PathLike[str] | str,
) -> dict[str, Any]:
    """Compare two batch/single-run directories without executing an attack."""
    reference_paths = _result_path_map(reference_dir)
    candidate_paths = _result_path_map(candidate_dir)
    names = sorted(set(reference_paths) | set(candidate_paths))
    runs = []
    for name in names:
        if name not in reference_paths or name not in candidate_paths:
            runs.append({"experiment_name": name, "passed": False, "mismatches": [{
                "field": "result.json", "expected": name in reference_paths, "observed": name in candidate_paths
            }]})
            continue
        try:
            reference = json.loads(reference_paths[name].read_text(encoding="utf-8"))
            candidate = json.loads(candidate_paths[name].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            runs.append({"experiment_name": name, "passed": False, "mismatches": [{"field": "result.json", "error": str(exc)}]})
            continue
        comparison = compare_results(reference, candidate)
        mismatches = list(comparison["mismatches"])
        reference_manifest, reference_manifest_error = _load_sibling_manifest(reference_paths[name])
        candidate_manifest, candidate_manifest_error = _load_sibling_manifest(candidate_paths[name])
        if reference_manifest_error or candidate_manifest_error:
            mismatches.append({
                "field": "manifest.json",
                "expected": reference_manifest_error,
                "observed": candidate_manifest_error,
            })
        elif (reference_manifest is None) != (candidate_manifest is None):
            mismatches.append({
                "field": "manifest.json",
                "expected": reference_manifest is not None,
                "observed": candidate_manifest is not None,
            })
        elif reference_manifest is not None and candidate_manifest is not None:
            manifest_comparison = compare_results(
                _stable_manifest(reference_manifest),
                _stable_manifest(candidate_manifest),
            )
            mismatches.extend(
                {"field": f"manifest.{item['field']}", "expected": item.get("expected"), "observed": item.get("observed")}
                for item in manifest_comparison["mismatches"]
            )
        mismatches.extend(_compare_artifacts(
            reference_paths[name],
            candidate_paths[name],
            reference,
            candidate,
            reference_manifest,
            candidate_manifest,
        ))
        runs.append({
            "experiment_name": name,
            "schema_version": comparison["schema_version"],
            "passed": not mismatches,
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
        })
    return {
        "schema_version": 1,
        "reference_dir": str(Path(reference_dir).resolve()),
        "candidate_dir": str(Path(candidate_dir).resolve()),
        "run_count": len(runs),
        "passed": bool(runs) and all(run["passed"] for run in runs),
        "runs": runs,
    }


def build_manifest(
    config: Mapping[str, Any],
    *,
    repo: os.PathLike[str] | str = ".",
    inputs: Iterable[os.PathLike[str] | str] = (),
    checkpoints: Iterable[os.PathLike[str] | str] = (),
    seed: int | None = None,
    device: str | None = None,
    command: Iterable[str] | None = None,
) -> dict[str, Any]:
    def files(paths: Iterable[os.PathLike[str] | str]) -> list[dict[str, Any]]:
        records = []
        for item in paths:
            path = Path(item).resolve()
            record: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
            if path.is_file():
                record["sha256"] = sha256_file(path)
                record["bytes"] = path.stat().st_size
            records.append(record)
        return records

    return {
        "schema_version": 3,
        "reference": source_metadata(repo),
        "runtime": runtime_metadata(device),
        "execution": {"device": device, "seed": seed},
        "seed": seed,
        "config": _value_metadata(config),
        "inputs": files(inputs),
        "checkpoints": files(checkpoints),
        "command": list(command) if command is not None else None,
    }


def _load_manifest(path: os.PathLike[str] | str) -> dict[str, Any]:
    manifest_path = Path(path).expanduser().resolve()
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"manifest must contain a JSON object: {manifest_path}")
    return value


def _manifest_source(record: Mapping[str, Any], repo: Path, checkpoint_root: Path | None) -> Path:
    value = record.get("path")
    if not isinstance(value, str) or not value:
        raise ValueError("manifest file record has no relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"manifest paths must be repository-relative: {value}")
    source = repo / relative
    is_checkpoint = (
        record.get("role") == "checkpoint"
        or record.get("source") == "torch.hub cache"
        or value.startswith("torch.hub.checkpoints/")
    )
    if source.is_file() or not is_checkpoint:
        return source
    if checkpoint_root is not None:
        return checkpoint_root / relative.name
    if value.startswith("torch.hub.checkpoints/"):
        try:
            import torch  # type: ignore

            return Path(torch.hub.get_dir()) / "checkpoints" / relative.name
        except ImportError:
            pass
    return source


def verify_manifest_inputs(
    manifest: Mapping[str, Any],
    *,
    repo: os.PathLike[str] | str = ".",
    checkpoint_root: os.PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Verify every manifest input/checkpoint without downloading anything."""
    repo_path = Path(repo).expanduser().resolve()
    checkpoint_path = Path(checkpoint_root).expanduser().resolve() if checkpoint_root else None
    records = [*(manifest.get("inputs", []) or []), *(manifest.get("checkpoints", []) or [])]
    checked = []
    mismatches = []
    for record in records:
        if not isinstance(record, Mapping):
            mismatches.append({"record": record, "error": "file record is not an object"})
            continue
        try:
            source = _manifest_source(record, repo_path, checkpoint_path)
        except ValueError as exc:
            mismatches.append({"path": record.get("path"), "error": str(exc)})
            continue
        observed: dict[str, Any] = {
            "path": str(record.get("path", "")),
            "source": str(source),
            "exists": source.is_file(),
        }
        if source.is_file():
            observed["bytes"] = source.stat().st_size
            observed["sha256"] = sha256_file(source)
        checked.append(observed)
        for key in ("exists", "bytes", "sha256"):
            if key in record and record[key] != observed.get(key):
                mismatches.append(
                    {
                        "path": record.get("path"),
                        "field": key,
                        "expected": record[key],
                        "observed": observed.get(key),
                    }
                )
    return {
        "schema_version": 1,
        "passed": not mismatches,
        "checked": checked,
        "mismatches": mismatches,
    }


def prepare_manifest_inputs(
    manifest_path: os.PathLike[str] | str,
    output: os.PathLike[str] | str,
    *,
    repo: os.PathLike[str] | str = ".",
    checkpoint_root: os.PathLike[str] | str | None = None,
) -> dict[str, Any]:
    """Copy checked manifest files to a new relative-path fixture root.

    Existing destination files are accepted only when their bytes already
    match the manifest. No download, replacement, or source mutation occurs.
    """
    manifest = _load_manifest(manifest_path)
    verification = verify_manifest_inputs(manifest, repo=repo, checkpoint_root=checkpoint_root)
    if not verification["passed"]:
        raise ValueError("manifest verification failed; refusing to prepare inputs")
    repo_path = Path(repo).expanduser().resolve()
    checkpoint_path = Path(checkpoint_root).expanduser().resolve() if checkpoint_root else None
    output_path = Path(output).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    copied = []
    records = [*(manifest.get("inputs", []) or []), *(manifest.get("checkpoints", []) or [])]
    for record in records:
        if not isinstance(record, Mapping):
            continue
        relative = Path(str(record["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"manifest paths must be repository-relative: {relative}")
        source = _manifest_source(record, repo_path, checkpoint_path)
        destination = output_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if not destination.is_file() or sha256_file(destination) != record.get("sha256"):
                raise FileExistsError(f"prepared file exists with different bytes: {destination}")
            action = "existing"
        else:
            shutil.copy2(source, destination)
            action = "copied"
        copied.append({"path": str(relative), "destination": str(destination), "action": action})
    report = {
        "schema_version": 1,
        "manifest": str(Path(manifest_path).expanduser().resolve()),
        "output": str(output_path),
        "passed": True,
        "files": copied,
    }
    write_immutable_json(output_path / "preparation.json", report)
    return report


def write_immutable_json(path: os.PathLike[str] | str, value: Any) -> Path:
    """Atomically write JSON, refusing to replace an existing baseline."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"immutable baseline already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return destination


def capture_attack(
    attack: Callable[..., Any],
    *args: Any,
    trace: Any = None,
    result_path: os.PathLike[str] | str | None = None,
    **kwargs: Any,
) -> Any:
    """Run *attack* once and optionally persist its observable result/trace."""
    result = attack(*args, **kwargs)
    if result_path is not None:
        payload = {"schema_version": 1, "result": _value_metadata(result)}
        if trace is not None:
            payload["trace"] = serialize_trace(trace() if callable(trace) else trace)
        write_immutable_json(result_path, payload)
    return result


def enabled_experiments(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [copy.deepcopy(item) for item in config.get("experiments", []) if item.get("enabled", True)]


def prepare_seeded_config(
    source: os.PathLike[str] | str,
    destination: os.PathLike[str] | str,
    *,
    seed: int,
    output_root: str | None = None,
    device: str | None = None,
) -> Path:
    """Create a frozen, seeded copy of an existing experiment matrix."""
    source_path, destination_path = Path(source), Path(destination)
    config = json.loads(source_path.read_text(encoding="utf-8"))
    for experiment in config.get("experiments", []):
        experiment["seed"] = seed
        if device is not None:
            experiment["device"] = device
    if output_root is not None:
        config["output_root"] = output_root
    return write_immutable_json(destination_path, config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or prepare offline nicsec baseline inputs")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="verify manifest file hashes without downloading")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--repo", default=".")
    verify.add_argument("--checkpoint-root")
    prepare = commands.add_parser("prepare", help="copy verified files under a new relative-path root")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--repo", default=".")
    prepare.add_argument("--checkpoint-root")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            report = verify_manifest_inputs(
                _load_manifest(args.manifest),
                repo=args.repo,
                checkpoint_root=args.checkpoint_root,
            )
        else:
            report = prepare_manifest_inputs(
                args.manifest,
                args.output,
                repo=args.repo,
                checkpoint_root=args.checkpoint_root,
            )
    except (FileExistsError, OSError, ValueError) as exc:
        print(f"Input preparation error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
