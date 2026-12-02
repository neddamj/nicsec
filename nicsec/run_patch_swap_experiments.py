"""Simple serial runner for patch-swap experiments."""
from __future__ import annotations

import argparse
import csv
import io
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "patch_swap_experiments.json"
DEFAULT_OUTPUT_ROOT = "results/patch_swap"
DEFAULT_CONTINUE_ON_ERROR = True

SUMMARY_COLUMNS = [
    "session_id",
    "experiment_name",
    "status",
    "collision_found",
    "elapsed_sec",
    "data_root",
    "compressor",
    "model_id",
    "quality",
    "num_steps",
    "lr",
    "base_name",
    "tgt_name",
    "save_name",
    "boxA",
    "boxB",
    "final_hamming",
    "stop_step",
    "patch_mse_adv_tgt",
    "patch_ssim_adv_tgt",
    "patch_psnr_adv_tgt",
    "whole_mse_adv_tgt",
    "whole_ssim_adv_tgt",
    "whole_psnr_adv_tgt",
    "patch_mse_adv_base",
    "patch_ssim_adv_base",
    "patch_psnr_adv_base",
    "whole_mse_adv_base",
    "whole_ssim_adv_base",
    "whole_psnr_adv_base",
    "saved_image_path",
    "viz_path",
    "error",
]

CONTROL_KEYS = {
    "name",
    "enabled",
    "save_visualization",
}

WORKER_FLAG = "--_run-experiment-worker"
RESULT_PREFIX = "__NICSEC_EXPERIMENT_RESULT__"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _worker_main() -> int:
    """Execute one attack in the child process and emit one machine-readable line."""
    payload = json.load(sys.stdin)
    output = io.StringIO()
    try:
        import torch

        if os.environ.get("NICSEC_TORCH_THREADS"):
            torch.set_num_threads(int(os.environ["NICSEC_TORCH_THREADS"]))
        if os.environ.get("NICSEC_TORCH_INTEROP_THREADS"):
            torch.set_num_interop_threads(int(os.environ["NICSEC_TORCH_INTEROP_THREADS"]))
        attack_module_name = payload.pop("__runner_attack_module", None)
        if attack_module_name:
            attack_module = importlib.import_module(attack_module_name)
            run_patch_swap = attack_module.run_patch_swap
        elif __package__:
            from .patch_swap import run_patch_swap
        else:
            from patch_swap import run_patch_swap
        trace = {}
        with redirect_stdout(output), redirect_stderr(output):
            if "trace" in inspect.signature(run_patch_swap).parameters:
                result = run_patch_swap(payload, trace=trace)
                if __package__:
                    from .baseline_capture import serialize_trace
                else:
                    from baseline_capture import serialize_trace
                result = dict(result)
                result["observation"] = serialize_trace(trace)
            else:
                result = run_patch_swap(payload)
        if not isinstance(result, dict):
            raise TypeError("attack callable must return a result dictionary")
    except BaseException as exc:  # noqa: BLE001 - the parent must record every child failure
        traceback.print_exc(file=output)
        result = {
            "status": "failed",
            "collision_found": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    output.write(f"worker_pid={os.getpid()}\n")
    if output.tell():
        sys.stderr.write(output.getvalue())
    print(RESULT_PREFIX + json.dumps(_json_safe(result), sort_keys=True))
    return 0


def run_experiment_subprocess(
    run_cfg: dict[str, Any], *, attack_module: str | None = None
) -> tuple[dict[str, Any], str]:
    """Run one experiment in a fresh interpreter and return its result and log text."""
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    command = [sys.executable, "-m", "nicsec.run_patch_swap_experiments", WORKER_FLAG]
    payload = dict(run_cfg)
    if attack_module is not None:
        payload["__runner_attack_module"] = attack_module
    try:
        completed = subprocess.run(
            command,
            cwd=Path.cwd(),
            env=env,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - subprocess setup failures are failed runs
        return {
            "status": "failed",
            "collision_found": False,
            "error": f"{type(exc).__name__}: {exc}",
        }, ""

    marker = None
    child_log_lines = []
    for line in completed.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            marker = line[len(RESULT_PREFIX):]
        else:
            child_log_lines.append(line)
    log_text = "\n".join(child_log_lines + completed.stderr.splitlines())
    if completed.stdout or completed.stderr:
        log_text += "\n"
    if marker is None:
        result = {
            "status": "failed",
            "collision_found": False,
            "error": f"worker exited with status {completed.returncode}",
        }
        return result, log_text
    try:
        result = json.loads(marker)
    except json.JSONDecodeError as exc:
        result = {
            "status": "failed",
            "collision_found": False,
            "error": f"invalid worker result: {exc}",
        }
    if not isinstance(result, dict):
        result = {
            "status": "failed",
            "collision_found": False,
            "error": "worker result was not a JSON object",
        }
    if completed.returncode != 0 and result.get("status") == "success":
        result = dict(result)
        result["status"] = "failed"
        result["error"] = f"worker exited with status {completed.returncode}"
    return result, log_text

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run patch-swap experiments from a flat JSON config.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to experiment config JSON.")
    parser.add_argument("--only", default=None, help="Comma-separated experiment names to run.")
    parser.add_argument("--dry-run", action="store_true", help="Print selected experiments without executing.")
    return parser.parse_args()

def parse_only_names(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {name.strip() for name in raw.split(",") if name.strip()}

def sanitize_experiment_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return safe or "experiment"

def normalized_tokens(values: list[Any]) -> list[str]:
    return sorted({sanitize_experiment_name(str(v)) for v in values if v not in (None, "")})

def unique_token(values: list[Any], default: str = "na") -> str:
    tokens = normalized_tokens(values)
    if not tokens:
        return default
    if len(tokens) == 1:
        return tokens[0]
    return f"mixed{len(tokens)}"

def quality_token(values: list[Any]) -> str:
    tokens = normalized_tokens(values)
    if not tokens:
        return "na"
    return "-".join(tokens)

def build_summary_filename(config_path: Path, experiments: list[dict[str, Any]]) -> str:
    run_cfgs = [exp["run_cfg"] for exp in experiments]
    config_token = sanitize_experiment_name(config_path.stem)
    compressor_token = unique_token([cfg.get("compressor") for cfg in run_cfgs])
    model_token = unique_token([cfg.get("model_id") for cfg in run_cfgs])
    quality = quality_token([cfg.get("quality") for cfg in run_cfgs])
    return (
        f"summary_{config_token}_"
        f"cmp-{compressor_token}_model-{model_token}_q-{quality}_n-{len(experiments)}.csv"
    )

def next_available_path(path: Path) -> Path:
    if not path.exists():
        return path

    idx = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{idx}{path.suffix}")
        if not candidate.exists():
            return candidate
        idx += 1

def load_json_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Config root must be a JSON object.")
    base_dir = path.resolve().parent
    for experiment in data.get("experiments", []):
        if isinstance(experiment, dict) and isinstance(experiment.get("data_root"), str):
            value = Path(experiment["data_root"])
            if not value.is_absolute():
                resolved = str((base_dir / value).resolve())
                experiment["data_root"] = resolved + (os.sep if experiment["data_root"].endswith(os.sep) else "")
    return data

def load_experiments(config_data: dict[str, Any], only_names: set[str]) -> list[dict[str, Any]]:
    experiments = config_data.get("experiments")
    if not isinstance(experiments, list):
        raise ValueError("Config must include 'experiments' as a JSON array.")

    seen_names: set[str] = set()
    selected: list[dict[str, Any]] = []

    for item in experiments:
        if not isinstance(item, dict):
            raise ValueError("Each experiment entry must be a JSON object.")

        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each experiment must have a non-empty string 'name'.")
        if name in seen_names:
            raise ValueError(f"Duplicate experiment name: {name}")
        seen_names.add(name)

        if not item.get("enabled", True):
            continue
        if only_names and name not in only_names:
            continue

        save_visualization = bool(item.get("save_visualization", False))
        run_cfg = {k: v for k, v in item.items() if k not in CONTROL_KEYS}

        selected.append(
            {
                "name": name,
                "safe_name": sanitize_experiment_name(name),
                "save_visualization": save_visualization,
                "run_cfg": run_cfg,
            }
        )

    unknown = sorted(name for name in only_names if name not in seen_names)
    if unknown:
        raise ValueError(f"Unknown experiment names in --only: {', '.join(unknown)}")

    return selected

def build_summary_row(
    session_id: str,
    experiment_name: str,
    run_cfg: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    row = {col: "" for col in SUMMARY_COLUMNS}
    row["session_id"] = session_id
    row["experiment_name"] = experiment_name

    cfg_fields = (
        "data_root",
        "compressor",
        "model_id",
        "quality",
        "num_steps",
        "lr",
        "base_name",
        "tgt_name",
        "save_name",
    )
    result_fields = (
        "status",
        "collision_found",
        "elapsed_sec",
        "final_hamming",
        "stop_step",
        "patch_mse_adv_tgt",
        "patch_ssim_adv_tgt",
        "patch_psnr_adv_tgt",
        "whole_mse_adv_tgt",
        "whole_ssim_adv_tgt",
        "whole_psnr_adv_tgt",
        "patch_mse_adv_base",
        "patch_ssim_adv_base",
        "patch_psnr_adv_base",
        "whole_mse_adv_base",
        "whole_ssim_adv_base",
        "whole_psnr_adv_base",
        "saved_image_path",
        "viz_path",
        "error",
    )

    for key in cfg_fields:
        row[key] = run_cfg.get(key, "")

    box_a = run_cfg.get("boxA")
    box_b = run_cfg.get("boxB")
    row["boxA"] = json.dumps(box_a) if box_a is not None else ""
    row["boxB"] = json.dumps(box_b) if box_b is not None else ""

    for key in result_fields:
        row[key] = result.get(key, "")
    return row

def write_summary_csv(path: Path, rows: list[dict[str, Any]]):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == WORKER_FLAG:
        return _worker_main()
    args = parse_args()
    config_path = Path(args.config)
    config_data = load_json_config(config_path)
    only_names = parse_only_names(args.only)

    experiments = load_experiments(config_data, only_names)
    if not experiments:
        print("No experiments selected.")
        return 0

    if args.dry_run:
        print("Dry run: selected experiments")
        for exp in experiments:
            preview = {
                "name": exp["name"],
                "save_visualization": exp["save_visualization"],
                "run_cfg": exp["run_cfg"],
            }
            print(json.dumps(preview, indent=2, sort_keys=True))
        return 0

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(config_data.get("output_root", DEFAULT_OUTPUT_ROOT))
    continue_on_error = bool(config_data.get("continue_on_error", DEFAULT_CONTINUE_ON_ERROR))

    session_dir = output_root / session_id
    runs_dir = session_dir / "runs"
    session_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []

    for exp in experiments:
        name = exp["name"]
        run_cfg = dict(exp["run_cfg"])

        run_dir = runs_dir / exp["safe_name"]
        artifacts_dir = run_dir / "artifacts"
        run_dir.mkdir(parents=True, exist_ok=True)
        if exp["save_visualization"]:
            artifacts_dir.mkdir(parents=True, exist_ok=True)

        if exp["save_visualization"]:
            run_cfg["output_dir"] = str(artifacts_dir)
        else:
            run_cfg["viz_name"] = None

        log_path = run_dir / "run.log"
        print(f"Running: {name}")
        with log_path.open("w", encoding="utf-8") as log_fh, redirect_stdout(log_fh), redirect_stderr(log_fh):
            print(f"experiment: {name}")
            print(json.dumps(run_cfg, indent=2, sort_keys=True))
            result, child_log = run_experiment_subprocess(run_cfg)
            if child_log:
                log_fh.write(child_log)

        summary_rows.append(build_summary_row(session_id, name, run_cfg, result))
        print(
            f"Finished: {name} | status={result.get('status')} "
            f"collision_found={result.get('collision_found')} elapsed_sec={result.get('elapsed_sec')}"
        )

        if result.get("status") != "success" and not continue_on_error:
            print("Stopping early because continue_on_error=false")
            break

    summary_filename = build_summary_filename(config_path, experiments)
    summary_path = next_available_path(session_dir / summary_filename)
    write_summary_csv(summary_path, summary_rows)

    print(f"Session finished: {session_dir}")
    print(f"Summary saved: {summary_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
