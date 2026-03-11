"""Simple serial runner for patch-scramble experiments."""
from __future__ import annotations

import argparse
import csv
import json
import re
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "patch_scramble_experiments.json"
DEFAULT_OUTPUT_ROOT = "results/patch_scramble"
DEFAULT_CONTINUE_ON_ERROR = True

SUMMARY_COLUMNS = [
    "session_id",
    "experiment_name",
    "status",
    "collision_found",
    "elapsed_sec",
    "dataset",
    "compressor_type",
    "model_id",
    "checkpoint_path",
    "quality_factor",
    "num_steps",
    "lr",
    "best_idx",
    "image_idx",
    "patch_idx",
    "patch_mse",
    "patch_ssim",
    "patch_psnr",
    "patch_lpips",
    "whole_image_mse",
    "whole_image_ssim",
    "whole_image_psnr",
    "whole_image_lpips",
    "mse_theory",
    "best_png_path",
    "error",
]

CONTROL_KEYS = {
    "name",
    "enabled",
    "save_visualization",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run patch-scramble experiments from a flat JSON config.")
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

def quality_factor_token(values: list[Any]) -> str:
    tokens = normalized_tokens(values)
    if not tokens:
        return "na"
    return "-".join(tokens)


def build_summary_filename(config_path: Path, experiments: list[dict[str, Any]]) -> str:
    run_cfgs = [exp["run_cfg"] for exp in experiments]
    config_token = sanitize_experiment_name(config_path.stem)
    dataset_token = unique_token([cfg.get("dataset") for cfg in run_cfgs])
    compressor_token = unique_token([cfg.get("compressor_type") for cfg in run_cfgs])
    model_token = unique_token([cfg.get("model_id") for cfg in run_cfgs])
    qf_token = quality_factor_token([cfg.get("quality_factor") for cfg in run_cfgs])
    return (
        f"summary_{config_token}_"
        f"ds-{dataset_token}_cmp-{compressor_token}_model-{model_token}_"
        f"qf-{qf_token}_n-{len(experiments)}.csv"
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

def build_summary_row(session_id: str, experiment_name: str, run_cfg: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    row = {col: "" for col in SUMMARY_COLUMNS}
    row["session_id"] = session_id
    row["experiment_name"] = experiment_name

    cfg_fields = ("dataset", "compressor_type", "model_id", "checkpoint_path", "quality_factor", "num_steps", "lr")
    result_fields = (
        "status",
        "collision_found",
        "elapsed_sec",
        "best_idx",
        "image_idx",
        "patch_idx",
        "patch_mse",
        "patch_ssim",
        "patch_psnr",
        "patch_lpips",
        "whole_image_mse",
        "whole_image_ssim",
        "whole_image_psnr",
        "whole_image_lpips",
        "mse_theory",
        "best_png_path",
        "error",
    )

    for key in cfg_fields:
        row[key] = run_cfg.get(key, "")
    for key in result_fields:
        row[key] = result.get(key, "")
    return row

def write_summary_csv(path: Path, rows: list[dict[str, Any]]):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

def main() -> int:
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

    from patch_scramble import run_patch_scramble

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

        run_cfg["save_visualization"] = exp["save_visualization"]
        run_cfg["visualize"] = bool(run_cfg.get("visualize", False))
        run_cfg["output_dir"] = str(artifacts_dir)

        log_path = run_dir / "run.log"
        print(f"Running: {name}")
        with log_path.open("w", encoding="utf-8") as log_fh, redirect_stdout(log_fh), redirect_stderr(log_fh):
            print(f"experiment: {name}")
            print(json.dumps(run_cfg, indent=2, sort_keys=True))
            result = run_patch_scramble(run_cfg)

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
