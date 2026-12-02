import argparse
import csv
import json
from pathlib import Path

import pytest

from nicsec import run_patch_scramble_experiments as scramble_runner
from nicsec import run_patch_swap_experiments as swap_runner


RUNNERS = (scramble_runner, swap_runner)


@pytest.mark.parametrize("runner", RUNNERS)
def test_selection_preserves_run_config_and_rejects_invalid_names(runner):
    config = {
        "experiments": [
            {"name": "keep / this", "dataset": "kodak", "enabled": True, "save_visualization": True},
            {"name": "disabled", "enabled": False},
        ]
    }

    selected = runner.load_experiments(config, {"keep / this"})

    assert selected == [
        {
            "name": "keep / this",
            "safe_name": "keep_this",
            "save_visualization": True,
            "run_cfg": {"dataset": "kodak"},
        }
    ]
    assert runner.parse_only_names(" keep / this, second, keep / this ") == {"keep / this", "second"}
    with pytest.raises(ValueError, match="Unknown experiment names"):
        runner.load_experiments(config, {"missing"})
    with pytest.raises(ValueError, match="Duplicate experiment name"):
        runner.load_experiments({"experiments": [{"name": "same"}, {"name": "same"}]}, set())


@pytest.mark.parametrize("runner", RUNNERS)
def test_summary_naming_and_csv_columns_are_stable(tmp_path, runner):
    experiments = [
        {"run_cfg": {"compressor": "jpeg", "model_id": "model/a", "quality": 6}},
        {"run_cfg": {"compressor": "jpeg", "model_id": "model/a", "quality": 1}},
    ]
    if runner is scramble_runner:
        for experiment in experiments:
            experiment["run_cfg"]["dataset"] = "kodak"
            experiment["run_cfg"]["compressor_type"] = experiment["run_cfg"].pop("compressor")
            experiment["run_cfg"]["quality_factor"] = experiment["run_cfg"].pop("quality")

    filename = runner.build_summary_filename(Path("configs/run file.json"), experiments)
    assert filename.endswith("_n-2.csv")
    assert "model-model_a" in filename

    output_path = tmp_path / "summary.csv"
    runner.write_summary_csv(output_path, [runner.build_summary_row("session", "run", {}, {"status": "success"})])
    with output_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert reader.fieldnames == runner.SUMMARY_COLUMNS
    assert rows == [{column: ("session" if column == "session_id" else "run" if column == "experiment_name" else "success" if column == "status" else "") for column in runner.SUMMARY_COLUMNS}]

    assert runner.next_available_path(output_path) == tmp_path / "summary_1.csv"
    (tmp_path / "summary_1.csv").touch()
    assert runner.next_available_path(output_path) == tmp_path / "summary_2.csv"


@pytest.mark.parametrize("runner", RUNNERS)
def test_dry_run_does_not_import_or_execute_attack(tmp_path, monkeypatch, capsys, runner):
    config_path = tmp_path / "experiments.json"
    config_path.write_text(json.dumps({"experiments": [{"name": "dry", "dataset": "kodak"}]}), encoding="utf-8")
    monkeypatch.setattr(runner, "parse_args", lambda: argparse.Namespace(config=str(config_path), only=None, dry_run=True))

    assert runner.main() == 0
    assert '"name": "dry"' in capsys.readouterr().out


@pytest.mark.parametrize(
    ("runner", "attack_module_name", "run_cfg"),
    (
        (scramble_runner, "patch_scramble", {"dataset": "kodak"}),
        (swap_runner, "patch_swap", {"data_root": "data/docvqa", "boxA": [1, 2, 3, 4], "boxB": [5, 6, 7, 8]}),
    ),
)
@pytest.mark.parametrize(("continue_on_error", "expected_calls"), ((False, 1), (True, 2)))
def test_continue_on_error_controls_failed_run_handling(
    tmp_path, monkeypatch, runner, attack_module_name, run_cfg, continue_on_error, expected_calls
):
    config_path = tmp_path / "experiments.json"
    output_root = tmp_path / "results"
    config_path.write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "continue_on_error": continue_on_error,
                "experiments": [
                    {"name": "first", **run_cfg},
                    {"name": "second", **run_cfg},
                ],
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def failed_run(config):
        calls.append(config)
        return {"status": "failed", "collision_found": False, "error": "expected failure"}, "expected failure\n"

    monkeypatch.setattr(runner, "run_experiment_subprocess", failed_run)
    monkeypatch.setattr(runner, "parse_args", lambda: argparse.Namespace(config=str(config_path), only=None, dry_run=False))

    assert runner.main() == 0
    assert len(calls) == expected_calls
    summary_path = next(output_root.rglob("summary_*.csv"))
    with summary_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == expected_calls
    assert rows[0]["experiment_name"] == "first"
    assert rows[0]["status"] == "failed"
