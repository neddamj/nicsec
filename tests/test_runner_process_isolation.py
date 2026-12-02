import csv
import json

from nicsec import run_patch_swap_experiments as swap_runner


def test_raised_child_exception_is_logged_and_continue_on_error_is_honored(tmp_path, monkeypatch):
    config_path = tmp_path / "experiments.json"
    output_root = tmp_path / "results"
    config_path.write_text(
        json.dumps(
            {
                "output_root": str(output_root),
                "continue_on_error": True,
                "experiments": [
                    {"name": "first", "data_root": str(tmp_path / "missing-a")},
                    {"name": "second", "data_root": str(tmp_path / "missing-b")},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        swap_runner,
        "parse_args",
        lambda: type("Args", (), {"config": str(config_path), "only": None, "dry_run": False})(),
    )

    assert swap_runner.main() == 0
    session_dir = next(output_root.iterdir())
    with (session_dir / "summary_experiments_cmp-na_model-na_q-na_n-2.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        rows = list(csv.DictReader(fh))
    assert [row["status"] for row in rows] == ["failed", "failed"]
    assert all(row["error"] for row in rows)
    for name in ("first", "second"):
        log = (session_dir / "runs" / name / "run.log").read_text(encoding="utf-8")
        assert "FileNotFoundError" in log


def test_each_experiment_gets_a_fresh_worker_process(tmp_path, monkeypatch):
    (tmp_path / "isolated_attack.py").write_text(
        "runs = 0\n"
        "import os\n"
        "def run_patch_swap(config):\n"
        "    global runs\n"
        "    runs += 1\n"
        "    return {'status': 'success', 'collision_found': False, 'run_count': runs, 'pid': os.getpid()}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    results = [
        swap_runner.run_experiment_subprocess({}, attack_module="isolated_attack")[0]
        for _ in range(2)
    ]
    assert [result["run_count"] for result in results] == [1, 1]
    assert results[0]["pid"] != results[1]["pid"]
