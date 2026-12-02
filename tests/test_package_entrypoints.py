import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def run_python(tmp_path, *args):
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = str(tmp_path / "matplotlib")
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )


def test_attack_modules_import_from_repository_root(tmp_path):
    completed = run_python(
        tmp_path,
        "-c",
        (
            "import nicsec.patch_scramble as scramble; "
            "import nicsec.patch_swap as swap; "
            "assert callable(scramble.run_patch_scramble); "
            "assert callable(swap.run_patch_swap); "
            "print('import-ok')"
        ),
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.rstrip().endswith("import-ok")


@pytest.mark.parametrize(
    ("module_command", "script_command"),
    (
        ("nicsec.run_patch_scramble_experiments", "nicsec/run_patch_scramble_experiments.py"),
        ("nicsec.run_patch_swap_experiments", "nicsec/run_patch_swap_experiments.py"),
    ),
)
def test_runner_dry_runs_support_module_and_legacy_script_commands(tmp_path, module_command, script_command):
    for command in (("-m", module_command, "--dry-run"), (script_command, "--dry-run")):
        completed = run_python(tmp_path, *command)
        assert completed.returncode == 0, completed.stderr
        assert "Dry run: selected experiments" in completed.stdout
