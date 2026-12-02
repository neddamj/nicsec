import json
import os
import subprocess
import sys
import time

import pytest

from tools import run_jpeg_cpu_study as cpu


def test_missing_jpeg_results_remain_unobserved(tmp_path):
    study = {"cases": [{"id": "case"}], "experiments": [{
        "experiment_name": "case_q1", "case_id": "case", "attack": "patch-scramble",
        "dataset": "celeba", "group": "jpeg_celeba", "level": "low", "selection": {"qf": 1}}]}
    row = cpu.collect(study, tmp_path, {})[0]
    assert row["status"] == "incomplete"
    assert row["full_payload_collision"] is None
    assert row["original_bpp"] is None


def test_cpu_supervisor_hides_cuda_and_limits_threads(tmp_path, monkeypatch):
    plan = tmp_path / "study.json"
    plan.write_text(json.dumps({"deadline_unix": time.time() + 60, "workers": 4, "thresholds": {}}))
    class Process:
        pid = 123456
        def wait(self, timeout=None):
            return 0
        def poll(self):
            return 0
    captured = {}
    def launch(args, **kwargs):
        captured.update(kwargs)
        return Process()
    monkeypatch.setattr(cpu.subprocess, "Popen", launch)
    monkeypatch.setattr(cpu, "collect", lambda *args: [])
    monkeypatch.setattr(cpu, "report", lambda *args: None)
    assert cpu.run(plan, tmp_path) == 0
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert captured["env"]["NICSEC_TORCH_THREADS"] == "1"
    assert captured["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert captured["start_new_session"] is True


def test_cpu_supervisor_refuses_expired_plan(tmp_path, monkeypatch):
    plan = tmp_path / "study.json"
    plan.write_text(json.dumps({"deadline_unix": time.time() - 1}))
    def unexpected(*args, **kwargs):
        pytest.fail("an expired study must not start workers")
    monkeypatch.setattr(cpu.subprocess, "Popen", unexpected)
    with pytest.raises(ValueError, match="deadline has already passed"):
        cpu.run(plan, tmp_path)


def test_cpu_thread_setup_and_runtime_recording_can_repeat():
    # A fresh interpreter tests PyTorch's real one-time interop restriction.
    code = """
import torch
from nicsec.__main__ import _runtime_identity
from nicsec.patch_scramble import set_cpu_threads
for _ in range(2):
    before = _runtime_identity()
    set_cpu_threads()
    after = _runtime_identity()
    assert before['cpu_threads'] == after['cpu_threads'] == 1
    assert before['cpu_interop_threads'] == after['cpu_interop_threads'] == 1
assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NICSEC_TORCH_THREADS="1",
               NICSEC_TORCH_INTEROP_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
