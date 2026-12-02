import json
import signal
import subprocess
import sys
import time

import pytest

from nicsec.bitrate import write_json
from tools import run_limited_nic_study as guard


def test_guard_kills_worker_process_group():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        guard.kill_workers(process)
        assert process.returncode == -signal.SIGKILL
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_expired_guard_does_not_launch_workers(tmp_path, monkeypatch):
    plan = tmp_path / "study.json"
    write_json(plan, {"deadline_unix": time.time() - 1})
    def unexpected(*args, **kwargs):
        pytest.fail("an expired study must not launch GPU workers")
    monkeypatch.setattr(guard.subprocess, "Popen", unexpected)
    with pytest.raises(ValueError, match="already passed"):
        guard.run(plan, tmp_path)


def test_deadline_preserves_missing_cases_without_final_asr(tmp_path, monkeypatch):
    plan = tmp_path / "study.json"
    write_json(plan, {"deadline_unix": time.time() + 30})
    class Process:
        pid = 123456789
        returncode = None
        def wait(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("worker", timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode
        def poll(self):
            return self.returncode
    killed = []
    monkeypatch.setattr(guard.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(guard.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(guard, "progress", lambda *args: {"planned": 24, "completed": 3, "failed": 0})
    monkeypatch.setattr(guard, "collect_records", lambda *args: [{"status": "incomplete", "full_payload_collision": None}])
    assert guard.run(plan, tmp_path) == 0
    assert killed == [(123456789, signal.SIGKILL)]
    state = json.loads((tmp_path / "deadline-guard.json").read_text())
    assert state["status"] == "deadline_reached"
    partial = json.loads((tmp_path / "partial-records.json").read_text())
    assert partial["records"][0]["full_payload_collision"] is None
    assert not (tmp_path / "comparison/REPORT.md").exists()
