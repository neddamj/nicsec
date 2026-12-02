import json
from types import SimpleNamespace

from nicsec.bitrate import write_json
from tools import run_jpeg_bitrate_study as scheduler


def test_parallel_scheduler_runs_each_pending_case_once_and_retains_results(tmp_path, monkeypatch):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    entries = [{"case_id": f"case{i}", "experiment_name": f"case{i}_{level}",
                "attack": attack, "config": {"device": f"cuda:{i % 2}"}}
               for attack, indices in (("patch-scramble", range(8)), ("patch-swap", range(8, 12)))
               for i in indices for level in ("low", "medium", "high")]
    write_json(calibration / "study.json", {"source": {"files": {}}, "experiments": entries,
               "runtime_settings": {"torch_threads": 96, "torch_interop_threads": 96}})
    for attack in ("patch-scramble", "patch-swap"):
        write_json(calibration / f"{attack}.json", {"experiments": [
            {"name": e["experiment_name"], **e["config"]} for e in entries if e["attack"] == attack]})
    retained = tmp_path / "results/masking/old/runs/case0_low"
    retained.mkdir(parents=True)
    write_json(retained / "result.json", {"experiment_name": "case0_low", "status": "success"})
    before = (retained / "result.json").read_bytes()
    monkeypatch.setattr(scheduler, "snapshot_source", lambda path: {})
    calls = []
    def fake_run(args, **kwargs):
        if "--dry-run" not in args:
            names = args[args.index("--only") + 1].split(",")
            calls.extend(names)
            assert kwargs["env"]["NICSEC_TORCH_THREADS"] == "96"
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)
    assert scheduler.run(calibration, tmp_path / "results", jobs_per_gpu=2) == 0
    assert sorted(calls) == sorted(e["experiment_name"] for e in entries if e["experiment_name"] != "case0_low")
    assert len(calls) == len(set(calls))
    assert (retained / "result.json").read_bytes() == before
    assert json.loads((tmp_path / "results/execution/retained_results.json").read_text()) == ["case0_low"]
