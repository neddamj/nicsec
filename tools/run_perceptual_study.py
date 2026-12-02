"""Recover validated collision candidates, calculate LPIPS, and evaluate face visibility."""
import argparse
import copy
import csv
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from nicsec.__main__ import _atomic_json
from nicsec.bitrate import file_sha256, snapshot_source, write_json
from nicsec.bitrate_report import distribution


METRICS = ("patch_mse", "patch_psnr", "patch_ssim", "whole_image_mse",
           "whole_image_psnr", "whole_image_ssim")


def validate_replay(best, details, source, *, new_candidate=False):
    if best is None:
        raise ValueError("replay did not recover a selected collision")
    selected = details["payload"]["selected"]
    expected = source["payload"]["selected"]
    if not selected["full_payload_collision"] or selected != expected:
        raise ValueError("replay selected-payload evidence differs from the saved result")
    for key in ("case_tensor_sha256", "patch_xywh"):
        if details["payload"][key] != source["payload"][key]:
            raise ValueError(f"replay input mismatch: {key}")
    differences = {}
    for key in METRICS:
        expected_value, actual = source[key], best[key]
        if not math.isfinite(actual):
            raise ValueError(f"candidate metric is nonfinite: {key}")
        if not new_candidate and not math.isclose(expected_value, actual, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError(f"replay metric mismatch: {key}: {actual} versus {expected_value}")
        differences[key] = abs(expected_value - actual)
    return differences


def prepare(reference, output, deadline, *, vlm_model, vlm_python=sys.executable):
    reference, output = reference.resolve(), output.resolve()
    vlm_model = Path(vlm_model).expanduser().resolve()
    # Preserve the virtual environment when its interpreter is a symlink.
    vlm_python = Path(vlm_python).expanduser().absolute()
    if not vlm_model.is_dir():
        raise ValueError(f"VLM snapshot directory does not exist: {vlm_model}")
    if not vlm_python.is_file():
        raise ValueError(f"VLM Python executable does not exist: {vlm_python}")
    data = json.loads(reference.read_text())
    rows = [r for r in data["records"] if r["model_label"] in ("JPEG", "FP-GDN", "SH")]
    if len(rows) != 450 or any(r["status"] != "success" for r in rows):
        raise ValueError("expected 450 completed JPEG/FP-GDN/SH observations")
    eligible = [r for r in rows if r["full_payload_collision"]]
    jobs = []
    for row in eligible:
        source = Path(row["result_path"])
        manifest = source.parent / "manifest.json"
        result = json.loads(source.read_text())
        config = json.loads(manifest.read_text())["config"]
        if not result["payload"]["selected"]["full_payload_collision"]:
            raise ValueError("eligible result has no full-stream selected collision")
        jobs.append({"id": row["experiment_name"], "model": row["model_label"], "qf": row["qf"],
                     "case_id": row["case_id"], "source": str(source.resolve()),
                     "source_sha256": file_sha256(source), "manifest_sha256": file_sha256(manifest),
                     "config": config, "estimated_sec": row["elapsed_sec"]})
    # Largest-first scheduling uses only observed run time, not attack quality or VLM labels.
    loads = {f"gpu{i}": 0.0 for i in range(4)} | {f"cpu{i}": 0.0 for i in range(4)}
    for job in sorted(jobs, key=lambda j: -j["estimated_sec"]):
        slots = [s for s in loads if s.startswith("cpu" if job["model"] == "JPEG" else "gpu")]
        slot = min(slots, key=lambda s: (loads[s], s))
        job["slot"] = slot
        loads[slot] += job["estimated_sec"]
    plan = {"reference": {"path": str(reference), "sha256": file_sha256(reference)},
            "jobs": jobs, "rows": rows, "estimated_slot_sec": loads, "deadline_unix": deadline,
            "lpips": {"network": "alex", "version": "0.1", "normalize": True,
                      "whole_image_size": [256, 256], "patch_size": [16, 16], "patch_resize": [64, 64],
                      "interpolation": "bilinear, align_corners=False, antialias=True"},
            "vlm_model": str(vlm_model),
            "vlm_python": str(vlm_python),
            "limitations": [
                "Only saved selected exact-collision cases have adversarial candidates for LPIPS and VLM evaluation.",
                "Candidates are recovered by replay; payload evidence, input/patch identity, and six quality metrics must match saved results.",
                "Replay GPU placement and CPU thread counts can differ; mismatches are explicit errors and are not substituted into historical results.",
                "Patch LPIPS uses a fixed 16-to-64-pixel enlargement. Higher LPIPS means greater perceptual difference.",
                "VLM labels refer to separate unannotated whole images: 1 means face visible; 0 means no face visibly recognizable.",
                "VLM input is an 8-bit rendering of the recovered candidate. Its encoded-stream equality after image quantization is not verified here.",
                "Random 16x16 patches may not intersect the face. Face presence is not identity recognition or a human annotation.",
                "These are exploratory measurements on the existing cohort, not independent semantic attack validation.",
            ]}
    plan["source"] = snapshot_source(output)
    write_json(output / "plan.json", plan)
    return plan


def prepare_new_nic(parent_path, output):
    """Freeze the separately authorized NIC replay cohort without changing old results."""
    parent_path, output = parent_path.resolve(), output.resolve()
    parent = json.loads(parent_path.read_text())
    rows = [r for r in parent["rows"] if r["model_label"] in ("FP-GDN", "SH")]
    jobs = copy.deepcopy([j for j in parent["jobs"] if j["model"] in ("FP-GDN", "SH")])
    if len(rows) != 300 or len(jobs) != 218:
        raise ValueError("expected 300 historical NIC observations and 218 eligible replay cases")
    output.mkdir(parents=True, exist_ok=False)
    controls = json.loads((parent_path.parent / "control-jobs.json").read_text())
    write_json(output / "control-jobs.json", controls)
    (output / "vlm").mkdir()
    provenance = []
    for job in controls:
        source = parent_path.parent / "vlm" / f"{job['id']}.json"
        control = json.loads(source.read_text())
        if control["image_sha256"] != file_sha256(job["path"]):
            raise ValueError("original control image changed")
        shutil.copy2(source, output / "vlm" / source.name)
        provenance.append({"path": str(source), "sha256": file_sha256(source)})
    source = parent_path.parent / "vlm/control-metadata.json"
    shutil.copy2(source, output / "vlm/control-metadata.json")
    plan = {**parent, "rows": rows, "jobs": jobs, "candidate_policy": "new_nic",
            "parent_plan": {"path": str(parent_path), "sha256": file_sha256(parent_path)},
            "jpeg_evaluation": str(parent_path.parent), "controls_provenance": provenance,
            "control_metadata_sha256": file_sha256(source),
            "estimated_slot_sec": {k: v for k, v in parent["estimated_slot_sec"].items() if k.startswith("gpu")},
            "limitations": [
                "User authorized new FP-GDN and SH candidates as a separate replay study on October 28, 2026.",
                "Eligibility is conditioned on historical exact-collision success: FP-GDN 149 cases and SH 69 cases. This is not a new population ASR study.",
                "The same input images, patches, seeds, checkpoints, optimization objectives, and original step limits are retained: FP-GDN 5000; SH 20000.",
                "Each new selected candidate must reproduce the original full encoded payload and input/patch identity. Pixel tensors and their qualities may differ from the historical candidates.",
                "GPU assignment and CPU thread counts can differ. Raw tensors, full-stream collision evidence, and newly measured qualities are saved.",
                "New PSNR, SSIM, and LPIPS values describe the new candidates only. Historical NIC reports are unchanged.",
                "LPIPS AlexNet v0.1 uses native 256x256 whole images and 16x16 patches enlarged to 64x64 with fixed bilinear interpolation.",
                "VLM labels use the same pinned Qwen model, prompt, and original controls: 1 means face visible; 0 means no face visibly recognizable.",
                "One original face received a VLM label of 0. Original-to-adversarial obscuration counts require the original control to have label 1.",
                "VLM inputs are 8-bit renderings. Encoded equality after image quantization is not verified here.",
                "Random patches may miss the face. Whole-image face presence is not identity concealment or human semantic validation.",
            ]}
    plan["source"] = snapshot_source(output)
    write_json(output / "plan.json", plan)
    return plan


def png(tensor, path):
    from PIL import Image
    pixels = tensor.detach().cpu().mul(255).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(pixels).save(path)


def worker(plan_path, output, slot, only=None):
    import torch
    from nicsec import patch_scramble as attack

    plan = json.loads(plan_path.read_text())
    new_candidate = plan.get("candidate_policy") == "new_nic"
    threads = 1 if new_candidate or slot.startswith("cpu") else 96
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != threads:
        torch.set_num_interop_threads(threads)
    device = f"cuda:{slot[-1]}" if slot.startswith("gpu") else "cpu"
    jobs = [j for j in plan["jobs"] if (j["id"] == only if only else j["slot"] == slot)]
    for job in sorted(jobs, key=lambda j: -j["estimated_sec"]):
        if time.time() >= plan["deadline_unix"] - 1800:
            break
        destination = output / "candidates" / job["id"]
        destination.mkdir(parents=True, exist_ok=True)
        state_path = destination / "replay.json"
        if state_path.exists():
            continue
        if file_sha256(job["source"]) != job["source_sha256"]:
            raise ValueError("source result changed")
        manifest = Path(job["source"]).parent / "manifest.json"
        if file_sha256(manifest) != job["manifest_sha256"]:
            raise ValueError("source manifest changed")
        source = json.loads(Path(job["source"]).read_text())
        config = attack.resolve_config({**job["config"], "device": device,
                                        "save_visualization": False, "visualize": False})
        if config.get("checkpoint_path") and file_sha256(config["checkpoint_path"]) != config["checkpoint_sha256"]:
            raise ValueError("checkpoint changed since the source experiment")
        started = time.monotonic()
        state = {"id": job["id"], "model": job["model"], "qf": job["qf"], "case_id": job["case_id"],
                 "source_sha256": job["source_sha256"], "device": device, "slot": slot,
                 "candidate_policy": "new_nic" if new_candidate else "exact_historical",
                 "threads": threads}
        _atomic_json(output / f"{slot}-active.json", {**state, "status": "running"})
        with (destination / "replay.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            attack.set_random_seed(config["seed"])
            compressor, loader = attack.build_run_inputs(config, device)
            details = {}
            trace = attack._observation_trace({}, config, details)
            best, _ = attack.run_attack(config, loader, compressor, device, observation=trace, details=details)
            try:
                metrics = None if best is None else attack.compute_patch_image_quality_metrics(
                    best["x_adv"], best["x_tgt"], best["bbox"])
                differences = validate_replay(metrics, details, source, new_candidate=new_candidate)
                expected_tensor = next(e["best_result"]["x_adv"]["sha256"] for e in
                                       source["observation"]["events"] if e["event"] == "batch_finished")
                recovered_tensor = hashlib.sha256(best["x_adv"].detach().cpu().numpy().tobytes()).hexdigest()
                if not new_candidate and recovered_tensor != expected_tensor:
                    raise ValueError("recovered candidate tensor hash differs from the saved trace")
            except ValueError as exc:
                state.update(status="candidate_rejected" if new_candidate else "replay_mismatch",
                             error=str(exc), elapsed_sec=time.monotonic()-started)
                _atomic_json(state_path, state)
                compressor, loader, best, trace = None, None, None, None
                gc.collect()
                continue
            for tensor in (best["x_adv"], best["x_tgt"]):
                if not bool(torch.isfinite(tensor).all()) or tensor.min() < 0 or tensor.max() > 1:
                    raise ValueError("recovered candidate is outside the valid floating-point range")
            saved = {"adversarial": best["x_adv"].detach().cpu(), "original": best["x_tgt"].detach().cpu(),
                     "patch_xywh": best["bbox"].detach().cpu(), "source_result_sha256": job["source_sha256"]}
            torch.save(saved, destination / "tensors.pt")
            png(saved["adversarial"], destination / "adversarial.png")
            state.update(status="success", metric_absolute_differences=differences,
                         adversarial_tensor_sha256=recovered_tensor,
                         historical_adversarial_tensor_sha256=expected_tensor,
                         matches_historical_tensor=recovered_tensor == expected_tensor,
                         quality=metrics, selected_payload=details["payload"]["selected"],
                         elapsed_sec=time.monotonic()-started,
                         tensors_sha256=file_sha256(destination / "tensors.pt"),
                         adversarial_png_sha256=file_sha256(destination / "adversarial.png"))
            _atomic_json(state_path, state)
            del compressor, loader, best, saved, trace
            gc.collect()
        print(f"{slot}: recovered {job['id']} in {state['elapsed_sec']:.1f}s", flush=True)


def score(plan_path, output):
    import lpips
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
    if not checkpoint.exists():
        raise FileNotFoundError("LPIPS requires the cached pretrained AlexNet weights")
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().requires_grad_(False)
    plan = json.loads(plan_path.read_text())
    jobs = json.loads((output / "control-jobs.json").read_text())
    metadata = {**plan["lpips"], "alexnet_sha256": file_sha256(checkpoint),
                "calibration_sha256": file_sha256(Path(lpips.__file__).parent / "weights/v0.1/alex.pth")}
    write_json(output / "lpips-metadata.json", metadata)
    with torch.inference_mode():
        for job in plan["jobs"]:
            root = output / "candidates" / job["id"]
            state_path = root / "replay.json"
            if not state_path.exists() or json.loads(state_path.read_text())["status"] != "success":
                continue
            state = json.loads(state_path.read_text())
            if file_sha256(root / "tensors.pt") != state["tensors_sha256"]:
                raise ValueError("recovered tensors changed")
            tensors = torch.load(root / "tensors.pt", weights_only=True)
            original, adv = tensors["original"][None], tensors["adversarial"][None]
            x, y, w, h = map(int, tensors["patch_xywh"])
            if (w, h) != (16, 16):
                raise ValueError("expected the frozen 16x16 patch")
            patches = [F.interpolate(t[:, :, y:y+h, x:x+w], size=(64, 64), mode="bilinear",
                                     align_corners=False, antialias=True) for t in (original, adv)]
            whole = float(metric(original, adv, normalize=True).item())
            patch = float(metric(*patches, normalize=True).item())
            if not math.isfinite(whole) or not math.isfinite(patch):
                raise ValueError("LPIPS produced a nonfinite score")
            if abs(float(metric(original, original, normalize=True).item())) > 1e-6:
                raise ValueError("LPIPS self-distance check failed")
            write_json(root / "lpips.json", {"patch_lpips": patch, "whole_image_lpips": whole,
                                             "source_result_sha256": job["source_sha256"],
                                             "recovered_tensors_sha256": state["tensors_sha256"],
                                             "candidate_policy": state.get("candidate_policy", "exact_historical"),
                                             "quality": state.get("quality")})
            jobs.append({"id": job["id"], "case_id": job["case_id"], "role": "adversarial",
                         "path": str((root / "adversarial.png").resolve())})
    write_json(output / "vlm-jobs.json", jobs)
    return jobs


def summary(plan_path, output):
    plan = json.loads(plan_path.read_text())
    groups = []
    for model, qf in dict.fromkeys((r["model_label"], r["qf"]) for r in plan["rows"]):
        rows = [r for r in plan["rows"] if (r["model_label"], r["qf"]) == (model, qf)]
        selected = [r for r in rows if r["full_payload_collision"]]
        values, visible, obscured, paired_obscured, paired_n = [], 0, 0, 0, 0
        for row in selected:
            root = output / "candidates" / row["experiment_name"]
            path = root / "lpips.json"
            if path.exists():
                values.append(json.loads(path.read_text()))
            vpath = output / "vlm" / f"{row['experiment_name']}.json"
            cpath = output / "vlm" / f"original_{row['case_id']}.json"
            if vpath.exists():
                label = json.loads(vpath.read_text())["face_visible"]
                if label is not None:
                    visible += label == 1
                    obscured += label == 0
                    if cpath.exists() and json.loads(cpath.read_text())["face_visible"] == 1:
                        paired_n += 1
                        paired_obscured += label == 0
        groups.append({"model": model, "qf": qf, "planned": len(rows), "exact_equal": len(selected),
                       "lpips_completed": len(values),
                       "patch_lpips": distribution([v["patch_lpips"] for v in values]),
                       "whole_image_lpips": distribution([v["whole_image_lpips"] for v in values]),
                       "candidate_quality": {m: distribution([v["quality"][m] for v in values if v.get("quality")])
                                             for m in METRICS},
                       "vlm_face_visible_1": visible, "vlm_face_not_visible_0": obscured,
                       "vlm_original_visible_paired_n": paired_n, "vlm_visible_to_not_visible": paired_obscured})
    controls = []
    for job in json.loads((output / "control-jobs.json").read_text()):
        p = output / "vlm" / f"{job['id']}.json"
        if p.exists():
            controls.append(json.loads(p.read_text()))
    result = {"groups": groups, "controls": controls, "limitations": plan["limitations"],
              "candidate_policy": plan.get("candidate_policy", "exact_historical"),
              "updated_at": datetime.now(timezone.utc).isoformat()}
    write_json(output / "report.json", result)
    def cell(d):
        if d["mean"] is None:
            return "—"
        return f"{d['mean']:.4f}" + (f" ± {d['std']:.4f}" if d["std"] is not None else " (one case)")
    candidate_text = ("These are new NIC candidates, selected from replays of historically colliding cases. "
                      "Their measured qualities are not substituted into the historical results. Source eligibility is conditioned on old attack success; this is not a new population ASR study."
                      if plan.get("candidate_policy") == "new_nic" else
                      "These are verified replays of saved exact-collision candidates.")
    lines = ["# LPIPS and VLM face visibility", "", *[f"- {s}" for s in plan["limitations"]], "",
             candidate_text, "",
             "LPIPS values are mean ± sample standard deviation over evaluated valid collision candidates. Whole-image LPIPS uses 256x256 inputs; patch LPIPS uses the 16x16 patch enlarged to 64x64. Missing or noncollision candidates have no LPIPS or VLM score.", "",
             "| Model | QF | Source exact collisions | LPIPS completed | Patch LPIPS | Image LPIPS | VLM visible (1) | VLM not visible (0) | Original visible → not visible |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        paired = f"{g['vlm_visible_to_not_visible']}/{g['vlm_original_visible_paired_n']}"
        lines.append(f"| {g['model']} | {g['qf']} | {g['exact_equal']}/{g['planned']} | {g['lpips_completed']} | "
                     f"{cell(g['patch_lpips'])} | {cell(g['whole_image_lpips'])} | "
                     f"{g['vlm_face_visible_1']} | {g['vlm_face_not_visible_0']} | {paired} |")
    if plan.get("candidate_policy") == "new_nic":
        lines += ["", "## Measured quality of new NIC candidates", "",
                  "Values are mean ± sample standard deviation over the same new candidates used for LPIPS. PSNR is in dB; whole-image metrics include the patch and compare adversarial with original before decoding.", "",
                  "| Model | QF | Candidates | Patch PSNR | Image PSNR | Patch SSIM | Image SSIM |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for g in groups:
            quality = g["candidate_quality"]
            lines.append(f"| {g['model']} | {g['qf']} | {g['lpips_completed']} | " +
                         " | ".join(cell(quality[m]) for m in
                                    ("patch_psnr", "whole_image_psnr", "patch_ssim", "whole_image_ssim")) + " |")
    original = [c for c in controls if c["role"] == "original_control"]
    lines += ["", f"Original controls evaluated: {len(original)}/50; face visible in {sum(c['face_visible']==1 for c in original)}.",
              f"Blank control: {next((c['face_visible'] for c in controls if c['role']=='negative_control'), 'pending')} (expected 0).", "",
              "Detailed binary outputs, raw responses, image hashes, prompt, model revision, and preprocessing settings are saved in vlm/. These labels measure face presence in the full image, not identity concealment or face-specific patch damage.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    return result


def combined_report(plan_path, output):
    """Compare exact historical JPEG images with separately labelled new NIC candidates."""
    plan = json.loads(plan_path.read_text())
    jpeg_root = Path(plan["jpeg_evaluation"])
    if not (jpeg_root / "report.json").exists():
        return
    groups = []
    cases = []
    for root, policy in ((jpeg_root, "exact_historical"), (output, "new_nic")):
        data = json.loads((root / "report.json").read_text())
        source_plan = json.loads((root / "plan.json").read_text())
        selected_models = ("JPEG",) if policy == "exact_historical" else ("FP-GDN", "SH")
        for group in data["groups"]:
            if group["model"] not in selected_models:
                continue
            group = copy.deepcopy(group)
            group["candidate_policy"] = policy
            records = [r for r in source_plan["rows"] if r["model_label"] == group["model"]
                       and r["qf"] == group["qf"] and r["full_payload_collision"]]
            observed = []
            for record in records:
                candidate = root / "candidates" / record["experiment_name"]
                if not (candidate / "lpips.json").exists():
                    continue
                lp = json.loads((candidate / "lpips.json").read_text())
                if policy == "exact_historical":
                    source = json.loads(Path(record["result_path"]).read_text())
                    quality = {m: source[m] for m in METRICS}
                else:
                    quality = lp["quality"]
                observed.append(quality)
                vpath = root / "vlm" / f"{record['experiment_name']}.json"
                vlm = json.loads(vpath.read_text()) if vpath.exists() else {}
                cases.append({"experiment_name": record["experiment_name"], "model": group["model"],
                              "qf": group["qf"], "case_id": record["case_id"], "candidate_policy": policy,
                              **quality, "patch_lpips": lp["patch_lpips"],
                              "whole_image_lpips": lp["whole_image_lpips"],
                              "face_visible": vlm.get("face_visible"),
                              "vlm_status": vlm.get("status", "pending"),
                              "raw_vlm_response": vlm.get("raw_response"),
                              "source_result_path": record["result_path"],
                              "candidate_directory": str(candidate)})
            group["candidate_quality"] = {m: distribution([v[m] for v in observed]) for m in METRICS}
            groups.append(group)
    write_json(output / "comparison.json", {"groups": groups, "cases": cases,
               "jpeg_report_sha256": file_sha256(jpeg_root / "report.json"),
               "nic_report_sha256": file_sha256(output / "report.json"),
               "note": "JPEG uses exact historical candidates. NIC rows use new candidates from a historically successful subset; they do not replace the historical NIC results."})
    if cases:
        with (output / "cases.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
    def cell(d, digits=4):
        if d["mean"] is None:
            return "—"
        return f"{d['mean']:.{digits}f}" + (f" ± {d['std']:.{digits}f}" if d["std"] is not None else " (one case)")
    lines = ["# JPEG and new NIC perceptual comparison", "",
             "JPEG rows use the original saved collision candidates recovered by exact tensor hash. FP-GDN and SH rows use the separately authorized new replay candidates. Their newly measured PSNR/SSIM/LPIPS values are not mixed with historical NIC values.", "",
             "NIC eligibility is conditioned on historical collision success. These tables are descriptive measurements of evaluated collision candidates, not new attempted-case ASRs. Source noncollisions have no candidate to score. Missing candidates have no value.", "",
             "LPIPS uses pretrained AlexNet v0.1. Patch inputs are enlarged from 16x16 to 64x64; whole images remain 256x256. PSNR is in dB. All quality metrics compare the adversarial image with its original before decoding. Values are mean ± sample standard deviation.", "",
             "| Model / candidate source | QF | Evaluated / eligible | Patch PSNR | Image PSNR | Patch SSIM | Image SSIM | Patch LPIPS | Image LPIPS |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        name = g["model"] + (" (new)" if g["candidate_policy"] == "new_nic" else " (original)")
        q = g["candidate_quality"]
        cells = [cell(q[m], 2 if "psnr" in m else 4) for m in
                 ("patch_psnr", "whole_image_psnr", "patch_ssim", "whole_image_ssim")]
        cells += [cell(g["patch_lpips"]), cell(g["whole_image_lpips"])]
        lines.append(f"| {name} | {g['qf']} | {g['lpips_completed']}/{g['exact_equal']} | " + " | ".join(cells) + " |")
    lines += ["", "## VLM face visibility", "",
              "The fixed Qwen2.5-VL-3B evaluator sees one unannotated full image at a time. 1 means face visible; 0 means no face visibly recognizable. Original controls are visible in 49/50 cases; the blank control receives 0. Visible-to-not-visible counts require a control label of 1. Invalid or missing responses are not assigned 0.", "",
              "| Model / candidate source | QF | Face visible (1) | Face not visible (0) | Visible original → not visible adversarial |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for g in groups:
        name = g["model"] + (" (new)" if g["candidate_policy"] == "new_nic" else " (original)")
        lines.append(f"| {name} | {g['qf']} | {g['vlm_face_visible_1']} | {g['vlm_face_not_visible_0']} | "
                     f"{g['vlm_visible_to_not_visible']}/{g['vlm_original_visible_paired_n']} |")
    lines += ["", "The random patches may not cover the face. These binary labels measure whole-image face presence, not person identity or a human judgment. The VLM consumes 8-bit renderings whose bitstream equality after quantization is not verified here.", "",
              f"JPEG source report: {jpeg_root / 'REPORT.md'}", "NIC details: REPORT.md; per-image values: cases.csv.", ""]
    (output / "COMPARISON.md").write_text("\n".join(lines))


def finish_jpeg(plan_path, output):
    """Finish the independently launched exact JPEG recovery while NIC policy is pending."""
    plan = json.loads(plan_path.read_text())
    launch = json.loads((output / "jpeg-recovery-launch.json").read_text())
    state = {"pid": os.getpid(), "status": "recovering_jpeg", "nic_status": "awaiting_candidate_policy"}
    def running(pid):
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            return str(output) in command and "run_perceptual_study.py worker" in command
        except FileNotFoundError:
            return False
    try:
        while any(running(w["pid"]) for w in launch["workers"]):
            recovered = [json.loads(p.read_text()) for p in (output / "candidates").glob("*/replay.json")]
            _atomic_json(output / "progress.json", {"jpeg_planned": 73,
                "jpeg_recovered": sum(r["model"] == "JPEG" and r["status"] == "success" for r in recovered),
                "nic_status": "awaiting_candidate_policy", "updated_at": datetime.now(timezone.utc).isoformat()})
            if time.time() >= plan["deadline_unix"] - 1800:
                for worker_info in launch["workers"]:
                    if running(worker_info["pid"]):
                        os.killpg(worker_info["pid"], signal.SIGKILL)
                break
            _atomic_json(output / "jpeg-perceptual-supervisor.json", state)
            time.sleep(10)
        state["status"] = "calculating_jpeg_lpips"
        _atomic_json(output / "jpeg-perceptual-supervisor.json", state)


        score(plan_path, output)
        summary(plan_path, output)
        state["status"] = "evaluating_jpeg_vlm"
        _atomic_json(output / "jpeg-perceptual-supervisor.json", state)
        root = Path(__file__).resolve().parents[1]
        with (output / "jpeg-vlm.log").open("w") as log:
            process = subprocess.Popen([plan["vlm_python"], str(root / "tools/face_visibility_vlm.py"),
                "--jobs", str(output / "vlm-jobs.json"), "--model", plan["vlm_model"],
                "--output", str(output / "vlm"), "--device", "cuda:0"],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=max(1, plan["deadline_unix"] - time.time()))
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        result = summary(plan_path, output)
        jpeg = [g for g in result["groups"] if g["model"] == "JPEG"]
        state["status"] = "complete" if code == 0 and all(g["lpips_completed"] == g["exact_equal"] and
            g["vlm_face_visible_1"]+g["vlm_face_not_visible_0"] == g["exact_equal"] for g in jpeg) else "partial"
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(output / "jpeg-perceptual-supervisor.json", state)


def supervise(plan_path, output):
    plan = json.loads(plan_path.read_text())
    root = Path(__file__).resolve().parents[1]
    processes, logs = [], []
    state = {"pid": os.getpid(), "status": "recovering_candidates", "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        for slot in plan["estimated_slot_sec"]:
            log = (output / f"{slot}.log").open("w")
            logs.append(log)
            env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", NICSEC_TORCH_THREADS="1", NICSEC_TORCH_INTEROP_THREADS="1")
            if slot.startswith("cpu"):
                env["CUDA_VISIBLE_DEVICES"] = ""
            processes.append(subprocess.Popen([sys.executable, str(root / "tools/run_perceptual_study.py"),
                                               "worker", "--plan", str(plan_path), "--output", str(output), "--slot", slot],
                                              env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL, start_new_session=True))
        state["worker_pids"] = [p.pid for p in processes]
        _atomic_json(output / "supervisor.json", state)
        while any(p.poll() is None for p in processes):
            done = [json.loads(p.read_text()) for p in (output / "candidates").glob("*/replay.json")]
            _atomic_json(output / "progress.json", {"planned_recoveries": len(plan["jobs"]),
                "recovered": sum(r["status"] == "success" for r in done),
                "replay_mismatches": sum(r["status"] != "success" for r in done),
                "updated_at": datetime.now(timezone.utc).isoformat()})
            if time.time() >= plan["deadline_unix"] - 1800:
                for process in processes:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                state["recovery_deadline_reached"] = True
                break
            time.sleep(10)
        state["worker_returncodes"] = [p.wait() for p in processes]
        state["status"] = "calculating_lpips"
        _atomic_json(output / "supervisor.json", state)
        score(plan_path, output)
        summary(plan_path, output)
        state["status"] = "evaluating_vlm"
        _atomic_json(output / "supervisor.json", state)
        with (output / "vlm.log").open("w") as log:
            process = subprocess.Popen([plan["vlm_python"], str(root / "tools/face_visibility_vlm.py"),
                "--jobs", str(output / "vlm-jobs.json"), "--model", plan["vlm_model"],
                "--output", str(output / "vlm"), "--device", "cuda:0"],
                cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            try:
                code = process.wait(timeout=max(1, plan["deadline_unix"] - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
            state["vlm_returncode"] = code
        result = summary(plan_path, output)
        if plan.get("candidate_policy") == "new_nic":
            combined_report(plan_path, output)
        state["status"] = "complete" if code == 0 and all(g["lpips_completed"] == g["exact_equal"] and
            g["vlm_face_visible_1"] + g["vlm_face_not_visible_0"] == g["exact_equal"] for g in result["groups"]) else "partial"
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()
        state["ended_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(output / "supervisor.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "prepare-new-nic", "worker", "score", "summary", "run", "finish-jpeg", "combine"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slot")
    parser.add_argument("--only")
    parser.add_argument("--vlm-model", type=Path, help="local model snapshot directory for prepare")
    parser.add_argument("--vlm-python", type=Path, default=Path(sys.executable),
                        help="Python executable for the VLM environment, used during prepare")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.vlm_model is None:
            parser.error("prepare requires --vlm-model")
        result = prepare(args.reference, args.output, args.deadline_unix,
                         vlm_model=args.vlm_model, vlm_python=args.vlm_python)
        print(json.dumps({"eligible": len(result["jobs"]), "estimated_slot_sec": result["estimated_slot_sec"]}))
    elif args.command == "prepare-new-nic":
        result = prepare_new_nic(args.plan, args.output)
        print(json.dumps({"eligible": len(result["jobs"]), "candidate_policy": result["candidate_policy"]}))
    elif args.command == "worker":
        worker(args.plan, args.output, args.slot, args.only)
    elif args.command == "score":
        score(args.plan, args.output)
    elif args.command == "summary":
        summary(args.plan, args.output)
    elif args.command == "finish-jpeg":
        finish_jpeg(args.plan.resolve(), args.output.resolve())
    elif args.command == "combine":
        combined_report(args.plan.resolve(), args.output.resolve())
    else:
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        supervise(args.plan.resolve(), args.output.resolve())
