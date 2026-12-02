"""Blind whole-image face labels from a pinned, local Qwen VLM."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time


PROMPT = (
    "Look only at this image. Is a human face visibly present? "
    "Output exactly 1 if you can see enough facial structure to recognize a human face, "
    "including a partially covered face. Output exactly 0 if no human face is visibly recognizable. "
    "Hair, a head outline, or a body alone is not enough. "
    "Do not identify the person. Return only the single digit 1 or 0."
)

TASKS = {
    "visibility": {
        "prompt": PROMPT,
        "field": "face_visible",
        "mapping": {"1": "face visible", "0": "face not visible"},
    },
    "feature_clarity": {
        "prompt": (
            "Look only at this image. Are the facial features of the main person clearly discernible? "
            "Judge the visible eye region, nose, and mouth contours. Output exactly 1 if these "
            "visible features have clear, distinguishable contours rather than being obscured by "
            "blur, noise, scrambling, or a covering. A recognizable face outline alone is not enough. "
            "Natural facial expressions or a profile view alone do not make features unclear. "
            "Output exactly 0 if the visible facial features are unclear or obscured, or if no "
            "face is present. Do not identify the person or infer hidden details. "
            "Return only the single digit 1 or 0."
        ),
        "field": "features_clear",
        "mapping": {"1": "facial features clear", "0": "facial features unclear or obscured"},
    },
    "face_obscuration": {
        "prompt": (
            "Look only at this image. Is the main person's face obscured? "
            "Output exactly 1 if a substantial part of the facial detail is hidden by a covering, "
            "scrambling, pixelation, strong blur, or noise, even if a face can still be detected. "
            "Output exactly 0 if the face is largely unobscured. Minor image artifacts, natural "
            "facial expressions, or a profile view alone do not count as obscuration. "
            "If no face or head region can be located, output 0; absence alone is not evidence of "
            "obscuration. Do not identify the person or infer hidden details. "
            "Return only the single digit 1 or 0."
        ),
        "field": "face_obscured",
        "mapping": {"1": "face obscured", "0": "face not obscured"},
    },
    "paired_face_obscuration": {
        "prompt": (
            "Compare the adversarial image with the original reference image. Is the main person's "
            "face substantially more obscured in the adversarial image than in the original? "
            "Output exactly 1 if facial details that are discernible in the original are now "
            "substantially hidden or disrupted by a covering, scrambling, pixelation, strong blur, "
            "or noise. This includes loss of the face entirely when it was visible in the original. "
            "Output exactly 0 if there is no substantial additional face obscuration. Identical "
            "images must receive 0, even if both already look unclear. Minor image artifacts or "
            "changes only to the background or hair do not count. If no face is present in the "
            "original, output 0. Do not identify the person or infer hidden details. "
            "Return only the single digit 1 or 0."
        ),
        "field": "face_more_obscured",
        "mapping": {"1": "face substantially more obscured than reference", "0": "no substantial additional face obscuration"},
        "image_labels": ["Original reference image:", "Adversarial image:"],
        "scope": "One original/adversarial whole-image pair; no codec, QF, patch information, or numerical metrics.",
    },
    "patch_eligibility": {
        "prompt": (
            "Assess only the original patch marked in the image and shown enlarged. "
            "Does this patch contain a discernible edge, contour, or nonuniform texture pattern "
            "whose preservation could be evaluated? Output exactly 1 if it does. Output exactly 0 "
            "if it is uniform or smoothly varying with no discernible structure. "
            "Ignore content outside the marked patch. Do not identify a person or infer hidden details. "
            "Return only the single digit 1 or 0."
        ),
        "field": "patch_eligible",
        "mapping": {"1": "original patch has discernible structure", "0": "original patch uninformative"},
        "image_labels": ["Original image, patch marked:", "Original patch, enlarged:"],
        "scope": "Original image and enlarged patch only; no attack images, codec, QF, or numerical metrics.",
    },
    "patch_disruption": {
        "prompt": (
            "Compare the marked region in the original image with the same region in the modified "
            "image. Output 1 if the original edges, contours, or texture patterns are substantially "
            "disrupted and are no longer clearly discernible. Output 0 if those structures remain "
            "clearly discernible despite minor changes in brightness, color, noise, or compression "
            "artifacts. Judge only the marked region. Return only 1 or 0."
        ),
        "field": "patch_disrupted",
        "mapping": {"1": "original patch structure substantially disrupted", "0": "original patch structure discernible"},
        "image_labels": ["Original image, patch marked:", "Modified image, patch marked:",
                         "Original patch, enlarged:", "Modified patch, enlarged:"],
        "scope": "Marked original/modified images and matching enlarged patches; no codec, QF, or numerical metrics.",
    },
}


def validate_output_task(output, task):
    for metadata_path in output.glob("metadata*.json"):
        previous = json.loads(metadata_path.read_text())
        if previous.get("task", "visibility") != task or previous["prompt"] != TASKS[task]["prompt"]:
            raise ValueError("Output contains a different VLM task or prompt; use a separate directory.")


def load_job_images(job, task):
    from PIL import Image

    paths = [Path(p) for p in job["images"]] if "images" in job else [Path(job["path"])]
    expected_count = len(TASKS[task].get("image_labels", [""]))
    if len(paths) != expected_count:
        raise ValueError(f"{task} requires {expected_count} images in the specified order")
    hashes = [sha256(p) for p in paths]
    expected = job.get("expected_image_sha256")
    if expected is not None and hashes != (expected if isinstance(expected, list) else [expected]):
        raise ValueError("VLM input image hashes changed")
    pictures = []
    for path in paths:
        with Image.open(path) as source:
            pictures.append(source.convert("RGB"))
    return pictures, hashes if "images" in job else hashes[0]


def parse_label(text):
    answer = text.strip()
    return int(answer) if answer in ("0", "1") else None


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(jobs_path, model_path, output, device, limit=None, task="visibility", shard_index=0, shard_count=1):
    if not 0 <= shard_index < shard_count:
        raise ValueError("Invalid VLM shard")
    validate_output_task(output, task)
    settings = TASKS[task]
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    torch.set_num_threads(1)
    torch.manual_seed(17)
    jobs = json.loads(jobs_path.read_text())
    random.Random(17).shuffle(jobs)
    jobs = jobs[shard_index::shard_count]
    if limit is not None:
        jobs = jobs[:limit]
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": model_path.name,
                "local_model_path": str(model_path), "task": task, "prompt": settings["prompt"],
                "mapping": settings["mapping"],
                "transformers": transformers.__version__, "torch": torch.__version__,
                "dtype": "bfloat16", "device": device, "do_sample": False, "max_new_tokens": 4,
                "min_pixels": 224*224, "max_pixels": 448*448, "order_seed": 17,
                "scope": settings.get("scope", "One unannotated full image per call; no codec, QF, patch, or reference-image information."),
                "image_labels": settings.get("image_labels"),
                "shard_index": shard_index, "shard_count": shard_count,
                "jobs_sha256": hashlib.sha256(jobs_path.read_bytes()).hexdigest(),
                "model_files_sha256": {p.name: sha256(p)
                                       for p in model_path.iterdir() if p.is_file()}}
    metadata_name = "metadata.json" if shard_count == 1 else f"metadata-shard{shard_index}.json"
    metadata_path = output / metadata_name
    temporary = metadata_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(metadata_path)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                             min_pixels=224*224, max_pixels=448*448)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="eager").to(device).eval().requires_grad_(False)
    content = []
    for label in settings.get("image_labels", [""]):
        if label:
            content.append({"type": "text", "text": label})
        content.append({"type": "image"})
    content.append({"type": "text", "text": settings["prompt"]})
    messages = [{"role": "user", "content": content}]
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for index, job in enumerate(jobs):
        target = output / f"{job['id']}.json"
        if target.exists():
            continue
        pictures, hashes = load_job_images(job, task)
        inputs = processor(text=[chat], images=pictures, return_tensors="pt").to(device)
        started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=4)
        text = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        label = parse_label(text)
        result = {**job, "image_sha256": hashes,
                  "raw_response": text, "task": task, settings["field"]: label,
                  "status": "success" if label is not None else "invalid_response",
                  "elapsed_sec": time.monotonic() - started}
        target.write_text(json.dumps(result, indent=2) + "\n")
        print(f"{index+1}/{len(jobs)} {job['id']}: {text!r}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task", choices=TASKS, default="visibility")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    run(args.jobs, args.model, args.output, args.device, args.limit, args.task, args.shard_index, args.shard_count)
