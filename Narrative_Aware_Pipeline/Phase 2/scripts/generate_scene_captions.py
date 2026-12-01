
import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

PHASE2 = Path(__file__).resolve().parents[1]
DATASET = PHASE2 / "data" / "phase1_final_dataset"
MANIFEST = DATASET / "vlm_input_manifest.jsonl"
OUTPUT_DIR = PHASE2 / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JSONL_PATH = OUTPUT_DIR / "phase2_scene_descriptions.jsonl"
CSV_PATH = OUTPUT_DIR / "phase2_scene_descriptions.csv"

PROMPT = (
    "Describe this single animation frame in 1-3 sentences. "
    "Identify visible characters, their actions, the setting, "
    "and any important readable text. "
    "Describe only what is visible. "
    "Do not infer events before or after this frame. "
    "If a detail is unclear, say so."
)

def load_manifest():
    with MANIFEST.open("r", encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_completed():
    completed = {}
    if JSONL_PATH.exists():
        with JSONL_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("status") == "success":
                        completed[item["shot_id"]] = item
    return completed

def export_csv():
    if not JSONL_PATH.exists():
        return

    with JSONL_PATH.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if not rows:
        return

    fields = [
        "shot_id", "start_sec", "end_sec", "keyframe",
        "source_shot_id", "requires_review",
        "original_caption", "vlm_caption",
        "inference_seconds", "model_id", "status", "error"
    ]

    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    print("Loading manifest...")
    shots = load_manifest()
    completed = load_completed()
    print(f"Total shots: {len(shots)}")
    print(f"Already completed: {len(completed)}")

    print("Loading VLM processor...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    print("Loading VLM model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)

    model.eval()
    print(f"Using device: {device}")

    for index, shot in enumerate(shots, start=1):
        shot_id = shot["shot_id"]

        if shot_id in completed:
            print(f"[{index}/{len(shots)}] Shot {shot_id}: skipped")
            continue

        image_path = DATASET / shot["keyframe"]
        print(f"\n[{index}/{len(shots)}] Processing shot {shot_id}")

        start = time.perf_counter()
        caption = ""
        error = ""
        status = "success"

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT}
                ]
            }]

            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=120,
                    do_sample=False,
                )

            new_tokens = generated[
                :, inputs["input_ids"].shape[1]:
            ]

            caption = processor.batch_decode(
                new_tokens,
                skip_special_tokens=True,
            )[0].strip()

            print("Caption:", caption)

            del inputs, generated, new_tokens

        except Exception as exc:
            status = "error"
            error = str(exc)
            print("ERROR:", error)

        elapsed = round(time.perf_counter() - start, 2)

        result = {
            "shot_id": shot_id,
            "start_sec": float(shot["start_sec"]),
            "end_sec": float(shot["end_sec"]),
            "keyframe": shot["keyframe"],
            "source_shot_id": shot.get("source_shot_id"),
            "requires_review": shot.get("requires_review", False),
            "original_caption": shot.get("caption_to_verify", ""),
            "vlm_caption": caption,
            "inference_seconds": elapsed,
            "model_id": MODEL_ID,
            "status": status,
            "error": error,
        }

        with JSONL_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

        export_csv()
        print(f"Time: {elapsed:.2f} seconds")

    print("\nProcessing finished.")
    print("JSONL:", JSONL_PATH)
    print("CSV:", CSV_PATH)

if __name__ == "__main__":
    main()
