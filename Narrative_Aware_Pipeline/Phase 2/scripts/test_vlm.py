
import torch
from PIL import Image
from pathlib import Path
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

PROJECT = Path(
    r"C:\Users\Andy Reed\OneDrive\Documents\Schhol\ITCS6169\Project"
)

IMAGE_PATH = (
    PROJECT
    / "Phase 2"
    / "data"
    / "phase1_final_dataset"
    / "keyframes"
    / "shot_003.jpg"
)

print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading model...")
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
).to("cuda")

model.eval()

image = Image.open(IMAGE_PATH).convert("RGB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {
                "type": "text",
                "text": (
                    "Describe the visible characters, their actions, "
                    "and the setting in this animation frame. "
                    "Only describe what is visually supported. "
                    "Do not infer unseen events."
                ),
            },
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to("cuda")

with torch.inference_mode():
    generated = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,
    )

new_tokens = generated[:, inputs["input_ids"].shape[1]:]
caption = processor.batch_decode(
    new_tokens,
    skip_special_tokens=True,
)[0]

print("\nGenerated caption:")
print(caption)
