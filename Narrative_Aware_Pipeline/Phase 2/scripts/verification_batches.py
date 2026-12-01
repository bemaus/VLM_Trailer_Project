
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PHASE2 = Path(__file__).resolve().parents[1]
DATASET = PHASE2 / "data" / "phase1_final_dataset"
KEYFRAMES = DATASET / "keyframes"
OUTPUTS = PHASE2 / "outputs"
INVENTORY = OUTPUTS / "phase2_verified_scene_inventory.csv"
REVIEW_DIR = OUTPUTS / "verification_batches"

REVIEW_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 12
COLS = 3
IMAGE_W = 400
IMAGE_H = 300
LABEL_H = 38

def main():
    with INVENTORY.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    pending = [
        row for row in rows
        if row["verification_status"] == "pending_review"
    ]

    pending.sort(key=lambda r: int(r["shot_id"]))

    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()

    batch_count = math.ceil(len(pending) / BATCH_SIZE)

    for batch_index in range(batch_count):
        batch = pending[
            batch_index * BATCH_SIZE:
            (batch_index + 1) * BATCH_SIZE
        ]

        num_rows = math.ceil(len(batch) / COLS)

        sheet = Image.new(
            "RGB",
            (
                COLS * IMAGE_W,
                num_rows * (IMAGE_H + LABEL_H)
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for i, row in enumerate(batch):
            shot_id = int(row["shot_id"])
            image_path = KEYFRAMES / row["keyframe"].split("/")[-1]

            if not image_path.exists():
                print(f"Missing image: {image_path}")
                continue

            with Image.open(image_path) as img:
                image = img.convert("RGB")
                image.thumbnail((IMAGE_W, IMAGE_H))

            col = i % COLS
            grid_row = i // COLS

            x = col * IMAGE_W
            y = grid_row * (IMAGE_H + LABEL_H)

            image_x = x + (IMAGE_W - image.width) // 2
            image_y = y + (IMAGE_H - image.height) // 2

            sheet.paste(image, (image_x, image_y))

            label = (
                f"SHOT {shot_id:03d} | "
                f"{float(row['start_sec']):.1f}s"
            )

            draw.text(
                (x + 8, y + IMAGE_H + 4),
                label,
                fill="black",
                font=font
            )

        filename = (
            f"verification_batch_{batch_index + 1:02d}.jpg"
        )

        path = REVIEW_DIR / filename
        sheet.save(path, quality=95)

        shot_ids = [
            int(row["shot_id"]) for row in batch
        ]

        print(f"{filename}: {shot_ids}")

    print(f"\nCreated {batch_count} review sheets.")
    print(f"Saved to: {REVIEW_DIR}")

if __name__ == "__main__":
    main()

