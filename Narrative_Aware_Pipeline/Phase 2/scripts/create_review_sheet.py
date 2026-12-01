
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PHASE2 = Path(__file__).resolve().parents[1]

KEYFRAMES = (
    PHASE2 / "data"
    / "phase1_final_dataset"
    / "keyframes"
)

OUTPUT = PHASE2 / "outputs" / "caption_review_sheet.jpg"

SHOT_IDS = [17, 64, 19, 70, 38, 71, 6, 65, 14, 18]

COLS = 2
ROWS = 5

IMAGE_WIDTH = 480
IMAGE_HEIGHT = 360
LABEL_HEIGHT = 40

sheet = Image.new(
    "RGB",
    (COLS * IMAGE_WIDTH, ROWS * (IMAGE_HEIGHT + LABEL_HEIGHT)),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 22)
except OSError:
    font = ImageFont.load_default()

for index, shot_id in enumerate(SHOT_IDS):
    path = KEYFRAMES / f"shot_{shot_id:03d}.jpg"

    if not path.exists():
        print(f"Missing: {path}")
        continue

    with Image.open(path) as img:
        image = img.convert("RGB")
        image.thumbnail((IMAGE_WIDTH, IMAGE_HEIGHT))

    col = index % COLS
    row = index // COLS

    x = col * IMAGE_WIDTH
    y = row * (IMAGE_HEIGHT + LABEL_HEIGHT)

    image_x = x + (IMAGE_WIDTH - image.width) // 2
    image_y = y + (IMAGE_HEIGHT - image.height) // 2

    sheet.paste(image, (image_x, image_y))

    draw.text(
        (x + 12, y + IMAGE_HEIGHT + 5),
        f"SHOT {shot_id:03d}",
        fill="black",
        font=font
    )

sheet.save(OUTPUT, quality=95)

print(f"Saved review sheet: {OUTPUT}")
