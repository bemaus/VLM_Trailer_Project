
import csv
from pathlib import Path

PHASE2 = Path(__file__).resolve().parents[1]
OUTPUTS = PHASE2 / "outputs"

SOURCE = OUTPUTS / "phase2_caption_validation.csv"
DESTINATION = OUTPUTS / "phase2_verified_scene_inventory.csv"

# Captions verified against the ten supplied keyframes.
VERIFIED = {
    6: (
        "Two skunks watch the race from a wooden fence "
        "while other animals appear nearby."
    ),
    14: (
        "The tortoise's green shell is visible near the "
        "starting line on a winding dirt road."
    ),
    17: (
        "A blurred figure passes through a wooded area, "
        "with foliage and debris displaced along the path."
    ),
    18: (
        "A bird stands near a wooden fence with its wings "
        "extended as feathers scatter through the air."
    ),
    19: (
        "The hare runs past a tree and colorful flowers "
        "along the racecourse."
    ),
    38: (
        "The hare stands beside several smaller rabbits "
        "sitting on a rocky ledge."
    ),
    64: (
        "The tortoise moves through the air above the "
        "racecourse with its limbs extended."
    ),
    65: (
        "A crowd gathers beneath a large FINISH banner, "
        "with a checkered flag in the foreground."
    ),
    70: (
        "The tortoise is raised above a crowd of woodland "
        "animals in a celebratory scene."
    ),
    71: (
        "The closing title card displays the Walt Disney "
        "Silly Symphony logo and Technicolor lettering."
    ),
}

NOTES = {
    6: "VLM invented horse and unrelated title text.",
    14: "VLM missed tortoise shell; motion unverified.",
    17: "VLM invented a man sitting on a bench.",
    18: "VLM invented unrelated title text.",
    19: "VLM invented a speech bubble and beach setting.",
    38: "Original caption misidentifies the visible hare.",
    64: "VLM misidentified character and clothing.",
    65: "Finish banner confirmed; details simplified.",
    70: "VLM invented a man, egg, and title text.",
    71: "VLM identified the closing title card.",
}

FIELDS = [
    "shot_id",
    "start_sec",
    "end_sec",
    "keyframe",
    "original_caption",
    "vlm_caption",
    "semantic_similarity",
    "requires_review",
    "verified_caption",
    "verification_status",
    "verification_source",
    "caption_quality",
    "review_notes",
]

def main():
    if DESTINATION.exists():
        raise SystemExit(
            f"Output already exists: {DESTINATION}\n"
            "Existing reviews were preserved. "
            "Rename or back up the file before rebuilding."
        )

    with SOURCE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 71:
        raise ValueError(
            f"Expected 71 shots, found {len(rows)}"
        )

    seen = set()

    for row in rows:
        shot_id = int(row["shot_id"])

        if shot_id in seen:
            raise ValueError(f"Duplicate shot ID: {shot_id}")
        seen.add(shot_id)

        if shot_id in VERIFIED:
            row["verified_caption"] = VERIFIED[shot_id]
            row["verification_status"] = "verified"
            row["verification_source"] = "single_keyframe"
            row["caption_quality"] = ""
            row["review_notes"] = NOTES[shot_id]
        else:
            row["verified_caption"] = ""
            row["verification_status"] = "pending_review"
            row["verification_source"] = ""
            row["caption_quality"] = ""
            row["review_notes"] = ""

    rows.sort(key=lambda r: int(r["shot_id"]))

    with DESTINATION.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Total shots: {len(rows)}")
    print(f"Keyframe-verified: {len(VERIFIED)}")
    print(f"Pending review: {len(rows) - len(VERIFIED)}")
    print(f"Saved: {DESTINATION}")

if __name__ == "__main__":
    main()
