
from pathlib import Path
import csv
import json
import math
import hashlib
from collections import Counter

# ==========================================================
# Project paths
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE1 = ROOT / "Phase 1 Results"
PHASE2 = ROOT / "Phase 2"
PHASE3 = ROOT / "Phase 3"

DATA_DIR = PHASE3 / "data"
OUTPUT_DIR = PHASE3 / "outputs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PHASE1_FILE = PHASE1 / "shot_caption_alignment.csv"

PHASE2_FILE = (
    PHASE2
    / "outputs"
    / "phase2_keyframe_verified_inventory.csv"
)

OUTPUT_CSV = DATA_DIR / "phase3_narrative_dataset.csv"
OUTPUT_JSONL = DATA_DIR / "phase3_narrative_dataset.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "phase3_dataset_summary.json"

EXPECTED_SHOTS = 71
EXPECTED_DURATION = 496.36
TIMESTAMP_TOLERANCE = 0.05


# ==========================================================
# Utility functions
# ==========================================================

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def clean(value):
    return " ".join(str(value or "").split())


def parse_bool(value):
    value = clean(value).lower()

    if value in {"yes", "true", "1"}:
        return True

    if value in {"no", "false", "0"}:
        return False

    raise ValueError(
        f"Invalid Boolean annotation: {value!r}"
    )


def parse_similarity(value):
    value = clean(value)

    if not value:
        return None

    result = float(value)

    if not math.isfinite(result):
        raise ValueError("Non-finite similarity score.")

    return result


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_shots(rows, source):
    indexed = {}

    for row in rows:
        shot_id = int(row["shot_id"])

        if shot_id in indexed:
            raise ValueError(
                f"Duplicate shot {shot_id} in {source}"
            )

        indexed[shot_id] = row

    expected = set(range(1, EXPECTED_SHOTS + 1))

    if set(indexed) != expected:
        raise ValueError(
            f"{source}: unexpected shot IDs. "
            f"Missing: {sorted(expected - set(indexed))}; "
            f"Extra: {sorted(set(indexed) - expected)}"
        )

    return indexed


def is_title_card(shot_id, caption):
    # Known title shots from verified inventory.
    if shot_id in {1, 2, 71}:
        return True

    caption = caption.lower()

    indicators = [
        "opening title card",
        "closing title card",
        "opening credits",
        "closing credits",
        "end credits"
    ]

    return any(
        phrase in caption
        for phrase in indicators
    )


# ==========================================================
# Load datasets
# ==========================================================

print("=" * 65)
print("PHASE 3: NARRATIVE DATASET PREPARATION")
print("=" * 65)

phase1_rows = read_csv(PHASE1_FILE)
phase2_rows = read_csv(PHASE2_FILE)

print("Phase 1 records:", len(phase1_rows))
print("Phase 2 records:", len(phase2_rows))

phase1_index = index_shots(
    phase1_rows, "Phase 1"
)

phase2_index = index_shots(
    phase2_rows, "Phase 2"
)

dataset = []
warnings = []


# ==========================================================
# Merge and validate shots
# ==========================================================

for shot_id in range(1, EXPECTED_SHOTS + 1):

    p1 = phase1_index[shot_id]
    p2 = phase2_index[shot_id]

    start = float(p2["start_sec"])
    end = float(p2["end_sec"])

    p1_start = float(p1["start_sec"])
    p1_end = float(p1["end_sec"])

    if not all(
        math.isfinite(v)
        for v in [start, end, p1_start, p1_end]
    ):
        raise ValueError(
            f"Invalid timestamps in shot {shot_id}"
        )

    if (
        abs(start - p1_start) > TIMESTAMP_TOLERANCE
        or abs(end - p1_end) > TIMESTAMP_TOLERANCE
    ):
        raise ValueError(
            f"Timestamp mismatch in shot {shot_id}"
        )

    if start < 0 or end <= start:
        raise ValueError(
            f"Invalid shot duration: {shot_id}"
        )

    if dataset:
        previous_end = dataset[-1]["end_sec"]
        difference = start - previous_end

        if abs(difference) > TIMESTAMP_TOLERANCE:
            raise ValueError(
                f"Timeline discontinuity at shot {shot_id}: "
                f"{difference:.3f} seconds"
            )

    duration = round(end - start, 3)

    if abs(
        duration - float(p1["duration_sec"])
    ) > TIMESTAMP_TOLERANCE:
        raise ValueError(
            f"Duration mismatch in shot {shot_id}"
        )

    if clean(p1["keyframe"]) != clean(p2["keyframe"]):
        raise ValueError(
            f"Keyframe mismatch in shot {shot_id}"
        )

    verified = clean(p2["verified_caption"])

    if not verified:
        raise ValueError(
            f"Missing verified caption: shot {shot_id}"
        )

    source_caption = clean(p1["source_caption"])
    original_caption = clean(p2["original_caption"])

    if source_caption != original_caption:
        warnings.append(
            f"Shot {shot_id}: original caption differs "
            "between Phase 1 and Phase 2."
        )

    verification_status = clean(
        p2["verification_status"]
    )

    if verification_status != "keyframe_reviewed":
        warnings.append(
            f"Shot {shot_id}: verification status "
            f"is {verification_status!r}."
        )

    spoiler = parse_bool(
        p2["spoiler_sensitive"]
    )

    title_card = is_title_card(
        shot_id, verified
    )

    exclusion_reasons = []

    if title_card:
        exclusion_reasons.append("title_card")

    if spoiler:
        exclusion_reasons.append("spoiler_sensitive")

    dataset.append({
        "shot_id": shot_id,
        "start_sec": round(start, 3),
        "end_sec": round(end, 3),
        "duration_sec": duration,
        "midpoint_sec": round(
            (start + end) / 2, 3
        ),
        "keyframe": clean(p2["keyframe"]),
        "source_caption": source_caption,
        "original_caption": original_caption,
        "vlm_caption": clean(p2["vlm_caption"]),
        "verified_caption": verified,
        "semantic_similarity": parse_similarity(
            p2["semantic_similarity"]
        ),
        "verification_status": verification_status,
        "verification_source": clean(
            p2["verification_source"]
        ),
        "caption_quality": clean(
            p2["caption_quality"]
        ),
        "review_notes": clean(p2["review_notes"]),
        "spoiler_sensitive": spoiler,
        "is_title_card": title_card,
        "trailer_eligible_initial": (
            not spoiler and not title_card
        ),
        "exclusion_reason": "; ".join(
            exclusion_reasons
        )
    })


# ==========================================================
# Add chronological narrative context
# ==========================================================

for i, shot in enumerate(dataset):

    previous = dataset[i - 1] if i > 0 else None

    following = (
        dataset[i + 1]
        if i < len(dataset) - 1
        else None
    )

    shot["previous_shot_id"] = (
        previous["shot_id"] if previous else None
    )

    shot["previous_caption"] = (
        previous["verified_caption"]
        if previous else ""
    )

    shot["next_shot_id"] = (
        following["shot_id"] if following else None
    )

    shot["next_caption"] = (
        following["verified_caption"]
        if following else ""
    )

    shot["relative_position"] = round(
        shot["midpoint_sec"] / EXPECTED_DURATION,
        4
    )


# ==========================================================
# Validate full timeline
# ==========================================================

video_duration = dataset[-1]["end_sec"]

total_shot_duration = sum(
    row["duration_sec"] for row in dataset
)

if abs(dataset[0]["start_sec"]) > TIMESTAMP_TOLERANCE:
    raise ValueError("Timeline does not begin at zero.")

if abs(
    video_duration - EXPECTED_DURATION
) > TIMESTAMP_TOLERANCE:
    raise ValueError("Unexpected source duration.")


# ==========================================================
# Export CSV
# ==========================================================

with OUTPUT_CSV.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(dataset[0].keys())
    )

    writer.writeheader()
    writer.writerows(dataset)


# ==========================================================
# Export JSONL
# ==========================================================

with OUTPUT_JSONL.open(
    "w",
    encoding="utf-8"
) as f:

    for row in dataset:
        f.write(
            json.dumps(
                row,
                ensure_ascii=False
            ) + "\n"
        )


# ==========================================================
# Generate summary
# ==========================================================

title_count = sum(
    row["is_title_card"] for row in dataset
)

spoiler_count = sum(
    row["spoiler_sensitive"] for row in dataset
)

eligible_count = sum(
    row["trailer_eligible_initial"]
    for row in dataset
)

summary = {
    "project": "Narrative-aware movie trailer generation",
    "phase": "3.2",
    "source_video": "tortoise_and_hare.mp4",
    "total_shots": len(dataset),
    "video_duration_sec": video_duration,
    "total_shot_duration_sec": round(
        total_shot_duration, 3
    ),
    "average_shot_duration_sec": round(
        total_shot_duration / len(dataset), 3
    ),
    "title_card_count": title_count,
    "spoiler_sensitive_count": spoiler_count,
    "initially_eligible_shots": eligible_count,
    "initially_excluded_shots": (
        len(dataset) - eligible_count
    ),
    "verification_status_counts": dict(
        Counter(
            row["verification_status"]
            for row in dataset
        )
    ),
    "eligible_shot_ids": [
        row["shot_id"]
        for row in dataset
        if row["trailer_eligible_initial"]
    ],
    "excluded_shot_ids": [
        row["shot_id"]
        for row in dataset
        if not row["trailer_eligible_initial"]
    ],
    "source_files": {
        "phase1": str(
            PHASE1_FILE.relative_to(ROOT)
        ),
        "phase1_sha256": file_hash(PHASE1_FILE),
        "phase2": str(
            PHASE2_FILE.relative_to(ROOT)
        ),
        "phase2_sha256": file_hash(PHASE2_FILE)
    },
    "warnings": warnings
}

with SUMMARY_FILE.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )


# ==========================================================
# Display results
# ==========================================================

print()
print("DATASET VALIDATION COMPLETE")
print("-" * 65)

print("Total shots:", len(dataset))
print("Source duration:", video_duration, "seconds")

print(
    "Average shot duration:",
    summary["average_shot_duration_sec"],
    "seconds"
)

print("Title cards:", title_count)
print("Spoiler-sensitive shots:", spoiler_count)
print("Initially eligible shots:", eligible_count)

print(
    "Initially excluded shots:",
    len(dataset) - eligible_count
)

print("Excluded shot IDs:", summary["excluded_shot_ids"])

print()
print("Verification status:")

for status, count in summary[
    "verification_status_counts"
].items():
    print(f"  {status}: {count}")

print()
print("Warnings:", len(warnings))

for warning in warnings:
    print("  WARNING:", warning)

print()
print("Generated files:")
print("  ", OUTPUT_CSV)
print("  ", OUTPUT_JSONL)
print("  ", SUMMARY_FILE)

print()
print("Phase 3.2 dataset preparation complete.")
