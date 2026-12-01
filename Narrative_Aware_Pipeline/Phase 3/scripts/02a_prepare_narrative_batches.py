
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib

# ==========================================================
# Configuration
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]
PHASE3 = ROOT / "Phase 3"

INPUT_FILE = (
    PHASE3 / "data" / "phase3_narrative_dataset.jsonl"
)

BATCH_DIR = PHASE3 / "data" / "narrative_batches"

SUMMARY_FILE = (
    PHASE3 / "outputs" / "narrative_batch_summary.json"
)

BATCH_SIZE = 10
EXPECTED_SHOTS = 71
EXPECTED_TITLE_CARDS = {1, 2, 71}
EXPECTED_SPOILERS = {68, 69, 70}

BATCH_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )


def parse_flag(value):
    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()

    if normalized in {"true", "yes", "1"}:
        return True

    if normalized in {"false", "no", "0"}:
        return False

    raise ValueError(f"Unexpected flag value: {value!r}")


def main():

    print("=" * 65)
    print("PHASE 3: TEMPORAL NARRATIVE BATCH PREPARATION")
    print("=" * 65)

    with INPUT_FILE.open("r", encoding="utf-8-sig") as f:
        shots = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    shots.sort(key=lambda shot: int(shot["shot_id"]))

    actual_ids = [
        int(shot["shot_id"])
        for shot in shots
    ]

    if actual_ids != list(range(1, EXPECTED_SHOTS + 1)):
        raise ValueError("Missing or duplicate shot IDs.")

    narrative_shots = []
    title_ids = []
    spoiler_ids = []

    for shot in shots:

        shot_id = int(shot["shot_id"])

        is_title = parse_flag(shot["is_title_card"])
        is_spoiler = parse_flag(shot["spoiler_sensitive"])

        if is_spoiler:
            spoiler_ids.append(shot_id)

        if is_title:
            title_ids.append(shot_id)
            continue

        caption = shot["verified_caption"].strip()

        if not caption:
            raise ValueError(
                f"Missing verified caption for shot {shot_id}"
            )

        start = float(shot["start_sec"])
        end = float(shot["end_sec"])

        if end <= start:
            raise ValueError(
                f"Invalid timestamps for shot {shot_id}"
            )

        narrative_shots.append({
            "shot_id": shot_id,
            "start_sec": start,
            "end_sec": end,
            "duration_sec": round(end - start, 3),
            "verified_caption": caption,
            "spoiler_sensitive": is_spoiler
        })

    if set(title_ids) != EXPECTED_TITLE_CARDS:
        raise ValueError(
            f"Unexpected title-card IDs: {title_ids}"
        )

    if set(spoiler_ids) != EXPECTED_SPOILERS:
        raise ValueError(
            f"Unexpected spoiler IDs: {spoiler_ids}"
        )

    print("Total source shots:", len(shots))
    print("Excluded title cards:", title_ids)
    print("Known spoiler shots:", spoiler_ids)
    print("Narrative shots:", len(narrative_shots))
    print("Batch size:", BATCH_SIZE)
    print()

    batches = []

    for index in range(0, len(narrative_shots), BATCH_SIZE):

        batch_shots = narrative_shots[
            index:index + BATCH_SIZE
        ]

        batch_id = len(batches) + 1

        batch = {
            "batch_id": batch_id,
            "shot_count": len(batch_shots),
            "first_shot_id": batch_shots[0]["shot_id"],
            "last_shot_id": batch_shots[-1]["shot_id"],
            "start_sec": batch_shots[0]["start_sec"],
            "end_sec": batch_shots[-1]["end_sec"],
            "known_spoiler_shot_ids": [
                shot["shot_id"]
                for shot in batch_shots
                if shot["spoiler_sensitive"]
            ],
            "shots": batch_shots
        }

        batch["duration_sec"] = round(
            batch["end_sec"] - batch["start_sec"], 3
        )

        filename = f"batch_{batch_id:02d}.json"
        batch_path = BATCH_DIR / filename

        save_json(batch_path, batch)

        batches.append({
            "batch_id": batch_id,
            "file": filename,
            "shot_count": batch["shot_count"],
            "first_shot_id": batch["first_shot_id"],
            "last_shot_id": batch["last_shot_id"],
            "start_sec": batch["start_sec"],
            "end_sec": batch["end_sec"],
            "duration_sec": batch["duration_sec"],
            "known_spoiler_shot_ids":
                batch["known_spoiler_shot_ids"]
        })

        print(
            f"Batch {batch_id:02d} | "
            f"Shots {batch['first_shot_id']:03d}-"
            f"{batch['last_shot_id']:03d} | "
            f"{batch['shot_count']} shots | "
            f"{batch['duration_sec']:.2f}s"
        )

    # Verify exact narrative coverage.
    covered_ids = []

    for batch in batches:
        data = json.loads(
            (BATCH_DIR / batch["file"]).read_text(
                encoding="utf-8"
            )
        )

        covered_ids.extend(
            shot["shot_id"]
            for shot in data["shots"]
        )

    expected_ids = [
        shot["shot_id"]
        for shot in narrative_shots
    ]

    if covered_ids != expected_ids:
        raise ValueError(
            "Batch coverage validation failed."
        )

    summary = {
        "phase": "3.3.5c",
        "method": "fixed_shot_count_temporal_segmentation",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_dataset": str(
            INPUT_FILE.relative_to(ROOT)
        ),
        "dataset_sha256": hashlib.sha256(
            INPUT_FILE.read_bytes()
        ).hexdigest(),
        "total_source_shots": len(shots),
        "total_narrative_shots": len(narrative_shots),
        "excluded_title_card_ids": title_ids,
        "known_spoiler_shot_ids": spoiler_ids,
        "batch_size": BATCH_SIZE,
        "total_batches": len(batches),
        "covered_shots": len(covered_ids),
        "coverage_percent": round(
            100 * len(covered_ids) / len(expected_ids), 2
        ),
        "validation_status": "passed",
        "batches": batches
    }

    save_json(SUMMARY_FILE, summary)

    print()
    print("=" * 65)
    print("NARRATIVE BATCH PREPARATION COMPLETE")
    print("=" * 65)
    print("Total batches:", len(batches))
    print("Narrative coverage: 100%")
    print("Validation: PASSED")
    print("Batch directory:", BATCH_DIR)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
