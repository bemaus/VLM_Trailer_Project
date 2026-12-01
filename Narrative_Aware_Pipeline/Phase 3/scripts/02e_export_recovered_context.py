
from pathlib import Path
from datetime import datetime, timezone
import importlib
import json
import time

# ==========================================================
# CONFIGURATION
# ==========================================================

synthesis = importlib.import_module(
    "02c_synthesize_global_story_context"
)

ROOT = synthesis.ROOT
PHASE3 = synthesis.PHASE3

RECOVERED_ATTEMPT = 3

RAW_FILE = (
    synthesis.LOG_DIR /
    f"synthesis_attempt{RECOVERED_ATTEMPT}_raw.json"
)

CANDIDATE_FILE = (
    PHASE3 / "outputs" /
    "story_context_v2_candidate.json"
)

REVIEW_FILE = (
    PHASE3 / "outputs" /
    "story_context_v2_semantic_review.txt"
)

RECOVERY_METRICS_FILE = (
    PHASE3 / "logs" /
    "story_context_v2_recovery_metrics.json"
)

ORIGINAL_METRICS_FILE = (
    PHASE3 / "logs" /
    "story_context_v2_metrics.json"
)

# ==========================================================
# LOAD AND VALIDATE RESPONSE
# ==========================================================

def main():

    started = time.perf_counter()

    print("=" * 65)
    print("EXPORT RECOVERED GLOBAL NARRATIVE")
    print("=" * 65)

    if CANDIDATE_FILE.exists():
        raise FileExistsError(
            "Candidate already exists. "
            "Archive it before exporting again."
        )

    shot_map, local_events, local = (
        synthesis.load_inputs()
    )

    schema = synthesis.build_schema(local_events)

    raw = synthesis.load_json(RAW_FILE)

    if raw.get("done") is not True:
        raise ValueError(
            "Incomplete inference response."
        )

    if raw.get("done_reason") == "length":
        raise ValueError(
            "Truncated inference response."
        )

    prompt_tokens = raw.get(
        "prompt_eval_count", 0
    )

    generated_tokens = raw.get(
        "eval_count", 0
    )

    total_tokens = (
        prompt_tokens + generated_tokens
    )

    if total_tokens >= synthesis.CONTEXT_LENGTH:
        raise ValueError(
            "Context budget exhausted."
        )

    context = json.loads(raw["response"])

    synthesis.validate_schema(
        context,
        schema
    )

    corrections = (
        synthesis.normalize_references(context)
    )

    duplicates_removed = sum(
        item["duplicates_removed"]
        for item in corrections
    )

    validation = synthesis.validate_context(
        context,
        schema,
        shot_map,
        local_events
    )

    synthesis.attach_evidence(
        context,
        shot_map
    )

    # ======================================================
    # PRESERVE EXPERIMENTAL COMPUTATIONAL COST
    # ======================================================

    original_metrics = synthesis.load_json(
        ORIGINAL_METRICS_FILE
    )

    synthesis_wall_seconds = sum(
        item.get("wall_clock_seconds", 0)
        for item in original_metrics
    )

    synthesis_prompt_tokens = sum(
        item.get("prompt_tokens", 0)
        for item in original_metrics
    )

    synthesis_generated_tokens = sum(
        item.get("generated_tokens", 0)
        for item in original_metrics
    )

    local_wall_seconds = local[
        "total_wall_clock_seconds"
    ]

    recovery_seconds = round(
        time.perf_counter() - started,
        6
    )

    combined_wall_seconds = round(
        local_wall_seconds
        + synthesis_wall_seconds
        + recovery_seconds,
        3
    )

    # ======================================================
    # METADATA
    # ======================================================

    context["metadata"] = {
        "version": 2,
        "method":
            "evidence_aware_hierarchical_synthesis",
        "created_utc":
            datetime.now(timezone.utc).isoformat(),
        "model": synthesis.MODEL,
        "source_shots": 71,
        "narrative_shots": len(shot_map),
        "local_event_count": len(local_events),
        "source_duration_sec": 496.36,
        "recovered_attempt": RECOVERED_ATTEMPT,
        "recovery_method":
            "deterministic_reference_deduplication",
        "raw_response_sha256":
            synthesis.sha256(RAW_FILE),
        "dataset_sha256":
            synthesis.sha256(
                synthesis.DATASET_FILE
            ),
        "local_events_sha256":
            synthesis.sha256(
                synthesis.LOCAL_EVENTS_FILE
            ),
        "excluded_title_card_ids":
            sorted(synthesis.TITLE_IDS),
        "known_spoiler_shot_ids":
            sorted(synthesis.KNOWN_SPOILERS),
        "normalization_corrections":
            corrections,
        "duplicates_removed":
            duplicates_removed,
        "additional_inference_requests": 0,
        "selected_response_prompt_tokens":
            prompt_tokens,
        "selected_response_generated_tokens":
            generated_tokens,
        "selected_response_total_tokens":
            total_tokens,
        "total_synthesis_attempts":
            len(original_metrics),
        "total_synthesis_prompt_tokens":
            synthesis_prompt_tokens,
        "total_synthesis_generated_tokens":
            synthesis_generated_tokens,
        "local_extraction_wall_clock_seconds":
            local_wall_seconds,
        "synthesis_request_wall_seconds":
            round(synthesis_wall_seconds, 3),
        "recovery_processing_seconds":
            recovery_seconds,
        "combined_recorded_wall_seconds":
            combined_wall_seconds,
        "semantic_review_status": "pending",
        "accepted_for_downstream_use": False,
        **validation
    }

    # ======================================================
    # GENERATE HUMAN-READABLE REVIEW
    # ======================================================

    lines = []

    def add(text=""):
        lines.append(str(text))

    def show_evidence(item):

        for evidence in item["evidence"]:

            add(
                f"    Shot {evidence['shot_id']:03d} | "
                f"{evidence['start_sec']:.2f}-"
                f"{evidence['end_sec']:.2f}s"
            )

            add(
                "    Caption: "
                + evidence["verified_caption"]
            )

    add("=" * 65)
    add("GLOBAL STORY CONTEXT V2: SEMANTIC REVIEW")
    add("=" * 65)

    add()
    add("TITLE: " + context["title"])
    add("PREMISE: " + context["premise"])
    add("CENTRAL CONFLICT: " + context["central_conflict"])

    add()
    add("=" * 65)
    add("CHARACTERS")
    add("=" * 65)

    for character in context["characters"]:

        add()
        add("Name: " + character["name"])
        add("Role: " + character["role"])
        add("Motivation: " + character["motivation"])

        show_evidence(character)

    add()
    add("=" * 65)
    add("GLOBAL NARRATIVE EVENTS")
    add("=" * 65)

    for event in context["major_events"]:

        add()
        add(
            event["event_id"]
            + " | "
            + event["event_name"]
        )

        add("Role: " + event["narrative_role"])
        add("Description: " + event["description"])
        add("Interpretation: " + event["interpretation"])
        add("Spoiler risk: " + event["spoiler_risk"])

        add(
            "Local event references: "
            + ", ".join(
                event["source_local_event_ids"]
            )
        )

        add("Supporting evidence:")

        show_evidence(event)

    add()
    add("=" * 65)
    add("STORY STRUCTURE")
    add("=" * 65)

    for name, stage in context[
        "story_structure"
    ].items():

        add()
        add(name.upper())
        add(stage["description"])

        show_evidence(stage)

    add()
    add("=" * 65)
    add("THEMES AND EMOTIONAL PROGRESSION")
    add("=" * 65)

    for theme in context["themes"]:
        add("Theme: " + theme)

    for emotion in context["emotional_progression"]:
        add("Emotion: " + emotion)

    add()
    add("=" * 65)
    add("SPOILER-SENSITIVE EVENTS")
    add("=" * 65)

    for event in context[
        "spoiler_sensitive_events"
    ]:

        add()
        add(event["description"])

        show_evidence(event)

    add()
    add("=" * 65)
    add("TRAILER STRATEGY")
    add("=" * 65)

    for name in [
        "opening_hook",
        "conflict_establishment",
        "rising_tension",
        "ending_tease"
    ]:

        stage = context["trailer_strategy"][name]

        add()
        add(name.upper())
        add(stage["description"])

        show_evidence(stage)

    add()
    add("EVENTS TO AVOID:")

    for event in context[
        "trailer_strategy"
    ]["events_to_avoid"]:

        add("- " + event)

    add()
    add("=" * 65)
    add("UNCERTAINTIES")
    add("=" * 65)

    for uncertainty in context["uncertainties"]:
        add("- " + uncertainty)

    add()
    add("=" * 65)
    add("VALIDATION WARNINGS")
    add("=" * 65)

    for warning in validation[
        "validation_warnings"
    ]:

        add("- " + warning)

    add()
    add("=" * 65)
    add("EXPERIMENTAL METRICS")
    add("=" * 65)

    for key, value in context["metadata"].items():

        if key != "normalization_corrections":
            add(f"{key}: {value}")

    add()
    add("SEMANTIC REVIEW STATUS: PENDING")
    add("NOT ACCEPTED FOR DOWNSTREAM USE")

    # ======================================================
    # SAVE OUTPUTS
    # ======================================================

    synthesis.save_json(
        CANDIDATE_FILE,
        context
    )

    synthesis.save_json(
        RECOVERY_METRICS_FILE,
        context["metadata"]
    )

    REVIEW_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("Recovered attempt:", RECOVERED_ATTEMPT)

    print(
        "Duplicate references removed:",
        duplicates_removed
    )

    print(
        "Global narrative events:",
        len(context["major_events"])
    )

    print(
        "Recovered evidence IDs:",
        validation["recovered_evidence_ids"]
    )

    print(
        "Structural validation:",
        validation["validation_status"]
    )

    print(
        "Validation warnings:",
        len(validation["validation_warnings"])
    )

    print(
        "Combined recorded execution time:",
        combined_wall_seconds,
        "seconds"
    )

    print("Additional inference requests: 0")
    print("Semantic review: PENDING")
    print()
    print("Candidate:", CANDIDATE_FILE)
    print("Review report:", REVIEW_FILE)
    print("Recovery metrics:", RECOVERY_METRICS_FILE)

    print()
    print("=" * 65)
    print("RECOVERED CANDIDATE EXPORTED")
    print("=" * 65)


if __name__ == "__main__":
    main()
