
from pathlib import Path
from datetime import datetime, timezone
import importlib
import json
import hashlib
import time
import urllib.request
import urllib.error

# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]
PHASE3 = ROOT / "Phase 3"

DATASET_FILE = (
    PHASE3 / "data" /
    "phase3_narrative_dataset.jsonl"
)

LOCAL_EVENTS_FILE = (
    PHASE3 / "outputs" /
    "local_narrative_events.json"
)

OUTPUT_FILE = (
    PHASE3 / "outputs" /
    "story_context_v2.json"
)

PROMPT_DIR = (
    PHASE3 / "prompts" /
    "global_synthesis"
)

LOG_DIR = (
    PHASE3 / "logs" /
    "global_synthesis"
)

METRICS_FILE = (
    PHASE3 / "logs" /
    "story_context_v2_metrics.json"
)

for directory in [PROMPT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Reuse previously implemented validation utilities.

utils = importlib.import_module(
    "02b_extract_local_narrative_events"
)

save_json = utils.save_json
load_json = utils.load_json
sha256 = utils.sha256
validate_schema = utils.validate_schema
object_schema = utils.object_schema

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL = "qwen2.5:7b"
TEMPERATURE = 0.1
SEED = 42

CONTEXT_LENGTH = 8192
MAX_OUTPUT_TOKENS = 3072
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 1800

TITLE_IDS = {1, 2, 71}
KNOWN_SPOILERS = {68, 69, 70}

NARRATIVE_IDS = set(range(3, 71))
ELIGIBLE_IDS = NARRATIVE_IDS - KNOWN_SPOILERS

ROLES = [
    "introduction",
    "setup",
    "conflict",
    "rising_action",
    "character_development",
    "comic_relief",
    "climax",
    "resolution",
    "transition"
]

STRING = {
    "type": "string",
    "minLength": 1
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


# ==========================================================
# LOAD AND VALIDATE INPUTS
# ==========================================================

def load_inputs():

    with DATASET_FILE.open(
        "r", encoding="utf-8-sig"
    ) as f:

        shots = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    shots.sort(key=lambda x: int(x["shot_id"]))

    ids = [int(s["shot_id"]) for s in shots]

    if ids != list(range(1, 72)):
        raise ValueError(
            "Missing or duplicate source shots."
        )

    shot_map = {}

    for shot in shots:

        shot_id = int(shot["shot_id"])

        if shot_id in TITLE_IDS:
            continue

        caption = shot["verified_caption"].strip()

        if not caption:
            raise ValueError(
                f"Missing caption: {shot_id}"
            )

        shot_map[shot_id] = {
            "shot_id": shot_id,
            "start_sec": float(shot["start_sec"]),
            "end_sec": float(shot["end_sec"]),
            "verified_caption": caption,
            "spoiler_sensitive":
                shot_id in KNOWN_SPOILERS
        }

    if set(shot_map) != NARRATIVE_IDS:
        raise ValueError(
            "Unexpected narrative shot inventory."
        )

    local = load_json(LOCAL_EVENTS_FILE)

    if local["dataset_sha256"] != sha256(
        DATASET_FILE
    ):
        raise ValueError(
            "Local event dataset hash mismatch."
        )

    if local["validation_status"] not in {
        "passed",
        "passed_with_warnings"
    }:
        raise ValueError(
            "Local narrative validation failed."
        )

    if local["successful_batches"] != 7:
        raise ValueError(
            "Not all local batches succeeded."
        )

    events = [
        event
        for batch in local["batches"]
        for event in batch["events"]
    ]

    if len(events) != local["total_events"]:
        raise ValueError(
            "Local event count mismatch."
        )

    event_ids = [
        event["event_id"]
        for event in events
    ]

    if len(event_ids) != len(set(event_ids)):
        raise ValueError(
            "Duplicate local event identifiers."
        )

    for event in events:

        ids = set(event["supporting_shot_ids"])

        if not ids or not ids <= NARRATIVE_IDS:
            raise ValueError(
                "Invalid local event evidence."
            )

    return shot_map, events, local


# ==========================================================
# STRUCTURED OUTPUT SCHEMA
# ==========================================================

def id_array(allowed_ids, minimum=1, maximum=5):

    return {
        "type": "array",
        "minItems": minimum,
        "maxItems": maximum,
        "items": {
            "type": "integer",
            "enum": sorted(allowed_ids)
        }
    }


def string_array(minimum=0, maximum=6):

    return {
        "type": "array",
        "minItems": minimum,
        "maxItems": maximum,
        "items": STRING
    }


def build_schema(local_events):

    local_ids = [
        event["event_id"]
        for event in local_events
    ]

    event_schema = object_schema({
        "event_name": STRING,
        "description": STRING,
        "narrative_role": {
            "type": "string",
            "enum": ROLES
        },
        "supporting_shot_ids": id_array(
            NARRATIVE_IDS
        ),
        "source_local_event_ids": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "string",
                "enum": local_ids
            }
        },
        "interpretation": STRING,
        "spoiler_risk": {
            "type": "string",
            "enum": [
                "low",
                "medium",
                "high"
            ]
        }
    })

    character_schema = object_schema({
        "name": STRING,
        "role": STRING,
        "motivation": STRING,
        "supporting_shot_ids": id_array(
            NARRATIVE_IDS
        )
    })

    structure_schema = object_schema({
        "description": STRING,
        "supporting_shot_ids": id_array(
            NARRATIVE_IDS
        )
    })

    trailer_stage = object_schema({
        "description": STRING,
        "supporting_shot_ids": id_array(
            ELIGIBLE_IDS
        )
    })

    spoiler_schema = object_schema({
        "description": STRING,
        "supporting_shot_ids": id_array(
            NARRATIVE_IDS
        ),
        "spoiler_risk": {
            "type": "string",
            "enum": ["high"]
        }
    })

    return object_schema({
        "title": STRING,
        "premise": STRING,
        "central_conflict": STRING,
        "characters": {
            "type": "array",
            "minItems": 2,
            "maxItems": 5,
            "items": character_schema
        },
        "major_events": {
            "type": "array",
            "minItems": 6,
            "maxItems": 10,
            "items": event_schema
        },
        "story_structure": object_schema({
            "setup": structure_schema,
            "rising_action": structure_schema,
            "climax": structure_schema,
            "resolution": structure_schema
        }),
        "themes": string_array(1, 5),
        "emotional_progression":
            string_array(2, 6),
        "spoiler_sensitive_events": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": spoiler_schema
        },
        "trailer_strategy": object_schema({
            "opening_hook": trailer_stage,
            "conflict_establishment":
                trailer_stage,
            "rising_tension": trailer_stage,
            "ending_tease": trailer_stage,
            "events_to_avoid":
                string_array(1, 6)
        }),
        "uncertainties": string_array(0, 6)
    })


# ==========================================================
# PROMPT CONSTRUCTION
# ==========================================================

def build_prompt(
    shot_map,
    local_events,
    feedback=None
):

    caption_lines = []

    for shot_id, shot in shot_map.items():

        marker = (
            " [SPOILER]"
            if shot_id in KNOWN_SPOILERS
            else ""
        )

        caption_lines.append(
            f"{shot_id:03d}{marker}: "
            f"{shot['verified_caption']}"
        )

    local_lines = []

    for event in local_events:

        ids = ",".join(
            str(i)
            for i in event["supporting_shot_ids"]
        )

        # Compact representation of local events.
        # Do not include repeated caption excerpts.

        local_lines.append(
            f"{event['event_id']} "
            f"[{ids}] "
            f"{event['event_name']}: "
            f"{event['description']}"
        )

    captions = "\n".join(caption_lines)
    events = "\n".join(local_lines)

    prompt = f"""
You are an evidence-grounded narrative analysis system.

Analyze the animated film titled
The Tortoise and the Hare.

Your objective is to reconstruct the narrative
from the supplied visual evidence and develop a
spoiler-free trailer strategy.

PRIMARY EVIDENCE:
The verified captions are the authoritative source.

SECONDARY EVIDENCE:
Local events were generated by an earlier model pass.
They may contain omissions, unsupported claims,
incorrect associations, and incorrect narrative roles.

RULES:

1. Use only the supplied evidence. Do not substitute
   knowledge of other versions of the fable.

2. Read the complete chronological caption inventory,
   including shots not cited by local events.

3. Identify six to ten distinct global narrative
   events that represent the beginning, middle,
   and end of the film.

4. Merge related local events across batch boundaries.

5. Recover important narrative events omitted by
   local extraction.

6. Reassess narrative roles using the full film,
   not the position within an individual batch.

7. Distinguish directly observed actions from
   inferred meaning. Put inference in interpretation.

8. Every event must cite one to five relevant
   supporting shot IDs.

9. Use only shot IDs 3 through 70.

10. Do not cite a shot merely because it is nearby.
    Its caption must support the description.

11. Keep events chronologically ordered by their
    earliest supporting shot.

12. Known spoiler shots 68, 69, and 70 must be
    represented in high-risk events and in the
    spoiler-sensitive event inventory.

13. Any major event citing a known spoiler shot
    must have high spoiler risk.

14. The trailer strategy may cite only shots
    3 through 67.

15. Do not reveal the winner, final outcome,
    decisive fall, or post-race celebration
    anywhere in the trailer strategy descriptions.

16. The ending tease must leave the central
    conflict unresolved.

17. Local event IDs are provenance references.
    Use an empty list when recovering an event
    directly from captions. Never repeat an event
    identifier within the same list. Supporting
    shot IDs must also be unique within each list.

18. Do not invent dialogue or claim that an action
    occurred unless supported by the evidence.

19. Do not assume that reclining means sleeping.

20. Distinguish the main race from other
    activities depicted during the film.

21. Keep descriptions concise: approximately
    one sentence per field.

22. Return only the requested structured JSON.

VERIFIED CAPTIONS:

{captions}

PROVISIONAL LOCAL EVENTS:

{events}

Generate the global narrative analysis.
""".strip()

    if feedback:

        prompt += (
            "\n\nPREVIOUS VALIDATION FAILURE:\n"
            + feedback
            + "\nCorrect the identified problems."
        )

    return prompt


# ==========================================================
# OLLAMA INFERENCE
# ==========================================================

def infer(prompt, schema):

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_ctx": CONTEXT_LENGTH,
            "num_predict": MAX_OUTPUT_TOKENS
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    started = time.perf_counter()

    with urllib.request.urlopen(
        request,
        timeout=TIMEOUT_SECONDS
    ) as response:

        result = json.loads(
            response.read().decode("utf-8")
        )

    elapsed = time.perf_counter() - started

    return result, elapsed

# ==========================================================
# DETERMINISTIC REFERENCE NORMALIZATION
# ==========================================================

def normalize_references(context):

    corrections = []

    def deduplicate(item, field, location):

        original = item[field]

        if not isinstance(original, list):
            return

        # Leave invalid element types for schema validation.
        if any(
            type(value) not in (int, str)
            for value in original
        ):
            return

        normalized = list(dict.fromkeys(original))

        if len(normalized) != len(original):

            corrections.append({
                "location": location,
                "field": field,
                "original": original,
                "normalized": normalized,
                "duplicates_removed":
                    len(original) - len(normalized)
            })

            item[field] = normalized

    for index, event in enumerate(
        context["major_events"], start=1
    ):

        location = f"major_events[{index}]"

        deduplicate(
            event,
            "supporting_shot_ids",
            location
        )

        deduplicate(
            event,
            "source_local_event_ids",
            location
        )

    for index, character in enumerate(
        context["characters"], start=1
    ):

        deduplicate(
            character,
            "supporting_shot_ids",
            f"characters[{index}]"
        )

    for name, stage in context[
        "story_structure"
    ].items():

        deduplicate(
            stage,
            "supporting_shot_ids",
            f"story_structure.{name}"
        )

    for index, event in enumerate(
        context["spoiler_sensitive_events"],
        start=1
    ):

        deduplicate(
            event,
            "supporting_shot_ids",
            f"spoiler_sensitive_events[{index}]"
        )

    for name in [
        "opening_hook",
        "conflict_establishment",
        "rising_tension",
        "ending_tease"
    ]:

        deduplicate(
            context["trailer_strategy"][name],
            "supporting_shot_ids",
            f"trailer_strategy.{name}"
        )

    return corrections


# ==========================================================
# DETERMINISTIC VALIDATION
# ==========================================================

def validate_context(
    context,
    schema,
    shot_map,
    local_events
):

    validate_schema(context, schema)

    warnings = []

    major_ids = set()
    spoiler_ids = set()
    event_positions = []

    local_event_map = {
        event["event_id"]: event
        for event in local_events
    }

    def validate_ids(ids):

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate evidence IDs: {ids}"
            )

        if not set(ids) <= NARRATIVE_IDS:
            raise ValueError(
                f"Invalid narrative IDs: {ids}"
            )

    for event in context["major_events"]:

        ids = event["supporting_shot_ids"]

        validate_ids(ids)

        major_ids.update(ids)
        event_positions.append(min(ids))

        if set(ids) & KNOWN_SPOILERS:

            if event["spoiler_risk"] != "high":
                raise ValueError(
                    "Incorrect spoiler risk: "
                    + event["event_name"]
                )

        source_ids = event[
            "source_local_event_ids"
        ]

        if len(source_ids) != len(set(source_ids)):
            raise ValueError(
                "Duplicate local event references."
            )

        for local_id in source_ids:

            local_shots = set(
                local_event_map[local_id][
                    "supporting_shot_ids"
                ]
            )

            if not local_shots & set(ids):

                warnings.append(
                    f"{event['event_name']}: "
                    f"no shared evidence with "
                    f"{local_id}."
                )

    if event_positions != sorted(event_positions):

        raise ValueError(
            "Global events are not chronological."
        )

    if not KNOWN_SPOILERS <= major_ids:

        raise ValueError(
            "Known spoilers missing from "
            "major events."
        )

    for event in context[
        "spoiler_sensitive_events"
    ]:

        ids = event["supporting_shot_ids"]

        validate_ids(ids)
        spoiler_ids.update(ids)

    if not KNOWN_SPOILERS <= spoiler_ids:

        raise ValueError(
            "Incomplete spoiler inventory."
        )

    for character in context["characters"]:

        validate_ids(
            character["supporting_shot_ids"]
        )

    for stage in context[
        "story_structure"
    ].values():

        validate_ids(
            stage["supporting_shot_ids"]
        )

    trailer_ids = set()

    trailer_stages = [
        "opening_hook",
        "conflict_establishment",
        "rising_tension",
        "ending_tease"
    ]

    for name in trailer_stages:

        stage = context["trailer_strategy"][name]

        ids = stage["supporting_shot_ids"]

        validate_ids(ids)

        if not set(ids) <= ELIGIBLE_IDS:

            raise ValueError(
                f"Spoiler or title card in {name}"
            )

        trailer_ids.update(ids)

    # Detect suspicious story-structure ordering.
    # Overlapping stages remain possible.

    structure_positions = [
        min(
            context["story_structure"][stage][
                "supporting_shot_ids"
            ]
        )
        for stage in [
            "setup",
            "rising_action",
            "climax",
            "resolution"
        ]
    ]

    if structure_positions != sorted(
        structure_positions
    ):

        warnings.append(
            "Story structure may be "
            "chronologically inconsistent."
        )

    local_evidence = {
        shot_id
        for event in local_events
        for shot_id in event[
            "supporting_shot_ids"
        ]
    }

    recovered_ids = major_ids - local_evidence

    return {
        "validation_status": (
            "passed_with_warnings"
            if warnings else "passed"
        ),
        "major_event_evidence_ids":
            sorted(major_ids),
        "major_event_evidence_coverage_percent":
            round(100 * len(major_ids) / 68, 2),
        "recovered_evidence_ids":
            sorted(recovered_ids),
        "recovered_evidence_count":
            len(recovered_ids),
        "trailer_strategy_evidence_ids":
            sorted(trailer_ids),
        "known_spoiler_coverage_percent":
            100.0,
        "validation_warnings": warnings,
        "requires_semantic_review": True
    }


# ==========================================================
# ATTACH EXACT SOURCE EVIDENCE
# ==========================================================

def attach_evidence(context, shot_map):

    def enrich(item):

        ids = item["supporting_shot_ids"]

        item["evidence"] = [
            {
                "shot_id": shot_id,
                "start_sec":
                    shot_map[shot_id]["start_sec"],
                "end_sec":
                    shot_map[shot_id]["end_sec"],
                "verified_caption":
                    shot_map[shot_id][
                        "verified_caption"
                    ],
                "spoiler_sensitive":
                    shot_id in KNOWN_SPOILERS
            }
            for shot_id in ids
        ]

        item["evidence_start_sec"] = min(
            shot_map[i]["start_sec"]
            for i in ids
        )

        item["evidence_end_sec"] = max(
            shot_map[i]["end_sec"]
            for i in ids
        )

    for index, event in enumerate(
        context["major_events"], start=1
    ):

        event["event_id"] = f"G{index:02d}"
        enrich(event)

    for character in context["characters"]:
        enrich(character)

    for stage in context[
        "story_structure"
    ].values():

        enrich(stage)

    for event in context[
        "spoiler_sensitive_events"
    ]:

        enrich(event)

    for name in [
        "opening_hook",
        "conflict_establishment",
        "rising_tension",
        "ending_tease"
    ]:

        enrich(
            context["trailer_strategy"][name]
        )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 65)
    print("PHASE 3: GLOBAL NARRATIVE SYNTHESIS V2")
    print("=" * 65)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            "Version 2 output already exists. "
            "Archive it before rerunning."
        )

    shot_map, local_events, local = load_inputs()

    schema = build_schema(local_events)

    save_json(
        LOG_DIR / "synthesis_schema.json",
        schema
    )

    print("Model:", MODEL)
    print("Narrative shots:", len(shot_map))
    print("Local events:", len(local_events))
    print("Context window:", CONTEXT_LENGTH)
    print("Maximum output:", MAX_OUTPUT_TOKENS)
    print("Dataset integrity: PASSED")

    metrics = []
    feedback = None

    experiment_start = time.perf_counter()

    for attempt in range(1, MAX_ATTEMPTS + 1):

        print()
        print(
            f"Attempt {attempt}/{MAX_ATTEMPTS}"
        )

        prompt = build_prompt(
            shot_map,
            local_events,
            feedback
        )

        prompt_path = (
            PROMPT_DIR /
            f"synthesis_attempt{attempt}.txt"
        )

        prompt_path.write_text(
            prompt,
            encoding="utf-8"
        )

        # Rough estimate only, not a tokenizer.
        estimated_tokens = round(
            len(prompt) / 4
        )

        print("Prompt characters:", len(prompt))
        print(
            "Estimated prompt tokens:",
            estimated_tokens
        )

        if (
            estimated_tokens
            + MAX_OUTPUT_TOKENS
            + 512
            > CONTEXT_LENGTH
        ):

            print(
                "WARNING: Estimated context "
                "budget is tight."
            )

        record = {
            "attempt": attempt,
            "timestamp_utc": utc_now(),
            "model": MODEL,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "context_length": CONTEXT_LENGTH,
            "max_output_tokens":
                MAX_OUTPUT_TOKENS,
            "prompt_characters": len(prompt),
            "estimated_prompt_tokens":
                estimated_tokens,
            "prompt_sha256":
                sha256(prompt_path),
            "dataset_sha256":
                sha256(DATASET_FILE),
            "local_events_sha256":
                sha256(LOCAL_EVENTS_FILE)
        }

        try:

            print(
                "Submitting global synthesis...",
                flush=True
            )

            result, elapsed = infer(
                prompt, schema
            )

            save_json(
                LOG_DIR /
                f"synthesis_attempt{attempt}_raw.json",
                result
            )

            prompt_tokens = result.get(
                "prompt_eval_count", 0
            )

            generated_tokens = result.get(
                "eval_count", 0
            )

            generation_seconds = (
                result.get("eval_duration", 0)
                / 1e9
            )

            total_tokens = (
                prompt_tokens + generated_tokens
            )

            record.update({
                "prompt_tokens": prompt_tokens,
                "generated_tokens":
                    generated_tokens,
                "total_tokens": total_tokens,
                "wall_clock_seconds":
                    round(elapsed, 3),
                "generation_seconds":
                    round(generation_seconds, 3),
                "tokens_per_second": round(
                    generated_tokens /
                    generation_seconds, 3
                ) if generation_seconds else 0,
                "completion_reason":
                    result.get("done_reason")
            })

            if result.get("done") is not True:

                raise ValueError(
                    "Incomplete model response."
                )

            if result.get("done_reason") == "length":

                raise ValueError(
                    "Output token limit reached. "
                    "Use shorter descriptions."
                )

            if total_tokens >= CONTEXT_LENGTH:

                raise ValueError(
                    "Context budget exhausted."
                )

          

            context = json.loads(
                result["response"]
            )

            # Validate structure and allowed values.
            validate_schema(context, schema)

            # Normalize redundant references.
            corrections = normalize_references(context)

            record["normalization_corrections"] = corrections

            record["duplicates_removed"] = sum(
                item["duplicates_removed"]
                for item in corrections
            )

            print(
                "Duplicate references removed:",
                record["duplicates_removed"]
            )

            for correction in corrections:

                print(
                    "NORMALIZED:",
                    correction["location"],
                    correction["field"],
                    correction["original"],
                    "->",
                    correction["normalized"]
                )

            # Preserve strict validation.
            validation = validate_context(
                context,
                schema,
                shot_map,
                local_events
            )

            validation["normalization_corrections"] = (
                corrections
            )

            validation["duplicates_removed"] = (
                record["duplicates_removed"]
            )



            attach_evidence(context, shot_map)

            record.update(validation)
            metrics.append(record)

            synthesis_seconds = round(
                time.perf_counter()
                - experiment_start,
                3
            )

            context["metadata"] = {
                "version": 2,
                "method":
                    "evidence_aware_hierarchical_synthesis",
                "model": MODEL,
                "created_utc": utc_now(),
                "source_shots": 71,
                "narrative_shots": 68,
                "source_duration_sec": 496.36,
                "local_event_count":
                    len(local_events),
                "dataset_sha256":
                    sha256(DATASET_FILE),
                "local_events_sha256":
                    sha256(LOCAL_EVENTS_FILE),
                "excluded_title_card_ids":
                    sorted(TITLE_IDS),
                "known_spoiler_shot_ids":
                    sorted(KNOWN_SPOILERS),
                "successful_attempt": attempt,
                "synthesis_wall_clock_seconds":
                    synthesis_seconds,
                "local_extraction_wall_clock_seconds":
                    local["total_wall_clock_seconds"],
                "combined_wall_clock_seconds":
                    round(
                        synthesis_seconds +
                        local[
                            "total_wall_clock_seconds"
                        ],
                        3
                    ),
                **validation
            }

            save_json(METRICS_FILE, metrics)
            save_json(OUTPUT_FILE, context)

            print()
            print("=" * 65)
            print("GLOBAL STORY CONTEXT V2 GENERATED")
            print("=" * 65)

            print("Title:", context["title"])
            print("Premise:", context["premise"])

            print(
                "Central conflict:",
                context["central_conflict"]
            )

            print()
            print("GLOBAL NARRATIVE EVENTS:")

            for event in context["major_events"]:

                print(
                    f"{event['event_id']} | "
                    f"{event['event_name']}"
                )

                print(
                    "  Role:",
                    event["narrative_role"]
                )

                print(
                    "  Evidence:",
                    event["supporting_shot_ids"]
                )

                print(
                    "  Risk:",
                    event["spoiler_risk"]
                )

                print(
                    "  Description:",
                    event["description"]
                )

            print()
            print("TRAILER STRATEGY:")

            for name in [
                "opening_hook",
                "conflict_establishment",
                "rising_tension",
                "ending_tease"
            ]:

                stage = context[
                    "trailer_strategy"
                ][name]

                print(
                    f"{name}: "
                    f"{stage['description']}"
                )

                print(
                    "  Evidence:",
                    stage["supporting_shot_ids"]
                )

            print()
            print("INFERENCE METRICS:")

            print("Prompt tokens:", prompt_tokens)

            print(
                "Generated tokens:",
                generated_tokens
            )

            print("Total tokens:", total_tokens)

            print(
                "Remaining context:",
                CONTEXT_LENGTH - total_tokens
            )

            print(
                "Synthesis seconds:",
                synthesis_seconds
            )

            print(
                "Combined V2 seconds:",
                context["metadata"][
                    "combined_wall_clock_seconds"
                ]
            )

            print(
                "Recovered evidence IDs:",
                validation[
                    "recovered_evidence_ids"
                ]
            )

            print(
                "Validation:",
                validation["validation_status"]
            )

            for warning in validation[
                "validation_warnings"
            ]:

                print("WARNING:", warning)

            print("Output:", OUTPUT_FILE)
            print("Metrics:", METRICS_FILE)

            print(
                "Human semantic review "
                "still required."
            )

            return

        except (
            ValueError,
            KeyError,
            TypeError,
            urllib.error.URLError,
            TimeoutError
        ) as error:

            feedback = str(error)

            record["validation_status"] = "failed"
            record["validation_error"] = feedback

            metrics.append(record)

            save_json(METRICS_FILE, metrics)

            print("FAILED:", feedback)

            if attempt < MAX_ATTEMPTS:

                print(
                    "Retrying with "
                    "validation feedback."
                )

    raise RuntimeError(
        "Global synthesis failed after "
        f"{MAX_ATTEMPTS} attempts."
    )


if __name__ == "__main__":
    main()
