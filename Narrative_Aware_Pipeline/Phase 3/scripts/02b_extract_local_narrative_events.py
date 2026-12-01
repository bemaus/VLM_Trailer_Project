
from pathlib import Path
from datetime import datetime, timezone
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

BATCH_DIR = PHASE3 / "data" / "narrative_batches"
SUMMARY_FILE = (
    PHASE3 / "outputs" / "narrative_batch_summary.json"
)

OUTPUT_DIR = PHASE3 / "outputs" / "local_narrative"
PROMPT_DIR = PHASE3 / "prompts" / "local_narrative"
LOG_DIR = PHASE3 / "logs" / "local_narrative"

COMBINED_FILE = (
    PHASE3 / "outputs" / "local_narrative_events.json"
)

METRICS_FILE = (
    PHASE3 / "logs" / "local_narrative_metrics.json"
)

for directory in [OUTPUT_DIR, PROMPT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL = "qwen2.5:7b"
TEMPERATURE = 0.1
SEED = 42
CONTEXT_LENGTH = 8192
MAX_OUTPUT_TOKENS = 2048
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 1800

EXPECTED_BATCHES = 7
EXPECTED_NARRATIVE_IDS = set(range(3, 71))
KNOWN_SPOILERS = {68, 69, 70}

NARRATIVE_ROLES = [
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


# ==========================================================
# UTILITIES
# ==========================================================

def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def seconds(value):
    return round(value / 1e9, 3)


# ==========================================================
# LOAD AND VALIDATE BATCHES
# ==========================================================

def load_batches():

    summary = load_json(SUMMARY_FILE)

    if summary["validation_status"] != "passed":
        raise ValueError(
            "Batch preparation has not passed validation."
        )

    source_path = ROOT / summary["source_dataset"]

    if sha256(source_path) != summary["dataset_sha256"]:
        raise ValueError(
            "Source dataset hash mismatch."
        )

    source_shots = {}

    with source_path.open(
        "r", encoding="utf-8-sig"
    ) as f:

        for line in f:
            if line.strip():
                shot = json.loads(line)
                source_shots[int(shot["shot_id"])] = shot

    batches = []
    covered_ids = []

    for entry in summary["batches"]:

        path = BATCH_DIR / entry["file"]
        batch = load_json(path)

        if batch["batch_id"] != entry["batch_id"]:
            raise ValueError("Batch ID mismatch.")

        if len(batch["shots"]) != entry["shot_count"]:
            raise ValueError("Batch shot count mismatch.")

        for shot in batch["shots"]:

            shot_id = int(shot["shot_id"])
            original = source_shots[shot_id]

            if shot["verified_caption"] != (
                original["verified_caption"]
            ):
                raise ValueError(
                    f"Caption mismatch for shot {shot_id}"
                )

            for field in ["start_sec", "end_sec"]:
                if float(shot[field]) != float(
                    original[field]
                ):
                    raise ValueError(
                        f"Timestamp mismatch: {shot_id}"
                    )

            if shot["spoiler_sensitive"] != (
                shot_id in KNOWN_SPOILERS
            ):
                raise ValueError(
                    f"Spoiler flag mismatch: {shot_id}"
                )

            covered_ids.append(shot_id)

        batch["source_file_sha256"] = sha256(path)

        batches.append(batch)

    if len(batches) != EXPECTED_BATCHES:
        raise ValueError("Unexpected batch count.")

    if covered_ids != sorted(EXPECTED_NARRATIVE_IDS):
        raise ValueError(
            "Missing, duplicate, or unordered shots."
        )

    return batches, summary


# ==========================================================
# STRUCTURED OUTPUT SCHEMA
# ==========================================================

STRING = {
    "type": "string",
    "minLength": 1
}


def object_schema(properties):

    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False
    }


def build_schema(batch):

    valid_ids = [
        shot["shot_id"]
        for shot in batch["shots"]
    ]

    evidence_schema = object_schema({
        "shot_id": {
            "type": "integer",
            "enum": valid_ids
        },
        "caption_excerpt": STRING
    })

    event_schema = object_schema({
        "event_name": STRING,
        "description": STRING,
        "narrative_role": {
            "type": "string",
            "enum": NARRATIVE_ROLES
        },
        "characters": {
            "type": "array",
            "maxItems": 6,
            "items": STRING
        },
        "evidence": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": evidence_schema
        },
        "emotional_tone": STRING,
        "spoiler_risk": {
            "type": "string",
            "enum": [
                "low",
                "medium",
                "high"
            ]
        },
        "interpretation": STRING
    })

    return object_schema({
        "batch_id": {
            "type": "integer",
            "enum": [batch["batch_id"]]
        },
        "batch_summary": STRING,
        "events": {
            "type": "array",
            "minItems": 2,
            "maxItems": 5,
            "items": event_schema
        },
        "continuity": object_schema({
            "opening_situation": STRING,
            "closing_situation": STRING,
            "unresolved_actions": {
                "type": "array",
                "maxItems": 4,
                "items": STRING
            }
        }),
        "uncertainties": {
            "type": "array",
            "maxItems": 5,
            "items": STRING
        }
    })


# ==========================================================
# PROMPT CONSTRUCTION
# ==========================================================

def build_prompt(batch, feedback=None):

    lines = []

    for shot in batch["shots"]:

        spoiler = (
            " [KNOWN_SPOILER]"
            if shot["spoiler_sensitive"]
            else ""
        )

        lines.append(
            f"Shot {shot['shot_id']:03d} | "
            f"{shot['start_sec']:.2f}-"
            f"{shot['end_sec']:.2f}s"
            f"{spoiler} | "
            f"{shot['verified_caption']}"
        )

    inventory = "\n".join(lines)

    prompt = f"""
You are a visual narrative analysis system.

Analyze ONLY the supplied chronological batch of
human-reviewed keyframe captions from an animated film.

Batch ID: {batch['batch_id']}
Shot count: {batch['shot_count']}
First shot: {batch['first_shot_id']}
Last shot: {batch['last_shot_id']}

TASK:

Identify two to five distinct local narrative events.

RULES:

1. Use only the captions supplied in this batch.

2. Do not use outside knowledge of the film or fable.

3. Do not invent dialogue, actions, relationships,
   motivations, or outcomes.

4. Describe observed actions in the description field.
   Place inferred narrative meaning in interpretation.

5. If an interpretation is uncertain, say so.

6. Every event must cite one to five relevant shots.
   Never cite shots outside this batch.

7. Each caption_excerpt must be an exact, contiguous
   substring copied from the corresponding caption.

8. Use different evidence for distinct events where
   appropriate. Do not repeat all shot IDs.

9. Order events chronologically.

10. Any event containing a KNOWN_SPOILER shot must
    have high spoiler risk.

11. Explicitly include important actions and changes
    in setting, even when they appear secondary to
    the main narrative.

12. Do not assume that a resting character is asleep
    unless the supplied evidence establishes this.

13. Do not assume that a single keyframe captures
    everything occurring during the shot.

14. Do not infer events outside the batch.

15. Describe the opening and closing situations
    to support later cross-batch synthesis.

16. Keep each description and interpretation concise.

17. Return only the structured JSON object.

VERIFIED SHOT CAPTIONS:

{inventory}

END OF BATCH.

Generate the local narrative analysis.
""".strip()

    if feedback:

        prompt += (
            "\n\nVALIDATION FEEDBACK FROM PREVIOUS ATTEMPT:\n"
            + feedback
            + "\nCorrect these issues in the new response."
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
# GENERIC SCHEMA VALIDATION
# ==========================================================

def validate_schema(value, schema, path="root"):

    expected = schema["type"]

    if expected == "object":

        if not isinstance(value, dict):
            raise ValueError(
                f"{path}: expected object"
            )

        required = set(schema["required"])
        actual = set(value)

        if required - actual:
            raise ValueError(
                f"{path}: missing fields "
                f"{required - actual}"
            )

        if schema.get("additionalProperties") is False:

            extra = actual - set(schema["properties"])

            if extra:
                raise ValueError(
                    f"{path}: unexpected fields {extra}"
                )

        for key, child_schema in (
            schema["properties"].items()
        ):

            if key in value:
                validate_schema(
                    value[key],
                    child_schema,
                    f"{path}.{key}"
                )

    elif expected == "array":

        if not isinstance(value, list):
            raise ValueError(
                f"{path}: expected array"
            )

        if len(value) < schema.get("minItems", 0):
            raise ValueError(
                f"{path}: insufficient items"
            )

        if len(value) > schema.get(
            "maxItems", float("inf")
        ):
            raise ValueError(
                f"{path}: too many items"
            )

        for index, item in enumerate(value):

            validate_schema(
                item,
                schema["items"],
                f"{path}[{index}]"
            )

    elif expected == "string":

        if not isinstance(value, str):
            raise ValueError(
                f"{path}: expected string"
            )

        if len(value.strip()) < schema.get(
            "minLength", 0
        ):
            raise ValueError(
                f"{path}: empty string"
            )

    elif expected == "integer":

        if type(value) is not int:
            raise ValueError(
                f"{path}: expected integer"
            )

    if "enum" in schema and value not in schema["enum"]:

        raise ValueError(
            f"{path}: invalid value {value!r}"
        )


# ==========================================================
# EVIDENCE AND SPOILER VALIDATION
# ==========================================================

def validate_analysis(analysis, batch, schema):

    validate_schema(analysis, schema)

    shot_map = {
        shot["shot_id"]: shot
        for shot in batch["shots"]
    }

    covered_ids = set()
    event_positions = []
    warnings = []

    for event in analysis["events"]:

        event_ids = []

        for evidence in event["evidence"]:

            shot_id = evidence["shot_id"]

            if shot_id not in shot_map:
                raise ValueError(
                    f"Out-of-batch shot: {shot_id}"
                )

            caption = shot_map[shot_id][
                "verified_caption"
            ]

            excerpt = evidence[
                "caption_excerpt"
            ].strip()

            if excerpt not in caption:
                raise ValueError(
                    f"Shot {shot_id}: caption excerpt "
                    "is not an exact source substring."
                )

            event_ids.append(shot_id)

        if len(event_ids) != len(set(event_ids)):
            raise ValueError(
                f"Duplicate evidence IDs in "
                f"{event['event_name']}"
            )

        if set(event_ids) & KNOWN_SPOILERS:

            if event["spoiler_risk"] != "high":
                raise ValueError(
                    "Known spoiler incorrectly rated "
                    f"in {event['event_name']}"
                )

        event_positions.append(min(event_ids))
        covered_ids.update(event_ids)

    if event_positions != sorted(event_positions):
        raise ValueError(
            "Events are not chronologically ordered."
        )

    missing_spoilers = (
        set(batch["known_spoiler_shot_ids"])
        - covered_ids
    )

    if missing_spoilers:
        raise ValueError(
            f"Known spoiler shots omitted: "
            f"{sorted(missing_spoilers)}"
        )

    coverage = round(
        100 * len(covered_ids) / len(shot_map),
        2
    )

    if coverage < 50:

        warnings.append(
            "Less than 50% of batch shots were "
            "cited as representative evidence."
        )

    return {
        "validation_status": (
            "passed_with_warnings"
            if warnings else "passed"
        ),
        "evidence_shot_ids": sorted(covered_ids),
        "uncited_shot_ids": sorted(
            set(shot_map) - covered_ids
        ),
        "evidence_coverage_percent": coverage,
        "validation_warnings": warnings,
        "requires_semantic_review": True
    }


# ==========================================================
# PROCESS INDIVIDUAL BATCH
# ==========================================================

def process_batch(batch, all_metrics):

    batch_id = batch["batch_id"]
    prefix = f"batch_{batch_id:02d}"

    schema = build_schema(batch)

    feedback = None

    print()
    print("-" * 65)
    print(
        f"BATCH {batch_id:02d} | "
        f"SHOTS {batch['first_shot_id']:03d}-"
        f"{batch['last_shot_id']:03d}"
    )
    print("-" * 65)

    for attempt in range(1, MAX_ATTEMPTS + 1):

        print(
            f"Attempt {attempt}/{MAX_ATTEMPTS}...",
            flush=True
        )

        prompt = build_prompt(batch, feedback)

        prompt_path = (
            PROMPT_DIR /
            f"{prefix}_attempt{attempt}.txt"
        )

        prompt_path.write_text(
            prompt,
            encoding="utf-8"
        )

        request_schema_path = (
            LOG_DIR /
            f"{prefix}_attempt{attempt}_schema.json"
        )

        save_json(request_schema_path, schema)

        metrics = {
            "batch_id": batch_id,
            "attempt": attempt,
            "timestamp_utc": utc_now(),
            "model": MODEL,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "context_length": CONTEXT_LENGTH,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "batch_sha256":
                batch["source_file_sha256"],
            "prompt_sha256": sha256(prompt_path),
            "validation_status": "pending"
        }

        try:

            result, elapsed = infer(prompt, schema)

            raw_path = (
                LOG_DIR /
                f"{prefix}_attempt{attempt}_raw.json"
            )

            save_json(raw_path, result)

            prompt_tokens = result.get(
                "prompt_eval_count", 0
            )

            output_tokens = result.get(
                "eval_count", 0
            )

            eval_duration = result.get(
                "eval_duration", 0
            )

            metrics.update({
                "prompt_tokens": prompt_tokens,
                "generated_tokens": output_tokens,
                "total_tokens":
                    prompt_tokens + output_tokens,
                "wall_clock_seconds":
                    round(elapsed, 3),
                "prompt_processing_seconds":
                    seconds(result.get(
                        "prompt_eval_duration", 0
                    )),
                "generation_seconds":
                    seconds(eval_duration),
                "tokens_per_second": round(
                    output_tokens /
                    (eval_duration / 1e9), 3
                ) if eval_duration else 0,
                "completion_reason":
                    result.get("done_reason")
            })

            if result.get("done") is not True:
                raise ValueError(
                    "Incomplete inference response."
                )

            if result.get("done_reason") == "length":
                raise ValueError(
                    "Output token limit reached. "
                    "Use shorter descriptions and "
                    "fewer representative citations."
                )

            if (
                prompt_tokens + output_tokens
                >= CONTEXT_LENGTH
            ):
                raise ValueError(
                    "Context budget exhausted."
                )

            analysis = json.loads(result["response"])

            validation = validate_analysis(
                analysis,
                batch,
                schema
            )

            # Derive evidence IDs and temporal ranges
            # programmatically instead of trusting the LLM.

            shot_map = {
                shot["shot_id"]: shot
                for shot in batch["shots"]
            }

            for index, event in enumerate(
                analysis["events"], start=1
            ):

                ids = sorted(
                    evidence["shot_id"]
                    for evidence in event["evidence"]
                )

                event["event_id"] = (
                    f"B{batch_id:02d}_E{index:02d}"
                )

                event["supporting_shot_ids"] = ids

                event["evidence_start_sec"] = min(
                    shot_map[s]["start_sec"]
                    for s in ids
                )

                event["evidence_end_sec"] = max(
                    shot_map[s]["end_sec"]
                    for s in ids
                )

                event["contains_known_spoiler"] = bool(
                    set(ids) & KNOWN_SPOILERS
                )

            analysis["metadata"] = {
                "model": MODEL,
                "batch_id": batch_id,
                "first_shot_id":
                    batch["first_shot_id"],
                "last_shot_id":
                    batch["last_shot_id"],
                "start_sec": batch["start_sec"],
                "end_sec": batch["end_sec"],
                "known_spoiler_shot_ids":
                    batch["known_spoiler_shot_ids"],
                "successful_attempt": attempt,
                **validation
            }

            save_json(
                OUTPUT_DIR / f"{prefix}_events.json",
                analysis
            )

            metrics.update(validation)

            all_metrics.append(metrics)

            save_json(METRICS_FILE, all_metrics)

            print(
                "Summary:",
                analysis["batch_summary"]
            )

            for event in analysis["events"]:

                print(
                    f"  {event['event_id']} | "
                    f"{event['event_name']}"
                )

                print(
                    "    Role:",
                    event["narrative_role"]
                )

                print(
                    "    Evidence:",
                    event["supporting_shot_ids"]
                )

                print(
                    "    Spoiler risk:",
                    event["spoiler_risk"]
                )

            print(
                "Evidence coverage:",
                validation[
                    "evidence_coverage_percent"
                ],
                "%"
            )

            print(
                "Inference time:",
                metrics["wall_clock_seconds"],
                "seconds"
            )

            print(
                "Validation:",
                validation["validation_status"]
            )

            return analysis

        except (
            ValueError,
            KeyError,
            TypeError,
            urllib.error.URLError,
            TimeoutError
        ) as error:

            feedback = str(error)

            if isinstance(
                error, urllib.error.HTTPError
            ):

                feedback += ": " + error.read().decode(
                    "utf-8", errors="replace"
                )

            metrics["validation_status"] = "failed"
            metrics["validation_error"] = feedback

            all_metrics.append(metrics)

            save_json(METRICS_FILE, all_metrics)

            print("FAILED:", feedback)

            if attempt < MAX_ATTEMPTS:
                print("Retrying with validation feedback.")

    raise RuntimeError(
        f"Batch {batch_id:02d} failed after "
        f"{MAX_ATTEMPTS} attempts."
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 65)
    print("PHASE 3: LOCAL NARRATIVE EVENT EXTRACTION")
    print("=" * 65)

    batches, summary = load_batches()

    print("Model:", MODEL)
    print("Total batches:", len(batches))
    print("Narrative shots:", 68)
    print("Context length:", CONTEXT_LENGTH)
    print("Maximum output tokens:", MAX_OUTPUT_TOKENS)
    print("Dataset integrity: PASSED")

    # Prevent an old combined result from being
    # mistaken for a successful new experiment.

    if COMBINED_FILE.exists():
        raise FileExistsError(
            "Combined results already exist. "
            "Archive them before starting a new run."
        )

    all_metrics = []
    analyses = []

    save_json(METRICS_FILE, all_metrics)

    started = time.perf_counter()

    for batch in batches:

        analysis = process_batch(
            batch,
            all_metrics
        )

        analyses.append(analysis)

    total_elapsed = round(
        time.perf_counter() - started,
        3
    )

    all_events = [
        event
        for analysis in analyses
        for event in analysis["events"]
    ]

    evidence_ids = sorted({
        shot_id
        for event in all_events
        for shot_id in event["supporting_shot_ids"]
    })

    successful_attempts = [
        item for item in all_metrics
        if item["validation_status"] in {
            "passed",
            "passed_with_warnings"
        }
    ]

    combined = {
        "phase": "3.3.5d",
        "method":
            "hierarchical_local_narrative_extraction",
        "created_utc": utc_now(),
        "model": MODEL,
        "dataset_sha256":
            summary["dataset_sha256"],
        "total_batches": len(analyses),
        "total_narrative_shots": 68,
        "total_events": len(all_events),
        "known_spoiler_shot_ids":
            sorted(KNOWN_SPOILERS),
        "excluded_title_card_ids": [1, 2, 71],
        "evidence_shot_ids": evidence_ids,
        "evidence_coverage_percent": round(
            100 * len(evidence_ids) / 68,
            2
        ),
        "total_inference_attempts":
            len(all_metrics),
        "successful_batches":
            len(successful_attempts),
        "failed_attempts":
            len(all_metrics) -
            len(successful_attempts),
        "total_prompt_tokens": sum(
            item.get("prompt_tokens", 0)
            for item in all_metrics
        ),
        "total_generated_tokens": sum(
            item.get("generated_tokens", 0)
            for item in all_metrics
        ),
        "total_wall_clock_seconds":
            total_elapsed,
        "validation_status": (
            "passed_with_warnings"
            if any(
                a["metadata"]["validation_warnings"]
                for a in analyses
            )
            else "passed"
        ),
        "requires_semantic_review": True,
        "batches": analyses
    }

    save_json(COMBINED_FILE, combined)

    print()
    print("=" * 65)
    print("LOCAL NARRATIVE EXTRACTION COMPLETE")
    print("=" * 65)

    print("Successful batches:", len(analyses))
    print("Total narrative events:", len(all_events))
    print("Total inference attempts:", len(all_metrics))

    print(
        "Evidence coverage:",
        combined["evidence_coverage_percent"],
        "%"
    )

    print(
        "Total execution time:",
        total_elapsed,
        "seconds"
    )

    print(
        "Validation:",
        combined["validation_status"]
    )

    print("Combined output:", COMBINED_FILE)
    print("Inference metrics:", METRICS_FILE)
    print("Human semantic review still required.")


if __name__ == "__main__":
    main()

