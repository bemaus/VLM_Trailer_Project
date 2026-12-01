
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import time
import urllib.request
import urllib.error

# ==========================================================
# Project configuration
# ==========================================================

ROOT = Path(__file__).resolve().parents[2]
PHASE3 = ROOT / "Phase 3"

DATA_DIR = PHASE3 / "data"
OUTPUT_DIR = PHASE3 / "outputs"
PROMPT_DIR = PHASE3 / "prompts"
LOG_DIR = PHASE3 / "logs"

for directory in [OUTPUT_DIR, PROMPT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "phase3_narrative_dataset.jsonl"

OUTPUT_FILE = OUTPUT_DIR / "story_context.json"
PROMPT_FILE = PROMPT_DIR / "story_context_prompt.txt"
RAW_RESPONSE_FILE = LOG_DIR / "story_context_raw_response.json"
METRICS_FILE = LOG_DIR / "story_context_metrics.json"

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL = "qwen2.5:7b"
TEMPERATURE = 0.1
SEED = 42
CONTEXT_LENGTH = 8192
MAX_OUTPUT_TOKENS = 4096
TIMEOUT_SECONDS = 1800

EXPECTED_SHOTS = 71

# ==========================================================
# Load and validate dataset
# ==========================================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        shots = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    shots.sort(key=lambda shot: shot["shot_id"])

    expected_ids = list(range(1, EXPECTED_SHOTS + 1))
    actual_ids = [shot["shot_id"] for shot in shots]

    if actual_ids != expected_ids:
        raise ValueError("Unexpected or duplicate shot IDs.")

    for shot in shots:
        if not shot["verified_caption"].strip():
            raise ValueError(
                f"Missing verified caption: {shot['shot_id']}"
            )

    return shots


# ==========================================================
# Structured output schema
# ==========================================================

STRING = {"type": "string", "minLength": 1}

SHOT_IDS = {
    "type": "array",
    "minItems": 1,
    "uniqueItems": True,
    "items": {
        "type": "integer",
        "minimum": 1,
        "maximum": EXPECTED_SHOTS
    }
}

STRING_LIST = {
    "type": "array",
    "items": STRING
}


def object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False
    }


EVENT_SCHEMA = object_schema({
    "event": STRING,
    "description": STRING,
    "supporting_shot_ids": SHOT_IDS,
    "spoiler_risk": {
        "type": "string",
        "enum": ["low", "medium", "high"]
    }
})

CHARACTER_SCHEMA = object_schema({
    "name": STRING,
    "role": STRING,
    "motivation": STRING,
    "supporting_shot_ids": SHOT_IDS
})

STAGE_SCHEMA = object_schema({
    "description": STRING,
    "supporting_shot_ids": SHOT_IDS
})

SCHEMA = object_schema({
    "title": STRING,
    "premise": STRING,
    "central_conflict": STRING,
    "characters": {
        "type": "array",
        "minItems": 1,
        "items": CHARACTER_SCHEMA
    },
    "major_events": {
        "type": "array",
        "minItems": 3,
        "maxItems": 8,
        "items": EVENT_SCHEMA
    },
    "story_structure": object_schema({
        "setup": STAGE_SCHEMA,
        "rising_action": STAGE_SCHEMA,
        "climax": STAGE_SCHEMA,
        "resolution": STAGE_SCHEMA
    }),
    "themes": STRING_LIST,
    "emotional_progression": STRING_LIST,
    "spoiler_sensitive_events": {
        "type": "array",
        "items": EVENT_SCHEMA
    },
    "trailer_strategy": object_schema({
        "opening_hook": STRING,
        "conflict_establishment": STRING,
        "rising_tension": STRING,
        "ending_tease": STRING,
        "events_to_avoid": STRING_LIST
    }),
    "uncertainties": STRING_LIST
})


# ==========================================================
# Construct chronological scene inventory
# ==========================================================

def build_inventory(shots):

    lines = []

    for shot in shots:

        tags = []

        if shot["is_title_card"]:
            tags.append("TITLE_CARD")

        if shot["spoiler_sensitive"]:
            tags.append("KNOWN_SPOILER")

        tag_text = (
            " [" + ", ".join(tags) + "]"
            if tags else ""
        )

        line = (
            f"Shot {shot['shot_id']:03d} | "
            f"{shot['start_sec']:.2f}-"
            f"{shot['end_sec']:.2f}s"
            f"{tag_text} | "
            f"{shot['verified_caption']}"
        )

        lines.append(line)

    return "\n".join(lines)


# ==========================================================
# Build narrative reasoning prompt
# ==========================================================

def build_prompt(shots):

    inventory = build_inventory(shots)

    return f"""
You are a film narrative analysis system.

Analyze the supplied chronological shot inventory from
the animated short film The Tortoise and the Hare.

Your analysis will be used by an automated,
narrative-aware movie trailer generation system.

SOURCE INFORMATION:
- Total shots: {len(shots)}
- Source duration: {shots[-1]['end_sec']:.2f} seconds
- Evidence: human-reviewed keyframe descriptions
- Shots are listed in chronological order

INSTRUCTIONS:

1. Base your analysis on the supplied shot descriptions.
2. Do not invent dialogue, actions, characters, or events.
3. Do not substitute general knowledge of the original
   fable for evidence from this specific film.
4. Distinguish directly observed events from inferred
   character motivations.
5. If motivation cannot be established, state that it
   is uncertain.
6. Identify the central premise, conflict, characters,
   major events, themes, and emotional progression.
7. Provide valid supporting shot IDs for every major
   event, character, and story-structure stage.
8. List major events in chronological order.
9. Treat KNOWN_SPOILER annotations as established
   exclusions from future trailer selection.
10. Identify additional potential spoilers when
    supported by the supplied evidence.
11. Recommend a trailer strategy that establishes the
    premise and conflict without revealing the winner.
12. Treat title cards as production material rather
    than narrative events.
13. Record limitations and uncertainties.
14. Do not assume that a single keyframe captures
    everything occurring within a shot.
15. Return only the requested structured JSON object.

Keep the response concise. Use approximately 5 to 7
major events and short descriptions. Prefer a few
strong supporting shot IDs for each event.

VERIFIED CHRONOLOGICAL SHOT INVENTORY:

{inventory}

END OF SHOT INVENTORY.

Generate the structured global narrative analysis.
""".strip()


# ==========================================================
# Submit request to Ollama
# ==========================================================

def generate_story_context(prompt):

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "format": SCHEMA,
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

    print("Submitting narrative analysis to Ollama...")
    print("Model:", MODEL)
    print("Context window:", CONTEXT_LENGTH)
    print("Maximum output tokens:", MAX_OUTPUT_TOKENS)
    print("Waiting for model response...")
    print(flush=True)

    started = time.perf_counter()

    try:
        with urllib.request.urlopen(
            request,
            timeout=TIMEOUT_SECONDS
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:

        details = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Ollama HTTP error {error.code}: {details}"
        ) from error

    except urllib.error.URLError as error:

        raise RuntimeError(
            f"Cannot connect to Ollama: {error}"
        ) from error

    elapsed = time.perf_counter() - started

    return result, elapsed


# ==========================================================
# Validate structured output
# ==========================================================

def validate_schema(value, schema, path="root"):

    expected = schema["type"]

    if expected == "object":

        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected object")

        properties = schema["properties"]

        missing = set(schema["required"]) - set(value)

        if missing:
            raise ValueError(
                f"{path}: missing fields {missing}"
            )

        if schema.get("additionalProperties") is False:
            extra = set(value) - set(properties)

            if extra:
                raise ValueError(
                    f"{path}: unexpected fields {extra}"
                )

        for key, child_schema in properties.items():
            if key in value:
                validate_schema(
                    value[key],
                    child_schema,
                    f"{path}.{key}"
                )

    elif expected == "array":

        if not isinstance(value, list):
            raise ValueError(f"{path}: expected array")

        if len(value) < schema.get("minItems", 0):
            raise ValueError(f"{path}: too few items")

        if len(value) > schema.get("maxItems", float("inf")):
            raise ValueError(f"{path}: too many items")

        if schema.get("uniqueItems"):
            encoded = [
                json.dumps(item, sort_keys=True)
                for item in value
            ]

            if len(encoded) != len(set(encoded)):
                raise ValueError(f"{path}: duplicate items")

        for index, item in enumerate(value):
            validate_schema(
                item,
                schema["items"],
                f"{path}[{index}]"
            )

    elif expected == "string":

        if not isinstance(value, str):
            raise ValueError(f"{path}: expected string")

        if len(value.strip()) < schema.get("minLength", 0):
            raise ValueError(f"{path}: empty string")

        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path}: invalid category")

    elif expected == "integer":

        if type(value) is not int:
            raise ValueError(f"{path}: expected integer")

        if value < schema.get("minimum", float("-inf")):
            raise ValueError(f"{path}: below minimum")

        if value > schema.get("maximum", float("inf")):
            raise ValueError(f"{path}: above maximum")


def validate_context(context, shots):

    validate_schema(context, SCHEMA)

    warnings = []

    valid_ids = {
        shot["shot_id"] for shot in shots
    }

    title_ids = {
        shot["shot_id"]
        for shot in shots
        if shot["is_title_card"]
    }

    known_spoilers = {
        shot["shot_id"]
        for shot in shots
        if shot["spoiler_sensitive"]
    }

    event_positions = []

    for event in context["major_events"]:

        ids = event["supporting_shot_ids"]

        if not set(ids).issubset(valid_ids):
            raise ValueError("Invalid event shot IDs")

        if set(ids) & title_ids:
            warnings.append(
                f"Title card referenced by event: "
                f"{event['event']}"
            )

        event_positions.append(min(ids))

        if (
            set(ids) & known_spoilers
            and event["spoiler_risk"] != "high"
        ):
            warnings.append(
                f"Known spoiler not rated high risk: "
                f"{event['event']}"
            )

    if event_positions != sorted(event_positions):
        warnings.append(
            "Major events may not be chronological."
        )

    identified_spoilers = set()

    for event in context["spoiler_sensitive_events"]:
        identified_spoilers.update(
            event["supporting_shot_ids"]
        )

    missing_spoilers = (
        known_spoilers - identified_spoilers
    )

    if missing_spoilers:
        warnings.append(
            "Known spoiler shots not explicitly cited "
            f"in spoiler events: {sorted(missing_spoilers)}"
        )

    return warnings


# ==========================================================
# Utility functions
# ==========================================================

def save_json(path, data):

    with path.open("w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def seconds(nanoseconds):
    return round(nanoseconds / 1e9, 3)


# ==========================================================
# Main execution
# ==========================================================

def main():

    print("=" * 65)
    print("PHASE 3: GLOBAL STORY CONTEXT GENERATION")
    print("=" * 65)

    shots = load_dataset()

    print("Loaded shots:", len(shots))
    print(
        "Source duration:",
        shots[-1]["end_sec"],
        "seconds"
    )

    prompt = build_prompt(shots)

    PROMPT_FILE.write_text(
        prompt,
        encoding="utf-8"
    )

    print("Prompt characters:", len(prompt))
    print("Saved prompt:", PROMPT_FILE)
    print()

    result, elapsed = generate_story_context(prompt)

    # Preserve raw output even if validation fails.
    save_json(RAW_RESPONSE_FILE, result)

    prompt_tokens = result.get("prompt_eval_count", 0)
    output_tokens = result.get("eval_count", 0)

    eval_duration = result.get("eval_duration", 0)

    tokens_per_second = (
        output_tokens / (eval_duration / 1e9)
        if eval_duration else 0
    )

    metrics = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": MODEL,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "context_length": CONTEXT_LENGTH,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "input_shots": len(shots),
        "dataset_sha256": sha256(INPUT_FILE),
        "prompt_sha256": sha256(PROMPT_FILE),
        "prompt_characters": len(prompt),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "wall_clock_seconds": round(elapsed, 3),
        "total_inference_seconds": seconds(
            result.get("total_duration", 0)
        ),
        "model_load_seconds": seconds(
            result.get("load_duration", 0)
        ),
        "prompt_processing_seconds": seconds(
            result.get("prompt_eval_duration", 0)
        ),
        "generation_seconds": seconds(eval_duration),
        "tokens_per_second": round(
            tokens_per_second, 3
        ),
        "completion_reason": result.get("done_reason"),
        "validation_status": "pending"
    }

    save_json(METRICS_FILE, metrics)

    try:

        if result.get("done") is not True:
            raise ValueError("Incomplete model response")

        if result.get("done_reason") == "length":
            raise ValueError(
                "Output token limit reached. "
                "Review the saved raw response."
            )

        if prompt_tokens + output_tokens >= CONTEXT_LENGTH:
            raise ValueError(
                "Context budget exhausted. "
                "Review token usage."
            )

        context = json.loads(result["response"])

        warnings = validate_context(context, shots)

    except (ValueError, KeyError, TypeError) as error:

        metrics["validation_status"] = "failed"
        metrics["validation_error"] = str(error)

        save_json(METRICS_FILE, metrics)

        raise

    # Preserve human spoiler exclusions independently
    # of any LLM-generated annotations.
    known_spoilers = [
        shot["shot_id"]
        for shot in shots
        if shot["spoiler_sensitive"]
    ]

    context["metadata"] = {
        "model": MODEL,
        "source_shots": len(shots),
        "source_duration_sec": shots[-1]["end_sec"],
        "known_spoiler_shot_ids": known_spoilers,
        "validation_warnings": warnings,
        "requires_semantic_review": True
    }

    save_json(OUTPUT_FILE, context)

    metrics["validation_status"] = (
        "passed_with_warnings"
        if warnings else "passed"
    )

    metrics["validation_warnings"] = warnings

    save_json(METRICS_FILE, metrics)

    # ======================================================
    # Display results
    # ======================================================

    print()
    print("=" * 65)
    print("GLOBAL STORY CONTEXT GENERATED")
    print("=" * 65)

    print()
    print("TITLE:", context["title"])
    print()
    print("PREMISE:", context["premise"])
    print()
    print("CENTRAL CONFLICT:", context["central_conflict"])

    print()
    print("CHARACTERS:")

    for character in context["characters"]:
        print(
            f"  - {character['name']}: "
            f"{character['role']}"
        )

    print()
    print("MAJOR NARRATIVE EVENTS:")

    for index, event in enumerate(
        context["major_events"], start=1
    ):

        print(f"  {index}. {event['event']}")

        print(
            "     Supporting shots:",
            event["supporting_shot_ids"]
        )

        print(
            "     Spoiler risk:",
            event["spoiler_risk"]
        )

    print()
    print("THEMES:", ", ".join(context["themes"]))

    print()
    print("INFERENCE PERFORMANCE:")

    print("  Prompt tokens:", prompt_tokens)
    print("  Generated tokens:", output_tokens)

    print(
        "  Total tokens:",
        metrics["total_tokens"]
    )

    print(
        "  Wall-clock seconds:",
        metrics["wall_clock_seconds"]
    )

    print(
        "  Tokens per second:",
        metrics["tokens_per_second"]
    )

    print(
        "  Completion reason:",
        metrics["completion_reason"]
    )

    print()
    print("VALIDATION:", metrics["validation_status"])
    print("Warnings:", len(warnings))

    for warning in warnings:
        print("  WARNING:", warning)

    print()
    print("GENERATED FILES:")
    print(" ", OUTPUT_FILE)
    print(" ", PROMPT_FILE)
    print(" ", RAW_RESPONSE_FILE)
    print(" ", METRICS_FILE)

    print()
    print("Structural validation complete.")
    print("Human semantic review is still required.")


if __name__ == "__main__":
    main()

