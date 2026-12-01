
import importlib
import json

synthesis = importlib.import_module(
    "02c_synthesize_global_story_context"
)

shot_map, local_events, local = (
    synthesis.load_inputs()
)

schema = synthesis.build_schema(local_events)

print("=" * 65)
print("GLOBAL SYNTHESIS RESPONSE RECOVERY")
print("=" * 65)

raw_files = sorted(
    synthesis.LOG_DIR.glob(
        "synthesis_attempt*_raw.json"
    )
)

if not raw_files:
    raise FileNotFoundError(
        "No saved synthesis responses found."
    )

for path in raw_files:

    print()
    print("Reviewing:", path.name)

    try:

        raw = synthesis.load_json(path)

        if raw.get("done") is not True:
            raise ValueError(
                "Incomplete model response."
            )

        if raw.get("done_reason") == "length":
            raise ValueError(
                "Truncated model response."
            )

        total_tokens = (
            raw.get("prompt_eval_count", 0)
            + raw.get("eval_count", 0)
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
            correction["duplicates_removed"]
            for correction in corrections
        )

        print(
            "Duplicate references removed:",
            duplicates_removed
        )

        for correction in corrections:

            print(
                " ",
                correction["location"],
                correction["field"],
                correction["original"],
                "->",
                correction["normalized"]
            )

        validation = synthesis.validate_context(
            context,
            schema,
            shot_map,
            local_events
        )

        print(
            "Validation:",
            validation["validation_status"]
        )

        print(
            "Recovered evidence IDs:",
            validation["recovered_evidence_ids"]
        )

        print("RESPONSE RECOVERABLE")

    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError
    ) as error:

        print("FAILED:", error)

print()
print("=" * 65)
print("RECOVERY TEST COMPLETE")
print("No additional LLM inference performed.")
print("No final narrative outputs modified.")
print("=" * 65)
