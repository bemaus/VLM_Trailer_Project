
import csv
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PHASE2 = Path(__file__).resolve().parents[1]
INPUT = PHASE2 / "outputs" / "phase2_scene_descriptions.csv"
OUTPUT = PHASE2 / "outputs" / "phase2_caption_validation.csv"

SIMILARITY_THRESHOLD = 0.45

with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

originals = [r["original_caption"] for r in rows]
generated = [r["vlm_caption"] for r in rows]

print("Loading sentence embedding model...")
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Encoding captions...")
original_vectors = model.encode(
    originals, normalize_embeddings=True
)
generated_vectors = model.encode(
    generated, normalize_embeddings=True
)

similarities = np.sum(
    original_vectors * generated_vectors, axis=1
)

for row, similarity in zip(rows, similarities):
    score = float(similarity)
    row["semantic_similarity"] = round(score, 4)
    row["validation_status"] = (
        "review"
        if score < SIMILARITY_THRESHOLD
        or str(row["requires_review"]).lower() == "true"
        else "candidate_ok"
    )

rows.sort(key=lambda r: float(r["semantic_similarity"]))

fields = list(rows[0].keys())

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

review = [r for r in rows if r["validation_status"] == "review"]

print(f"\nTotal captions: {len(rows)}")
print(f"Flagged for review: {len(review)}")
print(f"Other candidates: {len(rows) - len(review)}")
print("\nLowest similarity shots:")

for row in rows[:10]:
    print(
        f"Shot {row['shot_id']:>2} | "
        f"Similarity: {row['semantic_similarity']:.4f}"
    )

print(f"\nSaved: {OUTPUT}")
