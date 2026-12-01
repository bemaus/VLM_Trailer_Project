# Experimental Results

All five methods generated 54-second trailers
containing 12 clips.

## Computational Comparison

| Method | Duration-Weighted Relevance | Temporal Bins | Narrative Segments | High-Similarity Pairs |
|---|---:|---:|---:|---:|
| B1 | 4.206 | 7 | 7 | 2 |
| B2 | 4.743 | 6 | 7 | 3 |
| A1 | 7.991 | 5 | 5 | 11 |
| A2 | 7.935 | 5 | 5 | 11 |
| P1 | 7.765 | 7 | 6 | 8 |

## Proposed Method Compared with A1

- Retained 97.17% of duration-weighted relevance.
- Increased temporal bin coverage by 40%.
- Increased narrative segment coverage by 20%.
- Reduced high-similarity pair count by 27.27%.
- Reduced final-race screen-time concentration
  by approximately 42.44%.

## Interpretation

The proposed method achieved a balance between
model-derived relevance and temporal diversity.

The uniform baseline achieved lower redundancy
and greater narrative segment coverage than P1.

Redundancy reduction did not consistently improve
every similarity metric.

Model-derived relevance is not an independent
measure of trailer quality.

## Human Evaluation

A blinded questionnaire was used to evaluate
narrative coherence, character introduction,
central conflict, visual engagement, pacing,
repetition, suspense, and overall effectiveness.

One evaluator completed the experiment.

Results are exploratory. Individual ratings
are withheld from this public repository pending
privacy and publication review.

## Conclusion

AI can automate substantial portions of movie
trailer generation. Human supervision remains
important for caption accuracy, narrative
interpretation, spoiler boundaries, and creative
quality assurance.

The amount of human labor saved was not measured.
