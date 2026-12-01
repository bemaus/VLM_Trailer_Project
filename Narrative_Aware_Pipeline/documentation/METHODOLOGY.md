# Experimental Methodology

## 1. Dataset

Source film: The Tortoise and the Hare (1935).

- 71 total shots
- 68 narrative shots
- 65 trailer-eligible shots
- Excluded shots: 1, 2, 68, 69, 70, 71
- 12 clips per trailer
- Target trailer duration: 54 seconds
- Minimum clip duration: 2 seconds
- Maximum clip duration: 6 seconds

## 2. Visual Understanding

Model:
HuggingFaceTB/SmolVLM2-500M-Video-Instruct

Visual captions were generated from representative
keyframes and subsequently reviewed for accuracy.

Human verification was used to correct inaccurate
captions and reduce visual hallucinations.

## 3. Narrative Reasoning

Model: Qwen2.5 7B Instruct
Runtime: Ollama
Quantization: Q4_K_M
Temperature: 0.1
Random seed: 42
Context window: 8192 tokens

The model assigned narrative roles and scene-level
scores using the verified captions and chronological
story context.

Three story-context approaches were investigated.
The third approach used temporally constrained
narrative reconciliation.

Generated story summaries were treated as provisional
rather than ground-truth narrative annotations.

## 4. Weighted Scene Relevance

S = 0.35N + 0.35V + 0.20E + 0.10C - 0.50P

Where:

- N = Narrative importance
- V = Estimated visual impact
- E = Emotional significance
- C = Character relevance
- P = Spoiler risk

The weights are heuristic parameters, not learned
or optimized model parameters.

## 5. Multimodal Redundancy

Model: openai/clip-vit-base-patch32

Each eligible shot is represented by normalized
512-dimensional image and text embeddings.

Combined similarity:

R(i,j) = 0.60 max(V(i,j),0) + 0.40 max(T(i,j),0)

Where V and T represent image and text cosine
similarity respectively.

Redundancy threshold: 0.85
Penalty coefficient: 2.0

Normalized redundancy:

R*(i,j) = max(0,(R(i,j)-0.85)/0.15)

## 6. Temporal Diversity

The eligible timeline was divided into seven
equal-width temporal bins.

A bonus of 2.0 was assigned when a candidate
represented a previously uncovered temporal bin.

The proposed selection objective was:

Adjusted score = Base relevance
                 - Redundancy penalty
                 + Temporal diversity bonus

Temporal diversity was a soft incentive rather
than a hard coverage constraint.

## 7. Experimental Methods

B1: Uniform temporal sampling.

B2: CLIP image-to-text semantic relevance using
six general movie-trailer prompts.

A1: Weighted narrative relevance.

A2: Weighted narrative relevance with
multimodal redundancy reduction.

P1: Weighted narrative relevance with
redundancy reduction and temporal diversity.

The corrected uniform baseline uses ordered
dynamic programming to satisfy duration feasibility.

Use 06b_select_baseline_scenes_v2.py rather than
the archived initial baseline implementation.

## 8. Trailer Assembly

FFmpeg was used for frame-aligned extraction
and chronological concatenation.

- Resolution: 636 x 480
- Frame rate: 25 FPS
- Frames per trailer: 1350
- Duration: 54 seconds
- Video codec: H.264
- Audio codec: AAC
- Original source audio
- Straight-cut transitions

All five generated trailers passed technical
validation and decoding checks.

## 9. Evaluation

Computational metrics:

- Duration-weighted relevance
- Pairwise multimodal similarity
- High-similarity pair count
- Temporal coverage
- Temporal entropy
- Narrative segment coverage
- Narrative duration distribution
- Known spoiler exclusion

Human evaluation:

- Blinded within-subjects questionnaire
- Randomized viewing order
- Eight five-point Likert-scale statements
- Overall effectiveness as the primary outcome
- One completed evaluator
- Descriptive analysis only

Accuracy, precision and recall were not used
because the experiment did not have supervised
ground-truth optimal trailer selections.

## 10. Reproducibility Limitations

The repository contains archived research outputs
and implementation scripts.

Authorized source media and extracted keyframes
must be supplied separately.

The exact original CLIP image-embedding checkpoint
revision was not recorded. Numerical compatibility
with the later prompt embeddings remains unverified.

Private human evaluation data is withheld.

Machine-specific paths were redacted from published
copies of selected rendering logs. Original records
are retained locally.

Full execution from a clean clone has not been
independently verified.
