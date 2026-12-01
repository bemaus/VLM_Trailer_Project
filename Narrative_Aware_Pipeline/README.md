# AI-Driven Movie Trailer Generation

## Project Overview

This project investigates whether artificial intelligence can
automatically generate effective movie trailers from existing
film footage while preserving narrative coherence, visual
engagement, and suspense.

The proposed pipeline combines vision-language models,
large language models, multimodal embeddings, and
narrative-aware scene selection.

## Research Team

- Andy Reed
- Benas Markauskas
- Sabrin Nowrin

Course: ITCS 6169
University of North Carolina at Charlotte

## Research Motivation

Inspired by TRAILDREAMS and CLIP-based video retrieval,
this research investigates whether narrative reasoning,
redundancy reduction, and temporal diversity can improve
automated movie trailer generation.

## Dataset

The experimental dataset is based on the 1935 animated film
The Tortoise and the Hare.

- Source video duration: 496.36 seconds
- Total detected shots: 71
- Narrative shots: 68
- Trailer-eligible shots: 65
- Excluded title/logo shots: 3
- Excluded outcome-revealing shots: 3
- Generated trailers: 5
- Clips per trailer: 12
- Trailer duration: 54 seconds

The project uses pretrained models without task-specific
supervised training. No training/test split was required
for this single-film inference experiment.

## System Architecture

    Source Film
         |
    Shot Detection and Keyframe Extraction
         |
    Vision-Language Scene Captioning
         |
    Human Caption Verification
         |
    LLM Narrative Classification
         |
    Weighted Scene Relevance
         |
    CLIP Multimodal Similarity
         |
    Redundancy and Temporal Diversity
         |
    Scene Selection
         |
    FFmpeg Trailer Assembly
         |
    Computational and Human Evaluation

## AI Models

| Model | Application |
|---|---|
| HuggingFaceTB/SmolVLM2-500M-Video-Instruct | Visual captioning |
| Qwen2.5 7B Instruct | Narrative reasoning |
| OpenAI CLIP ViT-B/32 | Semantic relevance and similarity |

## Experimental Methods

| ID | Method | Description |
|---|---|---|
| B1 | Uniform Sampling | Evenly distributed temporal selection |
| B2 | CLIP Baseline | Image-to-text semantic relevance |
| A1 | Weighted Relevance | LLM-derived narrative relevance |
| A2 | Redundancy Reduction | Weighted relevance with similarity penalty |
| P1 | Proposed Method | Relevance, redundancy and temporal diversity |

All five methods use the same eligibility restrictions,
clip count, target duration, chronological playback,
and rendering configuration.

## Project Phases

### Phase 1 - Dataset Preparation

Shot detection, keyframe extraction, caption alignment,
and dataset validation.

### Phase 2 - Visual Understanding

Vision-language scene captioning, caption validation,
and human-assisted verification.

### Phase 3 - Narrative-Aware Selection

Narrative classification, weighted relevance scoring,
CLIP embeddings, redundancy analysis, baseline selection,
and proposed trailer scene selection.

### Phase 4 - Trailer Generation

Frame-aligned clip extraction, chronological assembly,
audio preservation, and technical validation using FFmpeg.

### Phase 5 - Evaluation

Computational metrics, narrative coverage analysis,
blinded questionnaire preparation, and descriptive
human evaluation.

## Experimental Results

| Method | Weighted Relevance* | Temporal Bins | Narrative Coverage | High-Similarity Pairs |
|---|---:|---:|---:|---:|
| B1 | 4.206 | 7/7 | 7/7 | 2 |
| B2 | 4.743 | 6/7 | 7/7 | 3 |
| A1 | 7.991 | 5/7 | 5/7 | 11 |
| A2 | 7.935 | 5/7 | 5/7 | 11 |
| P1 | 7.765 | 7/7 | 6/7 | 8 |

*Duration-weighted model-derived relevance, not an
independent measure of human-perceived quality.

## Key Findings

The proposed method:

- Retained 97.17% of weighted relevance relative to A1.
- Increased temporal bin coverage from five to seven.
- Increased narrative segment coverage from five to six.
- Reduced high-similarity pairs from eleven to eight.
- Reduced final-race screen-time concentration.
- Produced a technically valid 54-second trailer.

The uniform baseline achieved lower redundancy and
greater narrative segment coverage than the proposed
method, demonstrating important selection trade-offs.

## Evaluation Figures

![Scene Relevance](Phase%205/outputs/figures/P01/01_relevance.png)

![Redundancy](Phase%205/outputs/figures/P01/02_redundancy.png)

![Temporal Coverage](Phase%205/outputs/figures/P01/03_temporal_coverage.png)

![Narrative Distribution](Phase%205/outputs/figures/P01/04_narrative_distribution.png)

![Ablation Analysis](Phase%205/outputs/figures/P01/05_ablation.png)

## Human Evaluation

The study used a blinded, within-subjects questionnaire
with eight five-point Likert-scale statements.

Evaluation criteria included narrative coherence,
character introduction, central conflict, visual
engagement, pacing, repetition, suspense, and overall
trailer effectiveness.

One evaluator completed the study. Human evaluation
findings are exploratory and cannot support population-
level conclusions.

Private participant records and assignment keys are
excluded from the public repository.

## Hardware and Software

Experimental environment:

- Windows
- Python 3.14.6
- NVIDIA GeForce GTX 1080
- 8 GB GPU memory
- PyTorch 2.14.1+cu126
- Transformers 5.22.2
- Ollama
- FFmpeg and FFprobe

## Reproducibility

The repository includes implementation scripts,
configuration files, intermediate metadata, selection
manifests, computational results, and evaluation figures.

Source film footage, extracted keyframes, generated
trailers, and model weights are not distributed as part
of this pipeline.

Users must obtain authorized source media, regenerate
required visual assets, install dependencies, and
configure local model and filesystem paths.

Full execution from a clean repository clone has not
yet been independently verified.

## Limitations

- Single-film experimental dataset.
- Human-assisted caption verification.
- Potential vision-language and LLM hallucinations.
- Heuristic relevance and redundancy parameters.
- Single-keyframe visual representation.
- Limited human evaluation sample.
- No supervised preference optimization.
- No independent AI-judge validation.
- Human labor savings were not quantified.

## Conclusion

Artificial intelligence can automate substantial
portions of movie trailer generation, including visual
understanding, scene selection, and video assembly.

Narrative-aware selection provides a useful balance
between relevance, redundancy reduction, and temporal
coverage, but does not eliminate the need for human
judgment.

The findings support a human-supervised AI editing
workflow rather than fully autonomous replacement
of human editors.


## Additional Documentation

- [Experimental Methodology](documentation/METHODOLOGY.md)
- [Experimental Results](documentation/RESULTS.md)

