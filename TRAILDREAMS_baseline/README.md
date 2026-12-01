# TRAILDREAMS baseline reproduction

This folder reproduces **TRAILDREAMS** (Balestri et al., 2025), an LLM-driven movie trailer framework, end to end on *Night of the Living Dead* (1968). We use it as the baseline for our VLM trailer project.

## What the notebook does

`TrailDreams.ipynb` runs in Google Colab on a free T4 GPU. It:

1. Clones the original TRAILDREAMS code and builds an isolated Python 3.10 environment with pinned library versions.
2. Loads the film from Google Drive (`/content/drive/MyDrive/traildreams/`).
3. Replaces the broken IMDb scraper with the Wikipedia plot and Wikiquote quotes.
4. Adds a small compatibility layer so the Azure-only code runs on the standard OpenAI API, using GPT-4.1 and GPT-4o-mini in place of retired models.
5. Runs all 11 phases:
   - sample frames, one every 9 s (639 frames)
   - LLM sub-plots (15) and quote clips (6)
   - CLIP frame retrieval, clip cutting and visual assembly
   - LLM voice-over, XTTS speech, MusicGen soundtrack and the final mix
6. Saves the finished trailer (about 70 s) and intermediate files back to Drive.

## Problems we fixed

| Problem | Fix |
|---|---|
| IMDb scraper returned no synopsis or quotes | Wikipedia plot and 113 Wikiquote quotes, loaded locally |
| Azure-only client; original GPT models retired | OpenAI API compatibility layer (GPT-4.1, GPT-4o-mini) |
| Conflicting library versions | Isolated Python 3.10 environment, pinned versions, 17 imports verified |
| Gated Pyannote model; missing spaCy model | Hugging Face token; `en_core_web_sm` installed |
| XTTS voice model failed to load | Pinned `coqpit` 0.0.17 and `trainer` 0.1.7 |
| A Wikiquote editor's note was selected as dialogue | Extra quote filter, then re-run |

## How to run it

1. Open the notebook in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Add two secrets in Colab (the key icon in the left sidebar). The notebook reads them with `userdata.get`, so no keys are stored in the file.
   - `OPENAI_API_KEY`: your OpenAI API key
   - `HF_TOKEN`: a Hugging Face token whose account has accepted the terms for `pyannote/segmentation`
3. Put the film at `MyDrive/traildreams/night_of_the_living_dead.mp4`. The film is in the public domain and can be downloaded from the Internet Archive.
4. Run all cells in order.

## Privacy

The notebook contains no API keys or tokens; they are read from Colab secrets at run time. The Hugging Face username printed in two outputs has been replaced with `<your-hf-username>`.
