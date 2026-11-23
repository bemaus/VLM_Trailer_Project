# Running MMSC on a Mac

This is a working copy of the authors' code (github.com/Dixin-Lab/MMSC) edited to run on a Mac with no
NVIDIA GPU. The model, shot selection and shot ordering are unchanged. The narration steps
(DeepSeek-V3 and MiniCPM-V) are done by Claude in chat instead, so **the narration is not the paper's
method**. Note that if you write this up.

## 1. One-time setup (done)

```bash
conda activate mmsc        # Python 3.10, created from requirements-mac.txt
```

ffmpeg is installed with Homebrew. `trailer_generator.py` picks the Apple GPU (MPS) automatically;
add `--device cpu` to force the CPU. The model is small, so either is fast.

Optional extras, only needed to process **your own** film:

```bash
pip install tensorflow                                              # TransNet V2 shot detection
pip install git+https://github.com/facebookresearch/ImageBind.git   # film + text embeddings (~4.5 GB weights)
pip install laion-clap                                              # music embeddings (512-d, CLAP)
git clone https://github.com/soCzech/TransNetV2                     # weights: TransNetV2/inference/transnetv2-weights (git-lfs)
```

## 2. Files you download yourself (Google Drive, link in checkpoint/README.md)

- `network_1500.net` → `checkpoint/network_1500.net`
- the test features → `dataset/test_dataset/test_movie_shot_embs/`, `test_audio_shot_embs/`, `test_labels_embs/`, `test_keywords_embs/`, ...
- (optional) training features → `dataset/training_dataset/...`

## 3A. Run the released model on the released test movies

```bash
python trailer_generator.py --all --music_mfcc_score ./music_mfcc_score --save_sequence outputs/sequences.json
```

To order the shots, the generator needs a music energy score per movie (`music_mfcc_score/<movie>.npy`,
one value per music shot). That file comes from the music audio, which the released features don't
include. Once the download is unpacked, check whether a score like that ships with it. If it doesn't,
shot *selection* (precision/recall/F1) can still be evaluated, but the *ordering* metrics can't be
reproduced exactly.

## 3B. Make a trailer for your own film

You need: the film (`film.mp4`), music (`music.wav`), the subtitle file (`film.srt`), a few category
labels and plot keywords. Commands run from the `MMSC` folder; `W=work` is any scratch folder.

```bash
# 1. intra-coded, 320p copy of the film (accurate cuts)
python utils/rescale_video_ffmpeg.py --input_video_path film.mp4 --output_video_path work/film_320.mp4
python utils/intra_video_ffmpeg.py   --input_video_path work/film_320.mp4 --output_video_path work/film.mp4

# 2. shots of the film (TransNet V2) -> work/transnetv2_info/film.scenes.txt + work/transnetv2_segments/film/*.mp4
python pre-processing/segmentation/shot_segmentation_transnetv2.py --weights TransNetV2/inference/transnetv2-weights/ \
    --input_video work/film.mp4 --info_dir work/transnetv2_info --segments_dir work/transnetv2_segments

# 3. music shots (~2 s each) + energy score
ffmpeg -i music.mp3 -acodec pcm_s16le work/music.wav            # if your music isn't a PCM wav
python pre-processing/segmentation/audio_segmentation_ruptures.py --input_audio_path work/music.wav --save_scene_dir work --save_bar_dir work/bars
python pre-processing/pseudo_score_calculation/music_mfcc_score.py --music_shots_dir work/bars/music --name film --out_dir work/music_mfcc_score

# 4. embeddings
python pre-processing/feature_extraction/extract_video_embs.py --save_shot_base work/transnetv2_segments/film --save_video_embs_dir work/video_embs --name film
python pre-processing/feature_extraction/extract_audio_embs.py --save_bar_base work/bars/music --save_audio_embs_dir work/audio_embs --name film
python pre-processing/feature_extraction/extract_text_embs.py --name film --labels "Action, Epic, Drama" --keywords "war" "revenge" "naval battle" --out_root work

# 5. select + order shots, cut and join the trailer, lay the music under it
python trailer_generator.py --video_name film \
    --test_movie_shot_embs work/video_embs --test_audio_shot_embs work/audio_embs \
    --test_labels_embs work/movie_label_embs --test_keywords_embs work/movie_keywords_embs \
    --music_mfcc_score work/music_mfcc_score \
    --make_video --movie_path work/film.mp4 --shot_info work/transnetv2_info/film.scenes.txt \
    --music_seg work/music.json --music_path work/music.wav --cut_mode adjust
```

`--cut_mode adjust` trims or extends each shot to the length of its music shot, so cuts land on the
music. `direct` (the authors' default in `__main__`) uses whole shots.

### Narration (done with Claude in chat)

```bash
python post-processing/extract_shot_frames.py --trailer_dir outputs/film
```

Then ask Claude in chat to:
1. read `film.srt` and write `outputs/film/narration.json` with about 10 lines
   (`[{"start": "00:12:03,120", "end": "00:12:06,800", "text": "..."}]`). This replaces `deepseek_narration_selection.py`.
2. look at `outputs/film/frames/` and write `outputs/film/captions.json` with one sentence per shot
   (`{"0": "...", "1": "..."}`). This replaces `mini_shot_caption.py`.

Then place the lines with the authors' ImageBind + dynamic-programming method and mix them in:

```bash
python post-processing/dp_narration_insertion.py --trailer_dir outputs/film --movie_path film.mp4 --music_path work/music.wav
# -> outputs/film/trailer_narrated.mp4 and narration_plan.json
```

`--movie_path` here is the **original** film, because the narration audio is cut from its soundtrack.

## What was changed, and why

| File | Change |
|---|---|
| `requirements-mac.txt` | new; the original pins CUDA wheels and a flash-attn file on the authors' disk |
| `trailer_generator.py` | CPU/MPS, `map_location`, all paths as args, `--all`/`--save_sequence`, boolean flags fixed, `NameError` (`movidx`) fixed, ms-padding bug in timestamps fixed, accepts TransNet `scenes.txt`, narration moved out |
| `pre-processing/feature_extraction/*` | syntax errors and undefined variables fixed, no hard-coded `cuda`; **audio now uses CLAP (512-d)**, because the model's audio input is 512-d (as the paper says), not ImageBind's 1024-d |
| `segmentation/shot_segmentation_transnetv2.py` | args instead of hard-coded server paths |
| `segmentation/audio_segmentation_ruptures.py` | undefined `audio_path` fixed, IPython import removed |
| `pseudo_score_calculation/music_mfcc_score.py` | paths as args; same computation |
| `pseudo_score_calculation/*_pseudo_score.py` | default device falls back to CPU |
| `post-processing/extract_shot_frames.py` | new; frames for captioning in chat |
| `post-processing/dp_narration_insertion.py` | standalone CLI; cuts narration audio and mixes it in (the original only printed timestamps); uses real trailer shot lengths; a line starts at the start of its shot |

`model.py` is untouched. `deepseek_narration_selection.py` and `mini_shot_caption.py` are left as the
authors wrote them, for reference.
