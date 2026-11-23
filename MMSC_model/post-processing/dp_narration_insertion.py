"""Place the selected narration lines in the trailer and mix them over the music.

The placement is the authors' method: ImageBind text embeddings of the narration lines and of the
shot captions, Euclidean distance as the cost, and dynamic programming so narrations don't overlap.

Inputs (in --trailer_dir = outputs/<video_name>, written by trailer_generator.py --make_video):
  shots_fade/0.mp4 ...   the trailer's shots
  captions.json          {"0": "caption of shot 0", ...}           (written in the chat by Claude)
  narration.json         [{"start": "00:12:03,120", "end": "00:12:06,800", "text": "..."}, ...]
                         timestamps in the film, as in the .srt; seconds also work (written by Claude)

What it does:
  1. cuts each narration line's audio out of --movie_path (the ORIGINAL film, with its soundtrack)
  2. embeds narration texts and captions with ImageBind (or loads --narration_embs / --caption_embs)
  3. solves the DP and prints where each line goes
  4. writes trailer_narrated.mp4: video + music + narration lines

  python post-processing/dp_narration_insertion.py --trailer_dir outputs/myfilm \
      --movie_path ./myfilm.mp4 --music_path ./music.wav

Changes from the authors' file: everything is an argument, the narration audio is cut here, the
narration is actually mixed into the trailer, shot lengths come from the real trailer shots (their
version mixed movie-shot indices with music-shot lengths), and a line now starts at the START of its
shot (theirs used the end of that shot).
"""
import argparse
import json
import os
import os.path as osp
import subprocess
import sys

import numpy as np
import scipy.io.wavfile as wavfile

HERE = osp.dirname(osp.abspath(__file__))


def get_wav_duration_scipy(audio_path):
    sample_rate, audio_data = wavfile.read(audio_path)
    return len(audio_data) / sample_rate


def minimize_placement_cost_no_overlap(M, N, volumes, capacities, costs):
    """
    Args:
        M (int): number of selected narration lines
        N (int): number of trailer shots
        volumes (list[float]): duration of each narration line
        capacities (list[float]): duration of each trailer shot
        costs (list[list[float]]): costs[i][k] distance between narration i and caption of shot k

    Returns:
        (minimum total cost, index of the shot where each narration starts)
    """
    dp = [[float('inf')] * (N + 1) for _ in range(M + 1)]
    dp[0][0] = 0
    position_choice = [[-1] * (N + 1) for _ in range(M + 1)]

    prefix_capacity = [0] * (N + 1)
    for i in range(1, N + 1):
        prefix_capacity[i] = prefix_capacity[i - 1] + capacities[i - 1]

    for i in range(1, M + 1):
        for j in range(1, N + 1):
            for k in range(j):
                if prefix_capacity[j] - prefix_capacity[k] >= volumes[i - 1]:
                    cost = dp[i - 1][k] + costs[i - 1][k]
                    if cost < dp[i][j]:
                        dp[i][j] = cost
                        position_choice[i][j] = k

    if dp[M][N] == float('inf'):
        raise ValueError("The {} narration lines ({:.1f}s) don't fit in the trailer ({:.1f}s) without overlapping. "
                         "Select fewer or shorter lines.".format(M, sum(volumes), prefix_capacity[N]))

    positions = [-1] * M
    current_j = N
    for i in range(M, 0, -1):
        start = position_choice[i][current_j]
        positions[i - 1] = start
        current_j = start
    return dp[M][N], positions


def to_seconds(t):
    if isinstance(t, (int, float)):
        return float(t)
    t = t.strip().replace(",", ".")
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError("command failed:\n{}\n{}".format(" ".join(cmd), r.stderr[-2000:]))
    return r.stdout


def media_duration(path):
    return float(json.loads(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                 "-of", "json", path]))["format"]["duration"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trailer_dir", required=True)
    p.add_argument("--movie_path", required=True, help="the original film with its audio (narration is cut from it)")
    p.add_argument("--music_path", type=str, default=None, help="music bed; default: no music, narration only")
    p.add_argument("--video", type=str, default=None, help="silent trailer video (default: trailer_*_silent.mp4 in trailer_dir)")
    p.add_argument("--narration", type=str, default=None, help="default: <trailer_dir>/narration.json")
    p.add_argument("--captions", type=str, default=None, help="default: <trailer_dir>/captions.json")
    p.add_argument("--narration_embs", type=str, default=None, help="precomputed ImageBind npy (skip ImageBind)")
    p.add_argument("--caption_embs", type=str, default=None, help="precomputed ImageBind npy (skip ImageBind)")
    p.add_argument("--music_volume", type=float, default=0.45)
    p.add_argument("--narration_volume", type=float, default=1.6)
    p.add_argument("--pad", type=float, default=0.15, help="seconds of film audio kept around each line")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    d = args.trailer_dir
    with open(args.narration or osp.join(d, "narration.json"), encoding="utf-8") as f:
        narration = json.load(f)
    with open(args.captions or osp.join(d, "captions.json"), encoding="utf-8") as f:
        captions = json.load(f)

    shots_dir = osp.join(d, "shots_fade")
    shot_files = sorted((x for x in os.listdir(shots_dir) if x.endswith(".mp4")), key=lambda x: int(x[:-4]))
    shot_duration = [media_duration(osp.join(shots_dir, x)) for x in shot_files]
    caption_texts = [captions[str(j)] for j in range(len(shot_files))]

    # 1. narration audio from the film
    nar_dir = osp.join(d, "narration_audio")
    os.makedirs(nar_dir, exist_ok=True)
    narration_duration = []
    for i, line in enumerate(narration):
        s = max(to_seconds(line["start"]) - args.pad, 0.0)
        e = to_seconds(line["end"]) + args.pad
        out = osp.join(nar_dir, "{}.wav".format(i))
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "{:.3f}".format(s), "-i", args.movie_path,
             "-t", "{:.3f}".format(e - s), "-vn", "-ac", "2", "-ar", "44100", "-acodec", "pcm_s16le", out])
        narration_duration.append(get_wav_duration_scipy(out))

    # 2. embeddings
    if args.narration_embs and args.caption_embs:
        narration_embs = np.load(args.narration_embs)
        caption_embs = np.load(args.caption_embs)
    else:
        sys.path.insert(0, osp.join(HERE, "..", "pre-processing", "feature_extraction"))
        from extract_text_embs import encode
        narration_embs = encode([l["text"] for l in narration], args.device)
        caption_embs = encode(caption_texts, args.device)
        np.save(osp.join(d, "narration_embs.npy"), narration_embs)
        np.save(osp.join(d, "caption_embs.npy"), caption_embs)

    # 3. DP placement (distance = Euclidean, as in the authors' code)
    distances = [np.sqrt(np.sum((caption_embs - n[None]) ** 2, axis=1)).tolist() for n in narration_embs]
    total_cost, positions = minimize_placement_cost_no_overlap(
        len(narration), len(shot_files), narration_duration, shot_duration, distances)
    starts = [sum(shot_duration[:k]) for k in positions]

    plan = []
    for i, (k, t) in enumerate(zip(positions, starts)):
        plan.append({"line": i, "shot": k, "start_in_trailer": round(t, 3),
                     "duration": round(narration_duration[i], 3), "text": narration[i]["text"],
                     "caption": caption_texts[k]})
        print("{:6.2f}s  shot {:>3}  \"{}\"".format(t, k, narration[i]["text"]))
    with open(osp.join(d, "narration_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1, ensure_ascii=False)

    # 4. mix
    video = args.video
    if video is None:
        cands = sorted(x for x in os.listdir(d) if x.endswith("_silent.mp4"))
        if not cands:
            raise FileNotFoundError("no *_silent.mp4 in {}".format(d))
        video = osp.join(d, cands[0])

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video]
    filters, labels, idx = [], [], 1
    if args.music_path:
        cmd += ["-i", args.music_path]
        filters.append("[{}:a]volume={}[m]".format(idx, args.music_volume))
        labels.append("[m]")
        idx += 1
    for i, t in enumerate(starts):
        cmd += ["-i", osp.join(nar_dir, "{}.wav".format(i))]
        ms = int(round(t * 1000))
        filters.append("[{}:a]volume={},adelay={}|{}[n{}]".format(idx, args.narration_volume, ms, ms, i))
        labels.append("[n{}]".format(i))
        idx += 1
    filters.append("{}amix=inputs={}:duration=longest:normalize=0[a]".format("".join(labels), len(labels)))
    out = osp.join(d, "trailer_narrated.mp4")
    cmd += ["-filter_complex", ";".join(filters), "-map", "0:v:0", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-shortest", out]
    run(cmd)
    print("total cost {:.3f}; narrated trailer written to {}".format(total_cost, out))


if __name__ == "__main__":
    main()
