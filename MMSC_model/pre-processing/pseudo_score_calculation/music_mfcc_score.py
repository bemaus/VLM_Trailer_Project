"""Energy (MFCC) score of each music shot, min-max normalised. Used by trailer_generator.py to order shots.

Same computation as the authors' script (mean of the first MFCC coefficient per music shot),
with paths as arguments.

  # one piece of music, shots in ./seg_audio_shots/music/0.wav, 1.wav, ...
  python music_mfcc_score.py --music_shots_dir ./seg_audio_shots/music --name myfilm --out_dir ./music_mfcc_score

  # many: one sub-folder of music shots per movie
  python music_mfcc_score.py --music_shots_root ./seg_audio_shots --out_dir ./music_mfcc_score
"""
import argparse
import os
import os.path as osp

import librosa
import numpy as np


def mfcc_score(shots_dir):
    files = sorted((f for f in os.listdir(shots_dir) if f.endswith(".wav")), key=lambda x: int(x[:-4]))
    arrays = []
    for f in files:
        y, sr = librosa.load(osp.join(shots_dir, f))
        mfccs = librosa.feature.mfcc(y=y, sr=sr)
        arrays.append(np.mean(mfccs[0]))
    arr = np.array(arrays, dtype=np.float32)
    rng = arr.max() - arr.min()
    return (arr - arr.min()) / rng if rng > 0 else np.zeros_like(arr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--music_shots_dir", type=str, help="folder with 0.wav, 1.wav, ... of one piece of music")
    p.add_argument("--name", type=str, help="output name; must equal the movie's video_name in trailer_generator.py")
    p.add_argument("--music_shots_root", type=str, help="folder with one sub-folder of music shots per movie")
    p.add_argument("--out_dir", type=str, default="./music_mfcc_score")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    jobs = []
    if args.music_shots_root:
        jobs = [(d, osp.join(args.music_shots_root, d)) for d in sorted(os.listdir(args.music_shots_root))
                if osp.isdir(osp.join(args.music_shots_root, d))]
    elif args.music_shots_dir:
        jobs = [(args.name or osp.basename(osp.normpath(args.music_shots_dir)), args.music_shots_dir)]
    else:
        p.error("give --music_shots_dir or --music_shots_root")

    for name, d in jobs:
        score = mfcc_score(d)
        np.save(osp.join(args.out_dir, name + ".npy"), score)
        print("{}: {} music shots -> {}".format(name, len(score), osp.join(args.out_dir, name + ".npy")))
