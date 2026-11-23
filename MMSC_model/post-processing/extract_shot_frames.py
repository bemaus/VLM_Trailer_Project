"""Grab a couple of still frames from every shot of a generated trailer, so the shots can be captioned
by looking at the images (replaces running MiniCPM-V 2.6 locally, which needs a big GPU).

  python post-processing/extract_shot_frames.py --trailer_dir outputs/myfilm
  -> outputs/myfilm/frames/0_a.jpg, 0_b.jpg, 1_a.jpg, ...

Then write outputs/myfilm/captions.json as {"0": "one sentence about shot 0", "1": ..., ...}
(one entry per shot, same prompt as the paper: a single sentence covering the objects and events).
"""
import argparse
import json
import os
import os.path as osp
import subprocess


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                         stdout=subprocess.PIPE, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trailer_dir", required=True, help="outputs/<video_name> written by trailer_generator.py --make_video")
    p.add_argument("--per_shot", type=int, default=2)
    p.add_argument("--width", type=int, default=640)
    args = p.parse_args()

    shots_dir = osp.join(args.trailer_dir, "shots")
    out_dir = osp.join(args.trailer_dir, "frames")
    os.makedirs(out_dir, exist_ok=True)
    shots = sorted((f for f in os.listdir(shots_dir) if f.endswith(".mp4")), key=lambda x: int(x[:-4]))
    for f in shots:
        d = duration(osp.join(shots_dir, f))
        for k in range(args.per_shot):
            t = d * (k + 1) / (args.per_shot + 1)
            out = osp.join(out_dir, "{}_{}.jpg".format(f[:-4], "abcdefgh"[k]))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "{:.3f}".format(t),
                            "-i", osp.join(shots_dir, f), "-frames:v", "1",
                            "-vf", "scale={}:-2".format(args.width), out], check=True)
    print("{} shots -> frames in {}".format(len(shots), out_dir))
