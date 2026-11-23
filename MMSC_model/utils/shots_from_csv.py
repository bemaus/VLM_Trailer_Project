"""Use a hand-made shot list (CSV) instead of TransNet V2.

CSV columns used: shot_id, start_sec, end_sec, and a caption column (final_caption if filled in,
otherwise source_caption). Rows are taken in shot_id order; movie shot index i (0-based) = row i.

Mode 1, prepare the film:
  python utils/shots_from_csv.py --csv shot_caption_alignment.csv --video film_intra.mp4 --name film --work work
  -> work/transnetv2_info/film.scenes.txt   shot boundaries in frames (what trailer_generator.py --shot_info reads)
     work/transnetv2_segments/film/1.mp4 ... one clip per shot (what extract_video_embs.py reads)
     work/shot_captions.json                {"0": caption of movie shot 0, ...}

Mode 2, captions of the finished trailer (skips captioning, since every trailer shot is a movie shot):
  python utils/shots_from_csv.py --work work --sequence outputs/sequences.json --name film --trailer_dir outputs/film
  -> outputs/film/captions.json             {"0": caption of trailer shot 0, ...}
"""
import argparse
import csv
import json
import os
import os.path as osp
import subprocess


def fps_of(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate", "-of", "csv=p=0", video],
                         stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    num, den = map(int, out.split("/"))
    return num / den


def prepare(args):
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["shot_id"]))
    fps = fps_of(args.video)

    info_dir = osp.join(args.work, "transnetv2_info")
    seg_dir = osp.join(args.work, "transnetv2_segments", args.name)
    os.makedirs(info_dir, exist_ok=True)
    os.makedirs(seg_dir, exist_ok=True)

    captions, lines = {}, []
    for i, r in enumerate(rows):
        s, e = float(r["start_sec"]), float(r["end_sec"])
        f0, f1 = int(round(s * fps)), int(round(e * fps)) - 1
        lines.append("{} {}".format(f0, f1))
        captions[str(i)] = (r.get("final_caption") or "").strip() or r.get("source_caption", "").strip()
        out = osp.join(seg_dir, "{}.mp4".format(i + 1))
        if not osp.exists(out):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "{:.3f}".format(s), "-i", args.video,
                            "-t", "{:.3f}".format(e - s), "-c:v", "libx264", "-c:a", "aac", out], check=True)
        print("\rshot {}/{}".format(i + 1, len(rows)), end="")
    print()

    with open(osp.join(info_dir, args.name + ".scenes.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(osp.join(args.work, "shot_captions.json"), "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=1, ensure_ascii=False)
    print("{} shots at {:g} fps -> {}, {}".format(len(rows), fps, info_dir, seg_dir))


def trailer_captions(args):
    with open(osp.join(args.work, "shot_captions.json"), encoding="utf-8") as f:
        shot_caps = json.load(f)
    with open(args.sequence) as f:
        seq = json.load(f)[args.name]
    caps = {str(j): shot_caps[str(i)] for j, i in enumerate(seq)}
    os.makedirs(args.trailer_dir, exist_ok=True)
    with open(osp.join(args.trailer_dir, "captions.json"), "w", encoding="utf-8") as f:
        json.dump(caps, f, indent=1, ensure_ascii=False)
    print("{} trailer shot captions -> {}".format(len(caps), osp.join(args.trailer_dir, "captions.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv")
    p.add_argument("--video")
    p.add_argument("--name", required=True)
    p.add_argument("--work", default="work")
    p.add_argument("--sequence")
    p.add_argument("--trailer_dir")
    a = p.parse_args()
    trailer_captions(a) if a.sequence else prepare(a)
