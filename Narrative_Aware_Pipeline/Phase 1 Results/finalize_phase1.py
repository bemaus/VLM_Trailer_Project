
"""Phase 1: reproducible shot detection and keyframe dataset preparation.
Install: python -m pip install opencv-python numpy pillow
Install FFmpeg separately and add ffmpeg to PATH (optional second detector).
Run: python phase1_visual_studio.py "path/to/movie.mp4"
"""
import argparse
import csv
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count <= 0:
        raise RuntimeError("Invalid video FPS or frame count")
    info = {"fps": fps, "frame_count": count, "duration_sec": count / fps,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return info


def primary_boundaries(video, fps, duration, sample_every=6):
    cap = cv2.VideoCapture(str(video))
    previous = None
    samples = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % sample_every == 0:
            small = cv2.resize(frame, (160, 120))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if previous is not None:
                old_gray, old_hist = previous
                gray_diff = float(np.mean(cv2.absdiff(gray, old_gray))) / 255.0
                hsv_diff = float(cv2.compareHist(hist, old_hist, cv2.HISTCMP_BHATTACHARYYA))
                score = 0.65 * hsv_diff + 0.35 * gray_diff
                samples.append((frame_index / fps, score))
            previous = (gray, hist)
        frame_index += 1
    cap.release()
    if not samples:
        raise RuntimeError("Video too short for frame comparison")

    scores = np.array([s for _, s in samples])
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    threshold = max(0.18, median + 5.0 * mad)
    peaks = []
    for i in range(2, len(samples) - 2):
        t, score = samples[i]
        if score >= threshold and score == max(s for _, s in samples[i-2:i+3]):
            peaks.append((t, score))
    # Non-maximum suppression, strongest changes first
    accepted = []
    for t, score in sorted(peaks, key=lambda p: p[1], reverse=True):
        if 1.0 < t < duration - 1.0 and all(abs(t - old) > 1.5 for old in accepted):
            accepted.append(t)
    bounds = [0.0] + sorted(accepted) + [duration]
    # Remove segments shorter than 1.3 seconds
    while len(bounds) > 2:
        short = next((i for i in range(len(bounds)-1)
                      if bounds[i+1] - bounds[i] < 1.3), None)
        if short is None:
            break
        if short == 0:
            del bounds[1]
        elif short == len(bounds) - 2:
            del bounds[-2]
        elif bounds[short] - bounds[short-1] <= bounds[short+2] - bounds[short+1]:
            del bounds[short]
        else:
            del bounds[short+1]
    return bounds, {"sample_every_frames": sample_every, "threshold": threshold,
                    "median_score": median, "mad": mad}


def ffmpeg_candidates(video, scene_threshold=0.28):
    if shutil.which("ffmpeg") is None:
        print("FFmpeg not found: skipping secondary scan.")
        return []
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(video),
           "-vf", f"select=gt(scene\\,{scene_threshold}),showinfo",
           "-an", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        print("FFmpeg scan failed; continuing with OpenCV results.")
        return []
    times = []
    for line in proc.stderr.splitlines():
        if "showinfo" in line:
            match = re.search(r"pts_time:\s*([0-9.]+)", line)
            if match:
                times.append(float(match.group(1)))
    return sorted(set(times))


def save_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_shots(video, bounds, out, captions=None):
    keyframes = out / "keyframes"
    keyframes.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    rows = []
    tiles = []
    for shot_id, (start, end) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        midpoint = (start + end) / 2.0
        cap.set(cv2.CAP_PROP_POS_MSEC, midpoint * 1000)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not extract keyframe for shot {shot_id}")
        rel_path = f"keyframes/shot_{shot_id:03d}.jpg"
        cv2.imwrite(str(out / rel_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"shot_id": shot_id, "start_sec": round(start, 2),
                     "end_sec": round(end, 2), "duration_sec": round(end-start, 2),
                     "midpoint_sec": round(midpoint, 2), "keyframe": rel_path,
                     "caption": (captions or {}).get(shot_id, ""),
                     "boundary_review": "pending", "caption_review": "pending"})
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        thumb = Image.fromarray(rgb)
        thumb.thumbnail((220, 150))
        tile = Image.new("RGB", (240, 185), "white")
        tile.paste(thumb, ((240-thumb.width)//2, 4))
        ImageDraw.Draw(tile).text((9, 158), f"Shot {shot_id:03d} | {midpoint:.1f}s", fill="black")
        tiles.append(tile)
    cap.release()
    save_csv(out / "shot_inventory.csv", rows, list(rows[0].keys()))
    cols = 5
    sheet = Image.new("RGB", (cols*240, math.ceil(len(tiles)/cols)*185), "#eeeeee")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols)*240, (i // cols)*185))
    sheet.save(out / "contact_sheet.jpg", quality=90)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Phase 1 movie shot detection")
    parser.add_argument("video", type=Path, help="Path to source MP4")
    parser.add_argument("--out", type=Path, default=Path("phase1_output"))
    parser.add_argument("--sample-every", type=int, default=6)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    if args.sample_every < 1:
        parser.error("--sample-every must be >= 1")
    args.out.mkdir(parents=True, exist_ok=True)
    info = inspect_video(args.video)
    primary, settings = primary_boundaries(args.video, info["fps"],
                                            info["duration_sec"], args.sample_every)
    primary_rows = export_shots(args.video, primary, args.out)
    secondary = ffmpeg_candidates(args.video)
    candidates = [{"candidate_time_sec": round(t, 2),
                   "nearest_primary_sec": round(min(abs(t-b) for b in primary[1:-1]), 2)
                   if len(primary) > 2 else "",
                   "review_decision": "pending"}
                  for t in secondary if all(abs(t-b) > 1.25 for b in primary)]
    save_csv(args.out / "additional_boundary_candidates.csv", candidates,
             ["candidate_time_sec", "nearest_primary_sec", "review_decision"])
    report = {**info, **settings, "opencv_shots": len(primary_rows),
              "ffmpeg_raw_detections": len(secondary),
              "additional_candidates": len(candidates),
              "note": "Candidates require manual review; do not automatically add them."}
    (args.out / "analysis_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Files saved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()

