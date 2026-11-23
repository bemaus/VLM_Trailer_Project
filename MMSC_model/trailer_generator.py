"""MMSC trailer generation (inference + trailer assembly).

Mac-friendly version of the authors' script. The model, shot selection and shot ordering
are unchanged. What changed:
  * runs on CPU or Apple GPU (MPS) as well as CUDA; the checkpoint is loaded with map_location
  * every hard-coded path is now a command-line argument
  * `--label_exist False` now actually means False (argparse type=bool treated any string as True)
  * `--all` runs inference over every test movie and saves the shot sequences (for evaluation)
  * ffmpeg is called with argument lists, so paths with spaces work
  * fixed: undefined `movidx` in seg_video_by_timestamp, and seconds_to_time dropping
    leading zeros of milliseconds (1.005 s became "00:00:01.5")
  * narration is a separate step now (see post-processing/), because it needs the shot captions
    of the finished trailer

Examples
  # shot sequence for one released test movie
  python trailer_generator.py --video_name 1 --music_mfcc_score ./music_mfcc_score

  # shot sequences for all released test movies -> json (for evaluation)
  python trailer_generator.py --all --music_mfcc_score ./music_mfcc_score --save_sequence ./outputs/sequences.json

  # full trailer for your own film (see RUN_ON_MAC.md for the preparation steps)
  python trailer_generator.py --video_name myfilm \
      --test_movie_shot_embs ./my/video_embs --test_audio_shot_embs ./my/audio_embs \
      --test_labels_embs ./my/movie_label_embs --test_keywords_embs ./my/movie_keywords_embs \
      --music_mfcc_score ./my/music_mfcc_score \
      --make_video --movie_path ./my/myfilm_intra.mp4 --shot_info ./my/transnetv2_info/myfilm.scenes.txt \
      --music_seg ./my/music.json --music_path ./my/music.wav
"""
import argparse
import json
import os
import os.path as osp
import subprocess
import time

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize

from model import MMSC_model

HERE = osp.dirname(osp.abspath(__file__))


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1", "y"):
        return True
    if v.lower() in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("expected a boolean, got {!r}".format(v))


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | mps | cuda")
    parser.add_argument("--checkpoint", type=str, default=osp.join(HERE, "checkpoint", "network_1500.net"))
    parser.add_argument('--input_dim', type=int, default=1024, help='dimension of input feature')
    parser.add_argument('--output_dim', type=int, default=512, help='dimension of output feature')
    parser.add_argument('--num_layers', type=int, default=2, help='the number of Transformer Encoder layer')
    parser.add_argument('--heads', type=int, default=4, help='the number of attention head')
    parser.add_argument('--dropout', type=float, default=0.2)

    # which movie(s)
    parser.add_argument("--video_name", type=str, default=None,
                        help="file name (without .npy) under --test_movie_shot_embs")
    parser.add_argument("--all", action="store_true", help="run inference for every movie in --test_movie_shot_embs")
    parser.add_argument("--save_sequence", type=str, default=None,
                        help="json file to write {movie: generated_sequence} to")

    # features
    parser.add_argument("--test_movie_shot_embs", type=str, default=osp.join(HERE, "dataset/test_dataset/test_movie_shot_embs/"))
    parser.add_argument("--test_audio_shot_embs", type=str, default=osp.join(HERE, "dataset/test_dataset/test_audio_shot_embs/"))
    parser.add_argument("--test_labels_embs", type=str, default=osp.join(HERE, "dataset/test_dataset/test_labels_embs/"))
    parser.add_argument("--test_keywords_embs", type=str, default=osp.join(HERE, "dataset/test_dataset/test_keywords_embs/"))
    parser.add_argument("--music_mfcc_score", type=str, default=osp.join(HERE, "music_mfcc_score"),
                        help="dir with <video_name>.npy written by pre-processing/pseudo_score_calculation/music_mfcc_score.py")

    # control text input
    parser.add_argument("--label_exist", type=str2bool, default=True)
    parser.add_argument("--plot_exist", type=str2bool, default=True)

    # trailer assembly (only with --make_video)
    parser.add_argument("--make_video", action="store_true", help="cut the selected shots out of the film and join them")
    parser.add_argument("--movie_path", type=str, help="intra-coded (and optionally 320p) film, see utils/intra_video_ffmpeg.py")
    parser.add_argument("--shot_info", type=str,
                        help="shot boundaries of the film: TransNet V2 <name>.scenes.txt, or the authors' json format")
    parser.add_argument("--music_seg", type=str, help="music shot boundaries json from audio_segmentation_ruptures.py")
    parser.add_argument("--music_path", type=str, default=None, help="music to lay under the trailer (optional)")
    parser.add_argument("--cut_mode", type=str, default="direct", choices=["direct", "adjust"],
                        help="direct: whole movie shots (authors' default). adjust: trim/extend each shot to its music shot")
    parser.add_argument("--output_dir", type=str, default=osp.join(HERE, "outputs"))

    return parser.parse_args(argv)


# ------------------------------------------------------------------------------------------------
# Inference (unchanged algorithm)
# ------------------------------------------------------------------------------------------------

def load_model(args, device):
    model = MMSC_model(output_dim=args.output_dim, num_layers=args.num_layers, heads=args.heads, dropout=args.dropout)
    if not osp.isfile(args.checkpoint):
        raise FileNotFoundError("Checkpoint not found: {}. Download network_1500.net from the Google Drive link in "
                                "checkpoint/README.md and put it in checkpoint/.".format(args.checkpoint))
    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()


def _load(dir_, name, device):
    path = osp.join(dir_, '{}.npy'.format(name))
    if not osp.isfile(path):
        raise FileNotFoundError(path)
    return torch.from_numpy(np.load(path).astype(np.float32)).to(device)


def inference(model, args, video_name, device):
    """Returns (generated_sequence, trailerness scores of all movie shots as numpy)."""
    with torch.no_grad():
        v_I = _load(args.test_movie_shot_embs, video_name, device)
        a_A = _load(args.test_audio_shot_embs, video_name, device)
        dl_I = _load(args.test_labels_embs, video_name, device)
        kw_I = _load(args.test_keywords_embs, video_name, device)
        energy_coeffient = _load(args.music_mfcc_score, video_name, device).reshape(-1)

        if dl_I.dim() == 1:
            dl_I = dl_I.unsqueeze(0)
        if kw_I.dim() == 1:
            kw_I = kw_I.unsqueeze(0)

        # normalize embeddings
        v_I = normalize(v_I, p=2.0, dim=1)
        a_A = normalize(a_A, p=2.0, dim=1)
        label_I = normalize(dl_I, p=2.0, dim=1)
        plot_I = normalize(kw_I, p=2.0, dim=1)

        if energy_coeffient.numel() != a_A.size(0):
            raise ValueError("{}: music MFCC score has {} entries but there are {} music shots".format(
                video_name, energy_coeffient.numel(), a_A.size(0)))
        if a_A.size(0) > v_I.size(0):
            raise ValueError("{}: more music shots ({}) than movie shots ({})".format(video_name, a_A.size(0), v_I.size(0)))

        # predicted trailerness score and emotion score
        trailerness_pre, emotional_pre = model(v_I, a_A, label_I, plot_I, args.label_exist, args.plot_exist)

        # shot selection: top-J movie shots by trailerness, J = number of music shots
        shot_l = 0
        shot_r = int(v_I.size(0))
        movie_shots_index = torch.arange(shot_l, shot_r).to(device)
        new_trailerness_pre = trailerness_pre[movie_shots_index].T[0]
        _, topk_idx = torch.topk(new_trailerness_pre, k=a_A.size(0))
        choose_idx = [movie_shots_index[i].item() for i in topk_idx]

        # shot sorting: match emotion rank of the shots to the energy rank of the music shots
        top_emotional_pre = emotional_pre[choose_idx].T[0]
        _, sorted_idx = torch.sort(top_emotional_pre, dim=0)
        _, gt_sorted_idx = torch.sort(energy_coeffient, dim=0)

        generated_sequence = [1] * a_A.size(0)
        for i in range(len(gt_sorted_idx)):
            generated_sequence[gt_sorted_idx[i]] = choose_idx[sorted_idx[i]]

    return generated_sequence, trailerness_pre.T[0].detach().cpu().numpy()


# ------------------------------------------------------------------------------------------------
# Trailer assembly
# ------------------------------------------------------------------------------------------------

def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError("command failed:\n{}\n{}".format(" ".join(cmd), r.stderr[-2000:]))
    return r


def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open {}, please check the file path.".format(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def probe_frames(path):
    """(duration seconds, number of frames) of the first video stream."""
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
               "-show_entries", "stream=nb_read_packets,duration,r_frame_rate", "-of", "json", path]).stdout
    s = json.loads(out)["streams"][0]
    n = int(s.get("nb_read_packets", 0))
    num, den = map(int, s["r_frame_rate"].split("/"))
    dur = float(s.get("duration", n * den / num))
    return dur, n


def load_shot_info(path):
    """Returns {"shot_num": n, "shot_meta_list": [{"frame": [start, end]}, ...]}."""
    if path.endswith(".txt"):  # TransNet V2 scenes.txt: one "start end" frame pair per line
        scenes = np.loadtxt(path, dtype=np.int64).reshape(-1, 2)
        return {"shot_num": len(scenes), "shot_meta_list": [{"frame": [int(s), int(e)]} for s, e in scenes]}
    with open(path) as f:
        return json.load(f)


def load_music_seg(path, video_name):
    """List of music-shot end times in seconds (ruptures output). Accepts a list or {name: list}."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data[str(video_name)]
    return [float(x) for x in data]


def idx_to_seconds(fps, index):
    return int(index) / fps


def cal_movie_length(movie_info, fps):
    return [idx_to_seconds(fps, int(m["frame"][1]) - int(m["frame"][0])) for m in movie_info["shot_meta_list"]]


def cal_audio_length_rup(audio_info):
    ls, last = [], 0.
    for item in audio_info:
        ls.append(item - last)
        last = item
    return ls


def seg_video_by_timestamp(src_path, j, start_s, duration_s, out_dir):
    tgt_path = osp.join(out_dir, '{}.mp4'.format(j))
    run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "{:.3f}".format(max(start_s, 0.0)), "-i", src_path,
         "-t", "{:.3f}".format(duration_s), "-c:a", "aac", "-c:v", "libx264", tgt_path])
    print('{}-th shot cut ({:.2f}s from {:.2f}s).'.format(j, duration_s, start_s))


def plan_cuts_direct(select_shot_list, info, fps):
    cuts = []
    for i in select_shot_list:
        t0, t1 = info["shot_meta_list"][i]["frame"]
        cuts.append((idx_to_seconds(fps, t0), idx_to_seconds(fps, int(t1) - int(t0))))
    return cuts


def plan_cuts_adjust(select_shot_list, info, fps, audio_length, sig_score):
    """Authors' 'adjust_duration' logic: make each cut exactly as long as its music shot."""
    shot_length = cal_movie_length(info, fps)
    I = len(shot_length)
    meta = info["shot_meta_list"]
    cuts = []
    for j, i in enumerate(select_shot_list):
        if shot_length[i] >= audio_length[j]:
            mid = (idx_to_seconds(fps, meta[i]["frame"][0]) + idx_to_seconds(fps, meta[i]["frame"][1])) / 2.0
            cuts.append((mid - audio_length[j] / 2.0, audio_length[j]))
            continue
        difference = audio_length[j] - shot_length[i]
        l = r = i
        left_seconds = idx_to_seconds(fps, meta[i]["frame"][0])
        while difference > 0:
            if l > 0 and r < I - 1:
                if sig_score[l - 1] >= sig_score[r + 1]:
                    if shot_length[l - 1] >= difference:
                        left_seconds = idx_to_seconds(fps, meta[l - 1]["frame"][1]) - difference
                        difference = 0
                    else:
                        difference -= shot_length[l - 1]
                    l -= 1
                else:
                    difference = 0 if shot_length[r + 1] >= difference else difference - shot_length[r + 1]
                    r += 1
            elif r < I - 1:
                difference = 0 if shot_length[r + 1] >= difference else difference - shot_length[r + 1]
                r += 1
            elif l > 0:
                left_seconds = idx_to_seconds(fps, meta[l - 1]["frame"][1]) - difference
                difference = 0
                l -= 1
            else:
                break
        cuts.append((left_seconds, audio_length[j]))
    return cuts


def build_trailer(video_name, select_shot_list, args, sig_score=None):
    print('start trailer generation!')
    s_time = time.time()
    name = str(video_name)
    shots_dir = osp.join(args.output_dir, name, "shots")          # raw cuts, 0.mp4 ... J-1.mp4
    fade_dir = osp.join(args.output_dir, name, "shots_fade")      # cuts with fade in/out
    os.makedirs(shots_dir, exist_ok=True)
    os.makedirs(fade_dir, exist_ok=True)

    info = load_shot_info(args.shot_info)
    fps = get_video_fps(args.movie_path)
    print('movie fps: {}'.format(fps))

    if args.cut_mode == "adjust":
        audio_length = cal_audio_length_rup(load_music_seg(args.music_seg, name))
        cuts = plan_cuts_adjust(select_shot_list, info, fps, audio_length, sig_score)
    else:
        cuts = plan_cuts_direct(select_shot_list, info, fps)

    for j, (start, dur) in enumerate(cuts):
        seg_video_by_timestamp(args.movie_path, j, start, dur, shots_dir)

    print('adding fade in and fade out.')
    for j in range(len(cuts)):
        path_in = osp.join(shots_dir, "{}.mp4".format(j))
        path_out = osp.join(fade_dir, "{}.mp4".format(j))
        _, nframe = probe_frames(path_in)
        if nframe > 60:
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", path_in,
                 "-vf", "fade=in:0:10,fade=out:{}:8".format(int(nframe - 8)), path_out])
        else:
            run(["cp", path_in, path_out])

    print('joining all shots.')
    list_file = osp.join(args.output_dir, name, "concat.txt")
    with open(list_file, 'w') as f:
        for j in range(len(cuts)):
            f.write("file '{}'\n".format(osp.abspath(osp.join(fade_dir, "{}.mp4".format(j)))))

    joined = osp.join(args.output_dir, name, "trailer_{}.mp4".format(args.cut_mode))
    silent = osp.join(args.output_dir, name, "trailer_{}_silent.mp4".format(args.cut_mode))
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", joined])
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", joined, "-c:v", "copy", "-an", silent])
    result = silent

    if args.music_path:
        with_music = osp.join(args.output_dir, name, "trailer_{}_music.mp4".format(args.cut_mode))
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", args.music_path,
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", with_music])
        result = with_music

    print('trailer written to {} ({:.1f}s)'.format(result, time.time() - s_time))
    return result


# ------------------------------------------------------------------------------------------------

def main(argv=None):
    args = get_args(argv)
    device = pick_device(args.device)
    print("Inference start! device = {}".format(device))
    model = load_model(args, device)

    if args.all:
        names = sorted(f[:-4] for f in os.listdir(args.test_movie_shot_embs) if f.endswith(".npy"))
    elif args.video_name is not None:
        names = [args.video_name]
    else:
        raise SystemExit("give --video_name NAME or --all")

    sequences, failures = {}, {}
    for name in names:
        try:
            seq, sig = inference(model, args, name, device)
        except (FileNotFoundError, ValueError) as e:
            failures[name] = str(e)
            print("skip {}: {}".format(name, e))
            continue
        sequences[name] = seq
        print('{} generated_sequence: {}'.format(name, seq))
        if args.make_video:
            build_trailer(name, seq, args, sig_score=sig)

    if args.save_sequence:
        os.makedirs(osp.dirname(osp.abspath(args.save_sequence)), exist_ok=True)
        with open(args.save_sequence, "w") as f:
            json.dump(sequences, f, indent=1)
        print("saved {} sequences to {}".format(len(sequences), args.save_sequence))
    if failures:
        print("{} movie(s) failed: {}".format(len(failures), ", ".join(failures)))
    return sequences


if __name__ == "__main__":
    main()
