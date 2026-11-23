import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
import sys
import argparse
import subprocess
import ffmpeg

def read_txt_to_numpy(file_path):
    try:
        data = np.loadtxt(file_path)
        return data
    except OSError as e:
        print(f"Error reading file {file_path}: {e}")
        return None


def scan_line_in_numpy(scene_np):
    segments = []
    for row in scene_np:
        start, end = int(row[0]), int(row[1])
        segments.append((start, end))
    return segments

def get_frame_rate(video_path):
    probe = ffmpeg.probe(video_path, v='error', select_streams='v:0', show_entries='stream=r_frame_rate')
    r_frame_rate = probe['streams'][0]['r_frame_rate']
    num, denom = map(int, r_frame_rate.split('/'))
    return num / denom


def frame_to_time(frame, frame_rate):
    seconds = frame / frame_rate
    return seconds


def cut_video(input_video, start_frame, end_frame, output_file, frame_rate):
    start_time = frame_to_time(start_frame, frame_rate)
    end_time = frame_to_time(end_frame, frame_rate)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", input_video,
        "-ss", str(start_time),
        "-to", str(end_time),
        "-c:v", "libx264",
        "-c:a", "aac",
        output_file
    ]
    subprocess.run(cmd)


class TransNetV2:

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), "transnetv2-weights/")
            if not os.path.isdir(model_dir):
                raise FileNotFoundError(f"[TransNetV2] ERROR: {model_dir} is not a directory.")
            else:
                print(f"[TransNetV2] Using weights from {model_dir}.")

        self._input_size = (27, 48, 3)

        try:
            self._model = tf.saved_model.load(model_dir)
        except OSError as exc:
            raise IOError(f"[TransNetV2] It seems that files in {model_dir} are corrupted or missing. "
                          f"Re-download them manually and retry. For more info, see: "
                          f"https://github.com/soCzech/TransNetV2/issues/1#issuecomment-647357796") from exc

    def predict_raw(self, frames: np.ndarray):
        assert len(frames.shape) == 5 and frames.shape[2:] == self._input_size, \
            "[TransNetV2] Input shape must be [batch, frames, height, width, 3]."
        frames = tf.cast(frames, tf.float32)

        logits, dict_ = self._model(frames)
        single_frame_pred = tf.sigmoid(logits)
        all_frames_pred = tf.sigmoid(dict_["many_hot"])

        return single_frame_pred, all_frames_pred

    def predict_frames(self, frames: np.ndarray):
        assert len(frames.shape) == 4 and frames.shape[1:] == self._input_size, \
            "[TransNetV2] Input shape must be [frames, height, width, 3]."

        def input_iterator():
            # return windows of size 100 where the first/last 25 frames are from the previous/next batch
            # the first and last window must be padded by copies of the first and last frame of the video
            no_padded_frames_start = 25
            no_padded_frames_end = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)  # 25 - 74

            start_frame = np.expand_dims(frames[0], 0)
            end_frame = np.expand_dims(frames[-1], 0)
            padded_inputs = np.concatenate(
                [start_frame] * no_padded_frames_start + [frames] + [end_frame] * no_padded_frames_end, 0
            )

            ptr = 0
            while ptr + 100 <= len(padded_inputs):
                out = padded_inputs[ptr:ptr + 100]
                ptr += 50
                yield out[np.newaxis]

        predictions = []

        for inp in input_iterator():
            single_frame_pred, all_frames_pred = self.predict_raw(inp)
            predictions.append((single_frame_pred.numpy()[0, 25:75, 0],
                                all_frames_pred.numpy()[0, 25:75, 0]))

            print("\r[TransNetV2] Processing video frames {}/{}".format(
                min(len(predictions) * 50, len(frames)), len(frames)
            ), end="")
        print("")

        single_frame_pred = np.concatenate([single_ for single_, all_ in predictions])
        all_frames_pred = np.concatenate([all_ for single_, all_ in predictions])

        return single_frame_pred[:len(frames)], all_frames_pred[:len(frames)]  # remove extra padded frames

    def predict_video(self, video_fn: str):
        try:
            import ffmpeg
        except ModuleNotFoundError:
            raise ModuleNotFoundError("For `predict_video` function `ffmpeg` needs to be installed in order to extract "
                                      "individual frames from video file. Install `ffmpeg` command line tool and then "
                                      "install python wrapper by `pip install ffmpeg-python`.")

        print("[TransNetV2] Extracting frames from {}".format(video_fn))
        video_stream, err = ffmpeg.input(video_fn).output(
            "pipe:", format="rawvideo", pix_fmt="rgb24", s="48x27"
        ).run(capture_stdout=True, capture_stderr=True)

        video = np.frombuffer(video_stream, np.uint8).reshape([-1, 27, 48, 3])
        return (video, *self.predict_frames(video))

    @staticmethod
    def predictions_to_scenes(predictions: np.ndarray, threshold: float = 0.5):
        predictions = (predictions > threshold).astype(np.uint8)

        scenes = []
        t, t_prev, start = -1, 0, 0
        for i, t in enumerate(predictions):
            if t_prev == 1 and t == 0:
                start = i
            if t_prev == 0 and t == 1 and i != 0:
                scenes.append([start, i])
            t_prev = t
        if t == 0:
            scenes.append([start, i])

        # just fix if all predictions are 1
        if len(scenes) == 0:
            return np.array([[0, len(predictions) - 1]], dtype=np.int32)

        return np.array(scenes, dtype=np.int32)

    @staticmethod
    def visualize_predictions(frames: np.ndarray, predictions):
        from PIL import Image, ImageDraw

        if isinstance(predictions, np.ndarray):
            predictions = [predictions]

        ih, iw, ic = frames.shape[1:]
        width = 25

        # pad frames so that length of the video is divisible by width
        # pad frames also by len(predictions) pixels in width in order to show predictions
        pad_with = width - len(frames) % width if len(frames) % width != 0 else 0
        frames = np.pad(frames, [(0, pad_with), (0, 1), (0, len(predictions)), (0, 0)])

        predictions = [np.pad(x, (0, pad_with)) for x in predictions]
        height = len(frames) // width

        img = frames.reshape([height, width, ih + 1, iw + len(predictions), ic])
        img = np.concatenate(np.split(
            np.concatenate(np.split(img, height), axis=2)[0], width
        ), axis=2)[0, :-1]

        img = Image.fromarray(img)
        draw = ImageDraw.Draw(img)

        # iterate over all frames
        for i, pred in enumerate(zip(*predictions)):
            x, y = i % width, i // width
            x, y = x * (iw + len(predictions)) + iw, y * (ih + 1) + ih - 1

            # we can visualize multiple predictions per single frame
            for j, p in enumerate(pred):
                color = [0, 0, 0]
                color[(j + 1) % 3] = 255

                value = round(p * (ih - 1))
                if value != 0:
                    draw.line((x + j, y, x + j, y - value), fill=tuple(color), width=1)
        return img

def main(file, output_file):
    if os.path.exists(output_file + ".scenes.txt"):
        print(f"[TransNetV2] {output_file}.scenes.txt already exists. Skipping detection for {file}.", file=sys.stderr)

    else:
        video_frames, single_frame_predictions, all_frame_predictions = model.predict_video(file)

        predictions = np.stack([single_frame_predictions, all_frame_predictions], 1)

        np.savetxt(output_file + ".predictions.txt", predictions, fmt="%.6f")

        scenes = model.predictions_to_scenes(single_frame_predictions)
        np.savetxt(output_file + ".scenes.txt", scenes, fmt="%d")


if __name__ == "__main__":
    # Mac version: paths are arguments, and the second (cutting) pass uses the same film instead of a
    # hard-coded path on the authors' server. TensorFlow: pip install tensorflow
    # Weights: git clone https://github.com/soCzech/TransNetV2 (needs git-lfs), then pass
    #   --weights TransNetV2/inference/transnetv2-weights/
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=None, help="path to TransNet V2 weights, tries to infer the location if not specified")
    parser.add_argument("--input_video", type=str, help="one film (use the intra-coded 320p version)")
    parser.add_argument("--movie_dir", type=str, help="or: a folder of films")
    parser.add_argument("--info_dir", type=str, default="./transnetv2_info")
    parser.add_argument("--segments_dir", type=str, default="./transnetv2_segments")
    parser.add_argument("--no_cut", action="store_true", help="only detect shots, don't write shot clips")
    args = parser.parse_args()
    model = TransNetV2(args.weights)

    if args.input_video:
        movies = [args.input_video]
    elif args.movie_dir:
        movies = [os.path.join(args.movie_dir, m) for m in sorted(os.listdir(args.movie_dir)) if not m.startswith(".")]
    else:
        parser.error("give --input_video or --movie_dir")

    for input_movie in movies:
        movie = os.path.basename(input_movie)
        print("Movie {} is processing".format(movie))
        os.makedirs(args.info_dir, exist_ok=True)
        output_file = os.path.join(args.info_dir, os.path.splitext(movie)[0])
        main(input_movie, output_file)
        if args.no_cut:
            continue

        # Split the film into shot clips 1.mp4, 2.mp4, ... (input for extract_video_embs.py)
        frame_rate = get_frame_rate(input_movie)
        output_dir = os.path.join(args.segments_dir, os.path.splitext(movie)[0])
        os.makedirs(output_dir, exist_ok=True)
        segments = scan_line_in_numpy(np.loadtxt(output_file + ".scenes.txt").reshape(-1, 2))
        for i, (start_frame, end_frame) in enumerate(segments):
            out = os.path.join(output_dir, f"{i + 1}.mp4")
            if not os.path.exists(out):
                cut_video(input_movie, start_frame, end_frame, out, frame_rate)
        print("{} shots written to {}".format(len(segments), output_dir))
