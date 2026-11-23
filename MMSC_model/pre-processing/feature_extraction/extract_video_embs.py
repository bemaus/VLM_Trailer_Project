"""ImageBind (1024-d) embedding of every movie shot clip.

Needs ImageBind:  pip install git+https://github.com/facebookresearch/ImageBind.git
(the ~4.5 GB imagebind_huge weights download on first run). Runs on CPU; slow but fine for one film.

  python extract_video_embs.py --save_shot_base ./transnetv2_segments/myfilm.mp4_splits \
      --save_video_embs_dir ./video_embs --name myfilm
"""
import argparse
import os
import os.path as osp

import numpy as np
import torch
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save_shot_base", type=str, default='./results/shot_split_video',
                        help="folder of shot clips 1.mp4, 2.mp4, ... (from shot_segmentation_transnetv2.py)")
    parser.add_argument("--save_video_embs_dir", type=str, default='./video_embs')
    parser.add_argument("--name", type=str, default=None, help="output file name (default: folder name)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.save_video_embs_dir, exist_ok=True)
    video_name = args.name or osp.basename(osp.normpath(args.save_shot_base))
    save_embs_path = osp.join(args.save_video_embs_dir, video_name + '.npy')

    print('Start encoding video embeddings on {}.'.format(args.device))
    model = imagebind_model.imagebind_huge(pretrained=True)
    model.eval()
    model.to(args.device)

    video_files = sorted((f for f in os.listdir(args.save_shot_base) if f.endswith(".mp4")),
                         key=lambda x: int(str(x)[:-4].split('_')[-1]))
    video_paths = [osp.join(args.save_shot_base, f) for f in video_files]

    embs = []
    for k, path in enumerate(video_paths):
        inputs = {ModalityType.VISION: data.load_and_transform_video_data([path], args.device)}
        with torch.no_grad():
            embeddings = model(inputs)
        embs.append(embeddings[ModalityType.VISION].detach().cpu().numpy())
        print('\r{}/{} shots'.format(k + 1, len(video_paths)), end='')
    print()

    out = np.concatenate(embs, axis=0)
    np.save(save_embs_path, out)
    print('Video encoded. Embeddings shape {}, saved to {}'.format(out.shape, save_embs_path))
