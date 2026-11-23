"""CLAP (512-d) embedding of every music shot.

The released model's audio branch takes 512-d inputs (model.py: d_model=512, nn.Linear(512, ...)),
which matches CLAP as the paper says, not ImageBind (1024-d) as the authors' original script used.
The authors don't say which CLAP checkpoint they used; this uses laion_clap's default
(630k-audioset, no fusion). Your own-music features may therefore differ slightly from theirs.

Needs:  pip install laion-clap   (downloads a ~600 MB checkpoint on first run)

  python extract_audio_embs.py --save_bar_base ./seg_audio_shots/music --save_audio_embs_dir ./audio_embs --name myfilm
"""
import argparse
import os
import os.path as osp

import numpy as np
import torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save_bar_base", type=str, default='./seg_audio_shots',
                        help="folder of music shots 0.wav, 1.wav, ... (from audio_segmentation_ruptures.py)")
    parser.add_argument("--save_audio_embs_dir", type=str, default='./audio_embs')
    parser.add_argument("--name", type=str, default=None, help="output name; must equal the movie's video_name")
    parser.add_argument("--clap_ckpt", type=str, default=None, help="optional CLAP checkpoint path")
    args = parser.parse_args()

    import laion_clap

    os.makedirs(args.save_audio_embs_dir, exist_ok=True)
    name = args.name or osp.basename(osp.normpath(args.save_bar_base))
    save_embs_path = osp.join(args.save_audio_embs_dir, name + '.npy')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = laion_clap.CLAP_Module(enable_fusion=False, device=device)
    if args.clap_ckpt:
        model.load_ckpt(args.clap_ckpt)
    else:
        model.load_ckpt()

    audio_files = sorted((f for f in os.listdir(args.save_bar_base) if f.endswith(".wav")),
                         key=lambda x: int(str(x).split('.')[0]))
    audio_paths = [osp.join(args.save_bar_base, f) for f in audio_files]

    with torch.no_grad():
        emb = model.get_audio_embedding_from_filelist(x=audio_paths, use_tensor=False)
    np.save(save_embs_path, emb.astype(np.float32))
    print('Music shots in {} encoded. Shape {}, saved to {}'.format(args.save_bar_base, emb.shape, save_embs_path))
