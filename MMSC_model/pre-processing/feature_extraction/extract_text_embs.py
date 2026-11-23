"""ImageBind (1024-d) text embeddings of the movie metadata (category labels and plot keywords),
and of any other list of sentences (used for narration placement).

Needs ImageBind:  pip install git+https://github.com/facebookresearch/ImageBind.git

  # metadata of one film (labels are joined into one sentence, as the authors did)
  python extract_text_embs.py --name myfilm --labels "Action, Epic, Drama" \
      --keywords "war" "revenge" "naval battle" --out_root .
  -> ./movie_label_embs/myfilm.npy (1 x 1024) and ./movie_keywords_embs/myfilm.npy (K x 1024)

  # authors' json format: {movie: {"label": [...]}} and {movie: [keyword, ...]}
  python extract_text_embs.py --labels_json labels.json --keywords_json keywords.json --out_root .

  # arbitrary sentences, one per line or a json list / {id: text} dict -> one npy
  python extract_text_embs.py --sentences narration.txt --out sentences.npy
"""
import argparse
import json
import os
import os.path as osp
import warnings

import numpy as np
import torch
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

warnings.filterwarnings('ignore')
_model = None


def encode(texts, device):
    global _model
    if _model is None:
        _model = imagebind_model.imagebind_huge(pretrained=True).eval().to(device)
    with torch.no_grad():
        out = _model({ModalityType.TEXT: data.load_and_transform_text(list(texts), device)})
    return out[ModalityType.TEXT].detach().cpu().numpy()


def read_sentences(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            keys = sorted(obj, key=lambda k: int(k) if str(k).isdigit() else k)
            return [obj[k] if isinstance(obj[k], str) else obj[k]["text"] for k in keys]
        return [o if isinstance(o, str) else o["text"] for o in obj]
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--name", type=str)
    p.add_argument("--labels", type=str, help="comma-separated category labels")
    p.add_argument("--keywords", type=str, nargs="+", help="plot keywords")
    p.add_argument("--labels_json", type=str)
    p.add_argument("--keywords_json", type=str)
    p.add_argument("--out_root", type=str, default=".")
    p.add_argument("--sentences", type=str, help="txt/json of sentences to embed")
    p.add_argument("--out", type=str, help="output npy for --sentences")
    args = p.parse_args()

    if args.sentences:
        emb = encode(read_sentences(args.sentences), args.device)
        np.save(args.out, emb)
        print("{} sentences -> {} {}".format(emb.shape[0], args.out, emb.shape))
        raise SystemExit

    label_dir = osp.join(args.out_root, "movie_label_embs")
    kw_dir = osp.join(args.out_root, "movie_keywords_embs")
    os.makedirs(label_dir, exist_ok=True)
    os.makedirs(kw_dir, exist_ok=True)

    labels, keywords = {}, {}
    if args.labels_json:
        with open(args.labels_json, encoding="utf-8") as f:
            labels = {k: ', '.join(v["label"]) for k, v in json.load(f).items()}
    if args.keywords_json:
        with open(args.keywords_json, encoding="utf-8") as f:
            keywords = json.load(f)
    if args.name and args.labels:
        labels[args.name] = args.labels
    if args.name and args.keywords:
        keywords[args.name] = args.keywords

    for movie, label in labels.items():
        emb = encode([label], args.device)
        np.save(osp.join(label_dir, "{}.npy".format(movie)), emb)
        print("labels of {}: {}".format(movie, emb.shape))
    for movie, kws in keywords.items():
        emb = encode(kws, args.device)
        np.save(osp.join(kw_dir, "{}.npy".format(movie)), emb)
        print("keywords of {}: {}".format(movie, emb.shape))
