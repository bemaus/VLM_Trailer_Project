import csv, json, hashlib, time, argparse
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
import transformers
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

P = Path(__file__).resolve().parents[1]
ROOT = P.parent
SOURCE = P / 'outputs/ranked_scene_inventory.csv'
DATA = ROOT / 'Phase 2/data/phase1_final_dataset'
OUT = P / 'outputs/clip_embeddings'
MODEL = 'openai/clip-vit-base-patch32'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def features(x):
    if isinstance(x, torch.Tensor):
        return x
    if getattr(x, 'pooler_output', None) is not None:
        return x.pooler_output
    raise TypeError(f'Unexpected CLIP feature output: {type(x)}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = parser.parse_args()
    start = time.perf_counter()
    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r:int(r['shot_id']))
    assert [int(r['shot_id']) for r in rows] == list(range(3,68)), 'Unexpected eligible IDs'
    for r in rows:
        assert r['trailer_eligible'].lower() == 'true'
        assert r['verified_caption'].strip()
        path = DATA / r['keyframe']
        assert path.is_file(), f'Missing keyframe: {path}'
    if args.pilot:
        rows = [r for r in rows if int(r['shot_id']) in {3,44,53,59,63,65}]
    dest = OUT / ('pilot' if args.pilot else 'full')
    if dest.exists():
        raise FileExistsError(f'Output already exists: {dest}; archive before rerunning')
    device = torch.device(args.device)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; explicitly use --device cpu if needed')
    processor = CLIPProcessor.from_pretrained(MODEL, local_files_only=True)
    model = CLIPModel.from_pretrained(MODEL, local_files_only=True).float().to(device).eval()
    image_vectors, text_vectors, inventory = [], [], []
    with torch.inference_mode():
        for offset in range(0,len(rows),8):
            batch = rows[offset:offset+8]
            images = []
            for r in batch:
                path = DATA / r['keyframe']
                with Image.open(path) as im:
                    images.append(im.convert('RGB'))
                inventory.append({'shot_id':int(r['shot_id']), 'keyframe':r['keyframe'], 'keyframe_sha256':sha(path), 'verified_caption':r['verified_caption']})
            pixels = processor(images=images, return_tensors='pt')['pixel_values'].to(device)
            captions = [r['verified_caption'] for r in batch]
            tokens = processor.tokenizer(captions, padding=True, truncation=False, return_tensors='pt')
            if tokens['input_ids'].shape[1] > 77:
                raise ValueError('Caption exceeds CLIP context; inspect before truncation')
            tokens = {k:v.to(device) for k,v in tokens.items()}
            iv = features(model.get_image_features(pixel_values=pixels))
            tv = features(model.get_text_features(**tokens))
            for vec, target in [(iv,image_vectors),(tv,text_vectors)]:
                assert torch.isfinite(vec).all() and (vec.norm(dim=-1)>0).all()
                target.append(torch.nn.functional.normalize(vec.float(),dim=-1).cpu().numpy())
            print(f'Embedded {min(offset+8,len(rows))}/{len(rows)} shots',flush=True)
    I,T = np.concatenate(image_vectors),np.concatenate(text_vectors)
    for x in (I,T):
        assert x.shape == (len(rows),512) and np.isfinite(x).all()
        assert np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)
    ids = np.array([r['shot_id'] for r in inventory],dtype=np.int32)
    dest.mkdir(parents=True)
    np.savez_compressed(dest/'clip_embeddings.npz',shot_ids=ids,image_embeddings=I,text_embeddings=T)
    (dest/'embedding_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    summary = {'created_utc':datetime.now(timezone.utc).isoformat(),'mode':'pilot' if args.pilot else 'full','model':MODEL,'model_commit':getattr(model.config,'_commit_hash',None),'device':str(device),'torch':torch.__version__,'transformers':transformers.__version__,'precision':'float32','batch_size':8,'source_sha256':sha(SOURCE),'script_sha256':sha(Path(__file__)),'embedding_sha256':sha(dest/'clip_embeddings.npz'),'shot_ids':ids.tolist(),'image_shape':list(I.shape),'text_shape':list(T.shape),'normalization':'L2','wall_seconds':round(time.perf_counter()-start,3),'validation_status':'passed'}
    (dest/'embedding_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    for a,b in [(59,65),(53,63),(3,65)]:
        if a in ids and b in ids:
            i,j=ids.tolist().index(a),ids.tolist().index(b)
            v,t=float(I[i]@I[j]),float(T[i]@T[j])
            print(f'Pair {a}/{b}: visual={v:.4f} text={t:.4f} combined={.6*max(0,v)+.4*max(0,t):.4f}')

if __name__ == '__main__':
    main()
