import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import CLIPModel, CLIPProcessor
import importlib

u = importlib.import_module('05a_generate_clip_embeddings')
P = Path(__file__).resolve().parents[1]
E = P/'outputs/clip_embeddings/full'
R = P/'outputs/ranked_scene_inventory.csv'
C = P/'data/trailer_experiment_config.json'
O = P/'outputs/selection/baselines'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',choices=['cuda','cpu'],default='cuda'); args=ap.parse_args()
    start=time.perf_counter(); cfg=load(C); summary=load(E/'embedding_summary.json'); b=cfg['clip_baseline']; prompts=b['prompts']
    assert len(prompts)==6 and len(set(prompts))==6 and all(p.strip() for p in prompts)
    assert b['model']==summary['model'] and b['aggregation']=='mean_cosine_similarity'
    assert abs(cfg['redundancy']['visual_weight']+cfg['redundancy']['text_weight']-1)<1e-9
    assert summary['validation_status']=='passed' and sha(R)==summary['source_sha256']
    assert sha(E/'clip_embeddings.npz')==summary['embedding_sha256']
    with np.load(E/'clip_embeddings.npz',allow_pickle=False) as z:
        ids=z['shot_ids'].tolist(); I=z['image_embeddings']
    assert ids==list(range(3,68)) and I.shape==(65,512) and np.isfinite(I).all()
    assert np.allclose(np.linalg.norm(I,axis=1),1,atol=1e-5)
    O.mkdir(parents=True,exist_ok=True)
    paths=[O/n for n in ('clip_relevance_scores.csv','clip_prompt_embeddings.npz','clip_relevance_summary.json')]
    if any(p.exists() for p in paths): raise FileExistsError('Archive existing baseline outputs before rerunning')
    from huggingface_hub import snapshot_download
    snapshot=Path(snapshot_download(b['model'],local_files_only=True))
    processor=CLIPProcessor.from_pretrained(str(snapshot),local_files_only=True)
    model=CLIPModel.from_pretrained(str(snapshot),local_files_only=True).float().to(args.device).eval()
    tokens=processor.tokenizer(prompts,padding=True,truncation=False,return_tensors='pt')
    assert tokens['input_ids'].shape[1]<=77
    with torch.inference_mode():
        v=u.features(model.get_text_features(**{k:x.to(args.device) for k,x in tokens.items()}))
        assert torch.isfinite(v).all() and (v.norm(dim=-1)>0).all()
        Q=torch.nn.functional.normalize(v.float(),dim=-1).cpu().numpy()
    assert Q.shape==(6,512) and np.allclose(np.linalg.norm(Q,axis=1),1,atol=1e-5)
    S=np.clip(I@Q.T,-1,1); means=S.mean(axis=1); order=sorted(range(65),key=lambda i:(-float(means[i]),ids[i]))
    with paths[0].open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['shot_id','clip_rank','clip_relevance']+[f'prompt_{j+1}' for j in range(6)])
        for rank,i in enumerate(order,1): w.writerow([ids[i],rank,float(means[i]),*map(float,S[i])])
    np.savez_compressed(paths[1],prompt_embeddings=Q,prompts=np.array(prompts))
    result=dict(validation_status='passed',model=b['model'],prompt_model_revision=snapshot.name,image_model_revision=summary.get('model_commit'),revision_match_verified=summary.get('model_commit')==snapshot.name,device=args.device,torch=torch.__version__,transformers=transformers.__version__,prompts=prompts,score_shape=list(S.shape),score_min=float(means.min()),score_max=float(means.max()),score_mean=float(means.mean()),top10=[dict(shot_id=ids[i],score=float(means[i])) for i in order[:10]],config_sha256=sha(C),source_embedding_sha256=sha(E/'clip_embeddings.npz'),script_sha256=sha(Path(__file__)),scores_sha256=sha(paths[0]),prompt_embeddings_sha256=sha(paths[1]),wall_seconds=round(time.perf_counter()-start,3))
    paths[2].write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
