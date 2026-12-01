import csv, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

P = Path(__file__).resolve().parents[1]
SRC = P/'outputs/clip_embeddings/full'
RANK = P/'outputs/ranked_scene_inventory.csv'
OUT = P/'outputs/redundancy'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok, msg):
    if not ok: raise ValueError(msg)
def main():
    summary=json.loads((SRC/'embedding_summary.json').read_text(encoding='utf-8-sig'))
    inventory=json.loads((SRC/'embedding_inventory.json').read_text(encoding='utf-8-sig'))
    path=SRC/'clip_embeddings.npz'
    require(summary['validation_status']=='passed' and summary['mode']=='full','Invalid embedding summary')
    require(sha(path)==summary['embedding_sha256'] and sha(RANK)==summary['source_sha256'],'Source hash mismatch')
    with RANK.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ranked={int(r['shot_id']):r for r in rows}
    with np.load(path,allow_pickle=False) as z:
        ids=z['shot_ids']; I=z['image_embeddings'].astype(np.float64); T=z['text_embeddings'].astype(np.float64)
    require(ids.tolist()==list(range(3,68))==summary['shot_ids']==[r['shot_id'] for r in inventory],'ID mismatch')
    require(len(rows)==65 and set(ranked)==set(ids.tolist()),'Rank inventory mismatch')
    for r in inventory:
        s=ranked[r['shot_id']]
        require(r['verified_caption']==s['verified_caption'] and r['keyframe']==s['keyframe'],'Caption/keyframe mismatch')
    for a in (I,T):
        require(a.shape==(65,512) and np.isfinite(a).all(),'Invalid embeddings')
        require(np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-4),'Embeddings not normalized')
    V=np.clip(I@I.T,-1,1); Tm=np.clip(T@T.T,-1,1)
    R=.6*np.maximum(V,0)+.4*np.maximum(Tm,0)
    for m in (V,Tm,R):
        require(np.allclose(m,m.T) and np.allclose(np.diag(m),1,atol=1e-4),'Invalid matrix')
    pairs=[]
    for i in range(65):
        for j in range(i+1,65):
            a,b=int(ids[i]),int(ids[j]); v,t,r=map(float,(V[i,j],Tm[i,j],R[i,j]))
            pairs.append(dict(shot_a=a,shot_b=b,visual_similarity=v,text_similarity=t,combined_similarity=r,midpoint_gap_sec=abs(float(ranked[a]['midpoint_sec'])-float(ranked[b]['midpoint_sec'])),same_batch=ranked[a]['batch_id']==ranked[b]['batch_id'],caption_a=ranked[a]['verified_caption'],caption_b=ranked[b]['verified_caption']))
    pairs.sort(key=lambda p:(-p['combined_similarity'],p['shot_a'],p['shot_b']))
    require(len(pairs)==2080,'Pair count mismatch')
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/'similarity_matrices.npz',shot_ids=ids,visual_similarity=V,text_similarity=Tm,combined_similarity=R)
    with (OUT/'pairwise_similarity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    stats={}
    for name in ('visual_similarity','text_similarity','combined_similarity'):
        x=np.array([p[name] for p in pairs]); stats[name]=dict(min=float(x.min()),max=float(x.max()),mean=float(x.mean()),std=float(x.std()),percentiles={str(q):float(np.percentile(x,q)) for q in (25,50,75,90,95,99)})
    bins={'below_0.65':0,'0.65_to_0.80':0,'0.80_to_0.90':0,'0.90_and_above':0}
    for p in pairs:
        r=p['combined_similarity']; bins['below_0.65' if r<.65 else '0.65_to_0.80' if r<.8 else '0.80_to_0.90' if r<.9 else '0.90_and_above']+=1
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),validation_status='passed',shot_count=65,pair_count=2080,embedding_sha256=sha(path),ranked_inventory_sha256=sha(RANK),script_sha256=sha(Path(__file__)),matrix_sha256=sha(OUT/'similarity_matrices.npz'),pairwise_csv_sha256=sha(OUT/'pairwise_similarity.csv'),weights={'visual':.6,'text':.4},statistics=stats,combined_similarity_bins=bins,diagnostic_pairs=[p for p in pairs if (p['shot_a'],p['shot_b']) in {(59,65),(53,63),(3,65)}],top20=pairs[:20])
    (OUT/'redundancy_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
