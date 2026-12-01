import csv, json, hashlib, itertools
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
P=Path(__file__).resolve().parents[1]
D=P/'outputs/redundancy'; RANK=P/'outputs/ranked_scene_inventory.csv'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def main():
    matrix=D/'similarity_matrices.npz'; pairsfile=D/'pairwise_similarity.csv'
    summary=json.loads((D/'redundancy_summary.json').read_text(encoding='utf-8-sig'))
    for p,k in [(matrix,'matrix_sha256'),(pairsfile,'pairwise_csv_sha256'),(RANK,'ranked_inventory_sha256')]: require(sha(p)==summary[k],f'Hash mismatch: {p}')
    ids=list(range(3,68)); expected=set(itertools.combinations(ids,2))
    with np.load(matrix,allow_pickle=False) as z:
        require(z['shot_ids'].tolist()==ids,'ID mismatch'); R=z['combined_similarity'].astype(float)
    require(R.shape==(65,65) and np.isfinite(R).all() and np.allclose(R,R.T) and np.allclose(np.diag(R),1,atol=1e-4) and R.min()>=0 and R.max()<=1.000001,'Invalid matrix')
    pairs=readcsv(pairsfile); keys=[(int(p['shot_a']),int(p['shot_b'])) for p in pairs]
    require(len(keys)==2080 and set(keys)==expected,'Pair inventory invalid')
    for p,(a,b) in zip(pairs,keys): require(abs(float(p['combined_similarity'])-R[a-3,b-3])<1e-9,'Pair value mismatch')
    rows=readcsv(RANK); scores={int(r['shot_id']):float(r['score_primary']) for r in rows}
    require(len(rows)==65 and set(scores)==set(ids) and all(np.isfinite(v) for v in scores.values()),'Rank inventory invalid')
    ranked=sorted(rows,key=lambda r:int(r['rank_primary'])); top=[int(r['shot_id']) for r in ranked[:10]]
    require([int(r['rank_primary']) for r in ranked]==list(range(1,66)),'Rank positions invalid')
    x=R[np.triu_indices(65,1)]
    def metrics(selected):
        y=np.array([R[a-3,b-3] for a,b in itertools.combinations(selected,2)])
        return dict(shot_ids=selected,mean_similarity=float(y.mean()),max_similarity=float(y.max()),pairs_above_085=int((y>.85).sum()),mean_base_score=float(np.mean([scores[i] for i in selected])))
    experiments=[]
    for tau in (.80,.85,.90):
        for lam in (0.,1.,2.,3.):
            A=[]; trace=[]
            while len(A)<10:
                def penalty(i): return lam*max(0.,(max((R[i-3,j-3] for j in A),default=0.)-tau)/(1-tau))
                i=min((i for i in ids if i not in A),key=lambda i:(-round(scores[i]-penalty(i),10),i))
                trace.append(dict(shot_id=i,base_score=scores[i],penalty=penalty(i),adjusted_score=scores[i]-penalty(i))); A.append(i)
            experiments.append(dict(threshold=tau,coefficient=lam,**metrics(A),trace=trace))
    sensitivity=[]
    for tau in (.75,.80,.85,.87,.90,.92,.95):
        y=2*(x[x>tau]-tau)/(1-tau)
        sensitivity.append(dict(threshold=tau,active_pairs=len(y),percentage=100*len(y)/len(x),mean_active_penalty=float(y.mean()) if len(y) else None,max_penalty=float(y.max()) if len(y) else 0.))
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),validation_status='passed',unique_pairs=len(expected),matrix_sha256=sha(matrix),ranked_inventory_sha256=sha(RANK),pairwise_csv_sha256=sha(pairsfile),script_sha256=sha(Path(__file__)),primary_parameters=dict(threshold=.85,coefficient=2.,hard_exclusion=False),threshold_sensitivity=sensitivity,weighted_top10=metrics(top),diagnostic_experiments=experiments,limitation='Fixed ten-shot diagnostic only; no duration or temporal coverage constraints; not final trailers.')
    out=D/'redundancy_calibration.json'; out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Pair integrity: PASSED (2080 unique pairs)'); print('Weighted top 10:',json.dumps(result['weighted_top10']))
    for e in experiments: print(f"tau={e['threshold']:.2f} lambda={e['coefficient']:.1f} mean={e['mean_similarity']:.4f} high_pairs={e['pairs_above_085']} base_score={e['mean_base_score']:.3f} IDs={e['shot_ids']}")
    print('Saved:',out)
if __name__=='__main__': main()
