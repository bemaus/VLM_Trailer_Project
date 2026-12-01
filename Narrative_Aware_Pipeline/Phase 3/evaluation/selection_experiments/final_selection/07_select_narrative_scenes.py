import csv, json, hashlib, math, itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
O=P/'outputs'; D=O/'redundancy'; B=O/'selection/baselines'; C=P/'data/trailer_experiment_config.json'; R=O/'ranked_scene_inventory.csv'
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def feasible(A,shots,k,target):
    left=k-len(A); caps=sorted((v['cap'] for i,v in shots.items() if i not in A),reverse=True)
    return 0<=left<=len(caps) and sum(shots[i]['cap'] for i in A)+sum(caps[:left])>=target-1e-8

def choose(shots,scores,M,bins,k,target,tau,lam,beta):
    A=[]; trace=[]
    while len(A)<k:
        used={bins[i] for i in A}; candidates=[]
        for i in shots:
            if i in A or not feasible(A+[i],shots,k,target): continue
            penalty=lam*max(0.,(max((M[i-3,j-3] for j in A),default=0.)-tau)/(1-tau))
            bonus=beta if bins[i] not in used else 0.
            adjusted=scores[i]-penalty+bonus
            candidates.append((i,penalty,bonus,adjusted))
        require(bool(candidates),'No feasible continuation')
        i,p,b,s=min(candidates,key=lambda x:(-round(x[3],10),x[0]))
        trace.append(dict(shot_id=i,base_score=scores[i],redundancy_penalty=float(p),temporal_bonus=b,adjusted_score=float(s),temporal_bin=bins[i]))
        A.append(i)
    return A,trace

def manifest(A,shots,k,target,lo,hi):
    low,high=lo,hi
    for _ in range(80):
        h=(low+high)/2
        if sum(min(h,shots[i]['cap']) for i in A)<target: low=h
        else: high=h
    clips=[]
    for i in sorted(A):
        v=shots[i]; d=min(high,v['cap']); a=v['mid']-d/2; b=v['mid']+d/2
        require(a>=v['start']-1e-8 and b<=v['end']+1e-8 and lo-1e-8<=d<=hi+1e-8,'Clip boundary failure')
        clips.append(dict(shot_id=i,start_sec=round(a,6),end_sec=round(b,6),duration_sec=round(d,6),source_start_sec=v['start'],source_end_sec=v['end']))
    total=sum(c['duration_sec'] for c in clips)
    require(len(set(A))==k and abs(total-target)<1e-5,'Manifest invalid')
    return dict(selection_order=A,clip_count=k,total_duration_sec=round(total,6),clips=clips)

def main():
    cfg=load(C); basefile=B/'baseline_selection_v2.json'; base=load(basefile); summary=load(D/'redundancy_summary.json'); cal=load(D/'redundancy_calibration.json'); matrix=D/'similarity_matrices.npz'
    require(base['validation_status']==summary['validation_status']==cal['validation_status']=='passed','Upstream validation failed')
    require(sha(C)==base['config_sha256'] and sha(R)==base['ranked_inventory_sha256']==summary['ranked_inventory_sha256']==cal['ranked_inventory_sha256'],'Input hash mismatch')
    require(sha(matrix)==summary['matrix_sha256']==cal['matrix_sha256'],'Matrix hash mismatch')
    rc=cfg['redundancy']; tau=float(rc['activation_threshold']); lam=float(rc['penalty_coefficient'])
    require(rc['visual_weight']==.6 and rc['text_weight']==.4 and tau==.85 and lam==2 and not rc['hard_exclusion'],'Redundancy configuration mismatch')
    k=base['clip_count']; target=base['target_duration_sec']; lo=cfg['minimum_clip_duration_sec']; hi=cfg['maximum_clip_duration_sec']
    require(k==12 and target==cfg['target_duration_sec']==54 and lo==2 and hi==6 and cfg['clip_trim_policy']=='centered' and cfg['playback_order']=='chronological' and not cfg['allow_duplicate_shots'],'Protocol mismatch')
    with R.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    require(sorted(int(r['shot_id']) for r in rows)==list(range(3,68)) and set(cfg['excluded_shot_ids'])=={1,2,68,69,70,71},'Inventory mismatch')
    shots={}; scores={}
    for r in rows:
        i=int(r['shot_id']); a,b=float(r['start_sec']),float(r['end_sec']); score=float(r['score_primary'])
        require(math.isfinite(a+b+score) and 0<=a<b<=cfg['source_duration_sec'] and b-a>=lo-1e-8,'Invalid shot')
        expected=sum(float(r[f])*w for f,w in cfg['narrative_weights'].items())-cfg['spoiler_penalty']*float(r['spoiler_risk'])
        require(abs(score-expected)<1e-6,'Weighted score mismatch')
        shots[i]=dict(start=a,end=b,mid=(a+b)/2,cap=min(hi,b-a)); scores[i]=score
    with np.load(matrix,allow_pickle=False) as z:
        require(z['shot_ids'].tolist()==list(range(3,68)),'Matrix IDs mismatch'); M=z['combined_similarity'].astype(float)
    require(M.shape==(65,65) and np.isfinite(M).all() and np.allclose(M,M.T) and np.allclose(np.diag(M),1,atol=1e-4) and M.min()>=0 and M.max()<=1.000001,'Invalid similarity matrix')
    a=min(v['start'] for v in shots.values()); b=max(v['end'] for v in shots.values()); bins={i:min(6,int(7*(v['mid']-a)/(b-a)))+1 for i,v in shots.items()}
    def metrics(A):
        y=np.array([M[i-3,j-3] for i,j in itertools.combinations(A,2)])
        return dict(mean_base_score=float(np.mean([scores[i] for i in A])),mean_similarity=float(y.mean()),max_similarity=float(y.max()),pairs_above_085=int((y>.85).sum()),temporal_bins_covered=len({bins[i] for i in A}),bin_counts={str(j):sum(bins[i]==j for i in A) for j in range(1,8)})
    methods={}
    for name,m in base['methods'].items():
        A=m['selection_order']; require(len(A)==len(set(A))==k and all(i in shots for i in A),'Invalid baseline IDs'); methods[name]=dict(m,metrics=metrics(A))
    for name,l,beta in [('A1_weighted',0.,0.),('A2_redundancy',lam,0.),('P1_proposed',lam,2.)]:
        A,trace=choose(shots,scores,M,bins,k,target,tau,l,beta)
        methods[name]=dict(method=name,**manifest(A,shots,k,target,lo,hi),trace=trace,metrics=metrics(A))
    out=O/'selection/narrative_selection.json'; require(not out.exists(),'Output exists; archive before rerun')
    payload=dict(validation_status='passed',config_sha256=sha(C),ranked_inventory_sha256=sha(R),matrix_sha256=sha(matrix),baseline_sha256=sha(basefile),script_sha256=sha(Path(__file__)),parameters=dict(clip_count=k,target_duration_sec=target,threshold=tau,penalty_coefficient=lam,temporal_bonus=2.,temporal_bin_count=7,bin_edges_sec=[a+j*(b-a)/7 for j in range(8)],temporal_policy='soft bonus for previously unrepresented bin'),methods=methods)
    out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    for name,m in methods.items(): print(name,m['selection_order'],json.dumps(m['metrics']))
    print('Saved:',out)
if __name__=='__main__': main()
