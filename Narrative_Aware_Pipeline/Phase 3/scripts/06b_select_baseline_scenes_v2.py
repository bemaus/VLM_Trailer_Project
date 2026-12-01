import csv, json, hashlib, math
from pathlib import Path
P=Path(__file__).resolve().parents[1]
C=P/'data/trailer_experiment_config.json'; R=P/'outputs/ranked_scene_inventory.csv'; O=P/'outputs/selection/baselines'
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def select(order,shots,k,target):
    chosen=[]
    for i in order:
        trial=chosen+[i]; remaining=k-len(trial)
        if remaining<0: break
        available=sorted((shots[j]['cap'] for j in shots if j not in trial),reverse=True)
        if len(available)>=remaining and sum(shots[j]['cap'] for j in trial)+sum(available[:remaining])>=target-1e-8:
            chosen=trial
        if len(chosen)==k: break
    if len(chosen)!=k: raise ValueError('No feasible selection')
    return chosen
def uniform_optimal(shots, targets, target):
    # Integer milliseconds; ordered matching, exact minimum total deviation.
    k=len(targets); goal=round(target*1000)
    states=[{} for _ in range(k+1)]; states[0][0]=(0.0,())
    for i in sorted(shots, key=lambda i:(shots[i]['mid'],i)):
        cap=round(shots[i]['cap']*1000)
        if abs(cap/1000-shots[i]['cap'])>1e-7:
            raise ValueError('Source capacity is not millisecond aligned')
        for j in range(k-1,-1,-1):
            cost=abs(shots[i]['mid']-targets[j])
            for capacity,(old,path) in states[j].items():
                newcap=min(goal,capacity+cap)
                candidate=(old+cost,path+(i,))
                previous=states[j+1].get(newcap)
                if previous is None or candidate<previous:
                    states[j+1][newcap]=candidate
    if goal not in states[k]: raise ValueError('No feasible uniform selection')
    return list(states[k][goal][1])

def main():
    cfg=load(C); s=load(O/'clip_relevance_summary.json'); cp=O/'clip_relevance_scores.csv'
    assert s['validation_status']=='passed' and sha(C)==s['config_sha256'] and sha(cp)==s['scores_sha256']
    e=P/'outputs/clip_embeddings/full'; es=load(e/'embedding_summary.json')
    assert sha(R)==es['source_sha256'] and sha(e/'clip_embeddings.npz')==es['embedding_sha256']==s['source_embedding_sha256']
    assert cfg['clip_trim_policy']=='centered' and cfg['playback_order']=='chronological' and not cfg['allow_duplicate_shots']
    k=12; target=float(cfg['target_duration_sec']); lo=float(cfg['minimum_clip_duration_sec']); hi=float(cfg['maximum_clip_duration_sec'])
    assert cfg['minimum_trailer_duration_sec']<=target<=cfg['maximum_trailer_duration_sec'] and k*lo<=target<=k*hi
    shots={}; allrows=rows(R); assert sorted(int(r['shot_id']) for r in allrows)==list(range(3,68))
    for r in allrows:
        i=int(r['shot_id'])
        if i in cfg['excluded_shot_ids']: continue
        a,b=float(r['start_sec']),float(r['end_sec']); assert math.isfinite(a+b) and 0<=a<b<=cfg['source_duration_sec']
        if b-a>=lo-1e-8: shots[i]=dict(start=a,end=b,mid=(a+b)/2,cap=min(hi,b-a))
    assert sorted(shots)==list(range(3,68))
    cr=rows(cp); assert sorted(int(r['shot_id']) for r in cr)==sorted(shots)
    scores={int(r['shot_id']):float(r['clip_relevance']) for r in cr}; assert all(math.isfinite(v) and -1<=v<=1 for v in scores.values())
    clip=sorted(shots,key=lambda i:(-scores[i],i))
    a=min(v['start'] for v in shots.values()); b=max(v['end'] for v in shots.values())
    targets=[a+(j+.5)*(b-a)/k for j in range(k)]
    uniform=uniform_optimal(shots,targets,target)
    result={}
    for name,order in [('B1_uniform',uniform),('B2_clip',clip)]:
        chosen=order if name=='B1_uniform' else select(order,shots,k,target)
        # Equal-duration water filling, bounded by source lengths.
        low,high=lo,hi
        for _ in range(80):
            mid=(low+high)/2
            if sum(min(mid,shots[i]['cap']) for i in chosen)<target: low=mid
            else: high=mid
        clips=[]
        for i in sorted(chosen):
            v=shots[i]; d=min(high,v['cap']); start=v['mid']-d/2; end=v['mid']+d/2
            assert start>=v['start']-1e-8 and end<=v['end']+1e-8 and lo-1e-8<=d<=hi+1e-8
            clips.append(dict(shot_id=i,start_sec=round(start,6),end_sec=round(end,6),duration_sec=round(d,6),source_start_sec=v['start'],source_end_sec=v['end']))
        total=sum(c['duration_sec'] for c in clips); assert abs(total-target)<1e-5
        result[name]=dict(method=name,selection_order=chosen,clip_count=k,total_duration_sec=round(total,6),clips=clips)
    out=O/'baseline_selection_v2.json'
    if out.exists(): raise FileExistsError(out)
    payload=dict(validation_status='passed',config_sha256=sha(C),ranked_inventory_sha256=sha(R),clip_scores_sha256=sha(cp),script_sha256=sha(Path(__file__)),clip_count=k,target_duration_sec=target,uniform_targets_sec=targets,uniform_algorithm="ordered_minimum_total_absolute_midpoint_deviation",uniform_total_deviation_sec=sum(abs(shots[i]['mid']-t) for i,t in zip(uniform,targets)),methods=result)
    out.write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps(payload,indent=2))
if __name__=='__main__': main()
