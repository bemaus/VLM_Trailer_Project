import csv, json, math, hashlib, statistics
from pathlib import Path
from datetime import datetime, timezone
P=Path(__file__).resolve().parents[1]
O=P/'outputs'
SRC=O/'narrative_annotations.csv'
FIELDS=['narrative_importance','visual_impact','emotional_significance','character_relevance']
WEIGHTS={'primary':(.35,.35,.20,.10),'equal':(.25,.25,.25,.25),'narrative':(.55,.20,.15,.10),'visual':(.20,.55,.15,.10),'original':(.35,.30,.20,.15)}
EXCLUDED={1,2,68,69,70,71}
PENALTY=.5

def main():
    with SRC.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    assert sorted(int(r['shot_id']) for r in rows)==list(range(1,72)), 'Invalid inventory IDs'
    eligible=[]
    for r in rows:
        i=int(r['shot_id']); flag=r['trailer_eligible'].lower()
        assert flag in ('true','false') and (flag=='false')==(i in EXCLUDED), f'Eligibility mismatch {i}'
        for k in FIELDS+['spoiler_risk','trailer_suitability']:
            x=float(r[k]); assert math.isfinite(x) and 0<=x<=10, (i,k,x)
        a,b,d=map(float,(r['start_sec'],r['end_sec'],r['duration_sec']))
        assert all(map(math.isfinite,(a,b,d))) and 0<=a<b and abs(b-a-d)<.02, f'Invalid timing {i}'
        if i in EXCLUDED:
            assert float(r['trailer_suitability'])==0
            if i in (68,69,70): assert float(r['spoiler_risk'])==10
            continue
        eligible.append(dict(r))
    assert len(eligible)==65
    for name,w in WEIGHTS.items():
        assert math.isclose(sum(w),1)
        for r in eligible:
            r['score_'+name]=round(sum(a*float(r[k]) for a,k in zip(w,FIELDS))-PENALTY*float(r['spoiler_risk']),6)
        ordered=sorted(eligible,key=lambda r:(-r['score_'+name],int(r['shot_id'])))
        for rank,r in enumerate(ordered,1): r['rank_'+name]=rank
    eligible.sort(key=lambda r:r['rank_primary'])
    top={name:[int(r['shot_id']) for r in sorted(eligible,key=lambda r:r['rank_'+name])[:10]] for name in WEIGHTS}
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source_records':len(rows),'eligible_records':len(eligible),'excluded_ids':sorted(EXCLUDED),'weights':{n:dict(zip(FIELDS,w)) for n,w in WEIGHTS.items()},'spoiler_penalty':PENALTY,'tie_break':'ascending shot_id','top10':top,'top10_overlap_with_primary':{n:len(set(ids)&set(top['primary'])) for n,ids in top.items()},'rank_correlation_with_primary':{n:statistics.correlation([r['rank_primary'] for r in eligible],[r['rank_'+n] for r in eligible]) for n in WEIGHTS},'primary_score_statistics':{'min':min(r['score_primary'] for r in eligible),'max':max(r['score_primary'] for r in eligible),'mean':statistics.mean(r['score_primary'] for r in eligible)},'semantic_review_status':'partial; original model annotations preserved'}
    for name,data in [('ranked_scene_inventory.csv',eligible)]:
        path=O/name; tmp=path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
        tmp.replace(path)
    path=O/'scene_scoring_summary.json'; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(summary,indent=2),encoding='utf-8'); tmp.replace(path)
    print(json.dumps(summary,indent=2))
    print('\nPRIMARY TOP 15')
    for r in eligible[:15]: print(f"{r['rank_primary']:2} Shot {r['shot_id']:>3} Score {r['score_primary']:.2f} Duration {float(r['duration_sec']):.2f}s {r['narrative_role']}")
if __name__=='__main__': main()
