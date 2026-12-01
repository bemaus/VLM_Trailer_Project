"""Phase 3.3.6: resumable, caption-grounded shot classification."""
import argparse, csv, hashlib, json, time, urllib.request
from pathlib import Path
from datetime import datetime, timezone

P = Path(__file__).resolve().parents[1]
DATA = P/'data/phase3_narrative_dataset.jsonl'
CONTEXT = P/'outputs/story_context_v3_candidate.json'
LOG = P/'logs/shot_classification'
OUT = P/'outputs'
MODEL = 'qwen2.5:7b'
ROLES = ['introduction','setup','conflict','rising_action','character_development','comic_relief','climax','resolution','transition']
SCORES = ['narrative_importance','visual_impact','emotional_significance','character_relevance','spoiler_risk','trailer_suitability']
TITLE = {1,2,71}
SPOILER = {68,69,70}
OPTIONS = dict(temperature=0.1, seed=42, num_ctx=8192, num_predict=768)

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(p)
def schema(i):
    props=dict(shot_id={'type':'integer','enum':[i]}, narrative_role={'type':'string','enum':ROLES}, characters={'type':'array','items':{'type':'string'},'maxItems':8}, event_summary={'type':'string'}, reasoning={'type':'string'})
    props.update({k:{'type':'integer','minimum':0,'maximum':10} for k in SCORES})
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)
def validate(x,i):
    if not isinstance(x,dict) or set(x)!=set(schema(i)['required']): raise ValueError('Incorrect fields')
    if type(x['shot_id']) is not int or x['shot_id']!=i: raise ValueError('Wrong shot ID')
    if x['narrative_role'] not in ROLES: raise ValueError('Invalid role')
    if not isinstance(x['characters'],list) or len(x['characters'])>8 or any(not isinstance(c,str) or not c.strip() for c in x['characters']): raise ValueError('Invalid characters')
    for k in ['event_summary','reasoning']:
        if not isinstance(x[k],str) or not x[k].strip(): raise ValueError('Missing '+k)
    for k in SCORES:
        if type(x[k]) is not int or not 0<=x[k]<=10: raise ValueError('Invalid '+k)
    return x

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pilot',action='store_true'); args=ap.parse_args()
    rows=sorted([json.loads(l) for l in DATA.read_text(encoding='utf-8-sig').splitlines() if l.strip()],key=lambda r:int(r['shot_id']))
    shots={int(r['shot_id']):r for r in rows}
    if len(rows)!=71 or list(shots)!=list(range(1,72)): raise ValueError('Expected 71 unique chronological IDs')
    ctx=load(CONTEXT)
    if ctx['metadata']['dataset_sha256']!=digest(DATA): raise ValueError('Dataset hash mismatch')
    segment={}
    for s in ctx['segments']:
        for i in s['shot_ids']:
            if i in segment: raise ValueError('Duplicate segment membership')
            segment[i]=s['batch_id']
    if set(segment)!=set(range(3,71)): raise ValueError('Incomplete segment membership')
    for i,r in shots.items():
        if not r['verified_caption'].strip() or float(r['end_sec'])<=float(r['start_sec']): raise ValueError(f'Invalid shot {i}')
        if r['is_title_card']!=(i in TITLE) or r['spoiler_sensitive']!=(i in SPOILER): raise ValueError(f'Flag mismatch {i}')
    LOG.mkdir(parents=True,exist_ok=True)
    config=dict(dataset_sha256=digest(DATA),context_sha256=digest(CONTEXT),script_sha256=digest(Path(__file__)),model=MODEL,options=OPTIONS)
    manifest=LOG/'configuration.json'
    if manifest.exists() and load(manifest)!=config: raise ValueError('Configuration changed; archive logs before starting a new experiment')
    save(manifest,config)
    inventory='\n'.join(f"{i}: {shots[i]['verified_caption']}" for i in range(3,71))
    targets=[3,16,29,44,53,63,69] if args.pilot else list(range(3,71))
    for i in targets:
        folder=LOG/f'shot_{i:03d}'; folder.mkdir(exist_ok=True)
        checkpoint=folder/'accepted.json'
        if checkpoint.exists():
            validate(load(checkpoint),i); print(f'Shot {i}: reused',flush=True); continue
        prompt=f'''Classify only target shot {i}, temporal batch {segment[i]}, in the complete film inventory below. Verified captions are primary evidence; other shots provide context only. Do not invent dialogue, motives, actions or camera details. Describe only the target caption in event_summary. Distinguish inference in reasoning. Narrative role refers to the whole film, not the local batch. Characters must be visible in the target caption. Score each attribute independently using integer 0-10: 0 none, 1-2 very low, 3-4 low, 5-6 moderate, 7-8 high, 9-10 exceptional. Narrative importance: contribution to plot. Visual impact: caption-estimated action or striking imagery, not measured pixels. Emotional significance: supported emotional stakes. Character relevance: contribution to character portrayal. Spoiler risk: disclosure of outcome (10 explicit outcome). Trailer suitability: promotional value without revealing outcome. A known spoiler must have risk 10 and suitability 0. Target known spoiler: {i in SPOILER}. Return JSON only.\nComplete chronological captions:\n{inventory}\nTARGET {i}: {shots[i]['verified_caption']}'''
        sch=schema(i); save(folder/'schema.json',sch)
        start_attempt=max([int(p.stem.split('_')[1]) for p in folder.glob('attempt_*_metrics.json')]+[0])+1
        error=''
        for attempt in range(start_attempt,start_attempt+3):
            prefix=folder/f'attempt_{attempt:03d}'
            actual=prompt+ ('\nPrevious validation error: '+error if error else '')
            prefix.with_suffix('.txt').write_text(actual,encoding='utf-8')
            rec=dict(shot_id=i,attempt=attempt,created_utc=datetime.now(timezone.utc).isoformat()); t=time.perf_counter()
            try:
                payload=dict(model=MODEL,prompt=actual,format=sch,stream=False,keep_alive='10m',options=OPTIONS)
                req=urllib.request.Request('http://localhost:11434/api/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=1800) as response: raw=json.load(response)
                save(folder/f'attempt_{attempt:03d}_raw.json',raw)
                rec.update(prompt_tokens=raw.get('prompt_eval_count',0),generated_tokens=raw.get('eval_count',0),completion_reason=raw.get('done_reason'))
                if not raw.get('done') or raw.get('done_reason')=='length' or rec['prompt_tokens']+rec['generated_tokens']>=8192: raise ValueError('Incomplete or context-limited response')
                x=validate(json.loads(raw['response']),i)
                rec['validation_status']='passed'; save(checkpoint,x)
            except (ValueError,KeyError,TypeError,OSError) as exc:
                error=str(exc); rec.update(validation_status='failed',validation_error=error)
            rec['wall_clock_seconds']=round(time.perf_counter()-t,3); save(folder/f'attempt_{attempt:03d}_metrics.json',rec)
            print(f"Shot {i} attempt {attempt}: {rec['validation_status']} {rec.get('validation_error','')}",flush=True)
            if rec['validation_status']=='passed': break
        else: raise RuntimeError(f'Shot {i} failed; rerun to resume')
    records=[]
    for i,r in shots.items():
        if i in TITLE:
            x=dict(shot_id=i,narrative_role='title_card',characters=[],event_summary=r['verified_caption'],reasoning='Deterministic title/logo exclusion',**{k:0 for k in SCORES})
        else:
            cp=LOG/f'shot_{i:03d}/accepted.json'
            if not cp.exists(): continue
            x=validate(load(cp),i)
        z=dict(r); z.update(x); z['batch_id']=segment.get(i); z['model_spoiler_risk']=x['spoiler_risk']; z['model_trailer_suitability']=x['trailer_suitability']; z['trailer_eligible']=i not in TITLE|SPOILER
        if i in SPOILER: z.update(spoiler_risk=10,trailer_suitability=0)
        z['classification_source']='deterministic' if i in TITLE else MODEL; records.append(z)
    stem='narrative_annotations_pilot' if args.pilot else 'narrative_annotations'
    if not args.pilot and len(records)!=71: raise ValueError('Incomplete inventory')
    if args.pilot: records=[r for r in records if r['shot_id'] in targets]
    OUT.mkdir(exist_ok=True)
    (OUT/f'{stem}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    fields=list(dict.fromkeys(k for r in records for k in r))
    with (OUT/f'{stem}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in records)
    metrics=[load(p) for p in sorted(LOG.glob('shot_*/attempt_*_metrics.json'))]
    summary=dict(records=len(records),mode='pilot' if args.pilot else 'full',attempts=len(metrics),failed_attempts=sum(m['validation_status']=='failed' for m in metrics),prompt_tokens=sum(m.get('prompt_tokens',0) for m in metrics),generated_tokens=sum(m.get('generated_tokens',0) for m in metrics),wall_clock_seconds=sum(m['wall_clock_seconds'] for m in metrics),semantic_review_status='pending',**config)
    save(OUT/f'{stem}_summary.json',summary); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
