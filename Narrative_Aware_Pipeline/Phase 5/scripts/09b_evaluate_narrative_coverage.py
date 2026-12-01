"""Evaluate frozen trailers against the author-defined Phase 3 story segments."""
import csv, json, hashlib, math
from pathlib import Path
from datetime import datetime, timezone
P=Path(__file__).resolve().parents[1]; ROOT=P.parent
Q=P/'outputs/quantitative'; DEST=P/'outputs/narrative_coverage'
NAMES=['B1_uniform','B2_clip','A1_weighted','A2_redundancy','P1_proposed']
SEG=[('N1','Character introduction',3,10,25.92,116.64),('N2','Race preparation and start',11,16,116.64,150.72),('N3','Early race progression',17,20,150.72,178.08),('N4','Hare overconfidence and resting',21,28,178.08,245.76),('N5','Girls school distraction',29,40,245.76,324),('N6','Athletic demonstrations',41,58,324,432.16),('N7','Final race progression',59,67,432.16,466.08),('N8','Race outcome and resolution',68,70,466.08,490.8)]
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def entropy(values):
    total=sum(values); require(total>0,'Empty distribution')
    return -sum(v/total*math.log(v/total) for v in values if v)/math.log(7)
def main():
    paths=dict(quantitative=Q/'quantitative_summary.json',clips=Q/'clip_metrics.csv',manifest=ROOT/'Phase 3/outputs/selection/narrative_selection.json',inventory=ROOT/'Phase 3/outputs/ranked_scene_inventory.csv',render=ROOT/'Phase 4/logs/render_validation.json')
    hashes={k:sha(p) for k,p in paths.items()}; q=load(paths['quantitative']); m=load(paths['manifest']); r=load(paths['render'])
    require(q['validation_status']==m['validation_status']=='passed','Prior validation failed')
    for k in ['manifest','inventory','render']: require(hashes[k]==q['input_sha256'][k],f'Hash mismatch: {k}')
    require(r['manifest_sha256']==hashes['manifest'],'Render manifest mismatch')
    require(set(r['plans'])==set(m['methods'])==set(NAMES),'Method mismatch')
    inv={int(x['shot_id']):x for x in table(paths['inventory'])}; require(set(inv)==set(range(3,68)),'Inventory mismatch')
    for sid,label,lo,hi,a,b in SEG[:7]:
        require(abs(float(inv[lo]['start_sec'])-a)<1e-6 and abs(float(inv[hi]['end_sec'])-b)<1e-6,'Reference boundary mismatch: '+sid)
    details=table(paths['clips']); require(len(details)==60,'Clip table length mismatch')
    results=[]; segments=[]; clip_rows=[]
    for name in NAMES:
        clips=r['plans'][name]; ids=[x['shot_id'] for x in clips]; prior=[x for x in details if x['method']==name]
        require(ids==[x['shot_id'] for x in m['methods'][name]['clips']]==[int(x['shot_id']) for x in prior] and len(ids)==len(set(ids))==12,'Clip identity mismatch: '+name)
        require(sum(x['n'] for x in clips)==1350,'Frame total mismatch')
        counts=[0]*8; frames=[0]*8
        for x,y in zip(clips,prior):
            i=x['shot_id']; n=x['n']; require(n==x['end_frame']-x['start_frame'] and 50<=n<=150 and abs(n/25-float(y['rendered_duration_sec']))<1e-8,'Duration mismatch')
            j=next(j for j,s in enumerate(SEG) if s[2]<=i<=s[3]); counts[j]+=1; frames[j]+=n
            require(SEG[j][4]-1e-7<=x['start_frame']/25<x['end_frame']/25<=SEG[j][5]+1e-7,'Segment boundary violation')
            clip_rows.append(dict(method=name,shot_id=i,segment_id=SEG[j][0],rendered_frames=n,rendered_duration_sec=n/25))
        require(counts[7]==frames[7]==0,'Known spoiler included')
        for j,(sid,label,lo,hi,a,b) in enumerate(SEG):
            segments.append(dict(method=name,segment_id=sid,segment_name=label,eligible=j<7,shot_count=counts[j],rendered_frames=frames[j],duration_sec=frames[j]/25,screen_time_pct=100*frames[j]/1350,represented=counts[j]>0))
        covered=sum(v>0 for v in counts[:7]); results.append(dict(method=name,segments_covered=covered,narrative_coverage_pct=100*covered/7,shot_count_entropy=entropy(counts[:7]),duration_weighted_entropy=entropy(frames[:7]),missing_segments=';'.join(SEG[j][0] for j in range(7) if not counts[j]),final_race_duration_sec=frames[6]/25,final_race_screen_time_pct=100*frames[6]/1350,known_spoiler_duration_sec=frames[7]/25))
    reference=[dict(segment_id=s[0],segment_name=s[1],first_shot=s[2],last_shot=s[3],start_sec=s[4],end_sec=s[5],eligible=j<7) for j,s in enumerate(SEG)]
    ref=P/'data/narrative_reference.json'; DEST.mkdir(parents=True,exist_ok=True)
    outputs=[DEST/'narrative_coverage_metrics.csv',DEST/'segment_distribution.csv',DEST/'narrative_clip_metrics.csv',DEST/'narrative_coverage_summary.json',ref]
    require(not any(p.exists() for p in outputs),'Output exists; archive before rerun')
    ref.write_text(json.dumps(dict(provenance='Project-author Phase 3 semantic review; reused without changing segment boundaries',segments=reference),indent=2),encoding='utf-8')
    for p,rows in zip(outputs,[results,segments,clip_rows]): write(p,rows)
    outputs[3].write_text(json.dumps(dict(validation_status='passed',created_utc=datetime.now(timezone.utc).isoformat(),input_sha256=hashes,reference_sha256=sha(ref),script_sha256=sha(Path(__file__)),methods=results,limitations=['Segment membership is a proxy for event communication, not a semantic review of rendered clips.','Reference is author-defined, not independently annotated.','All methods share known spoiler exclusions.','Entropy measures evenness, not ideal storytelling proportions.']),indent=2),encoding='utf-8')
    print('Method             Coverage   CountEntropy DurationEntropy FinalRace% Missing')
    for x in results: print(f"{x['method']:18} {x['segments_covered']}/7        {x['shot_count_entropy']:.4f}       {x['duration_weighted_entropy']:.4f}          {x['final_race_screen_time_pct']:.2f}     {x['missing_segments'] or 'None'}")
    print('All five methods passed narrative coverage checks.'); print('Saved:',DEST)
if __name__=='__main__': main()
