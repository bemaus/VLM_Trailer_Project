"""Recalculate selection metrics and verify frozen rendering evidence."""
import csv, json, hashlib, math, itertools, statistics
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
P=Path(__file__).resolve().parents[1]; ROOT=P.parent
O=ROOT/'Phase 3/outputs'; L=ROOT/'Phase 4/logs'; T=ROOT/'Phase 4/outputs/trailers'
DEST=P/'outputs/quantitative'
NAMES=['B1_uniform','B2_clip','A1_weighted','A2_redundancy','P1_proposed']
FIELDS=['narrative_importance','visual_impact','emotional_significance','character_relevance','spoiler_risk']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def keyed(p):
    rows=table(p); d={r['Method']:r for r in rows}; require(len(rows)==5 and set(d)==set(NAMES),f'Invalid methods: {p}'); return d
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    paths=dict(manifest=O/'selection/narrative_selection.json',inventory=O/'ranked_scene_inventory.csv',matrix=O/'redundancy/similarity_matrices.npz',config=ROOT/'Phase 3/data/trailer_experiment_config.json',render=L/'render_validation.json',plan=L/'render_plan.json',technical=L/'independent_technical_validation.csv',decode=L/'decode_validation.csv',qa=L/'manual_quality_assurance.csv',alignment=L/'frame_alignment_metrics.csv',source=ROOT/'tortoise_and_hare.mp4',renderer=ROOT/'Phase 4/scripts/08_generate_trailers.py')
    hashes={k:sha(p) for k,p in paths.items()}; m=load(paths['manifest']); c=load(paths['config']); r=load(paths['render']); plan=load(paths['plan'])
    require(m['validation_status']=='passed','Selection not validated')
    for k,field in [('inventory','ranked_inventory_sha256'),('matrix','matrix_sha256'),('config','config_sha256')]: require(hashes[k]==m[field],f'Hash mismatch: {k}')
    for k,field in [('manifest','manifest_sha256'),('source','source_sha256'),('renderer','script_sha256')]: require(hashes[k]==r[field]==plan[field],f'Render provenance mismatch: {k}')
    require(r['plans']==plan['plans'] and all(set(x)==set(NAMES) for x in [m['methods'],r['plans'],r['results']]),'Render plan mismatch')
    rows=table(paths['inventory']); inv={int(x['shot_id']):x for x in rows}; require(len(rows)==65 and set(inv)==set(range(3,68)),'Inventory mismatch')
    scores={i:sum(float(x[k])*w for k,w in c['narrative_weights'].items())-c['spoiler_penalty']*float(x['spoiler_risk']) for i,x in inv.items()}
    require(all(abs(scores[i]-float(x['score_primary']))<1e-6 for i,x in inv.items()),'Score mismatch')
    with np.load(paths['matrix'],allow_pickle=False) as z:
        require(z['shot_ids'].tolist()==list(range(3,68)),'Matrix IDs mismatch'); M=z['combined_similarity'].astype(float)
    require(M.shape==(65,65) and np.isfinite(M).all() and np.allclose(M,M.T) and np.allclose(np.diag(M),1,atol=1e-4) and M.min()>=0 and M.max()<=1.000001,'Invalid matrix')
    a=min(float(x['start_sec']) for x in rows); b=max(float(x['end_sec']) for x in rows)
    bins={i:min(6,int(7*((float(x['start_sec'])+float(x['end_sec']))/2-a)/(b-a)))+1 for i,x in inv.items()}
    tech,dec,qa,align=[keyed(paths[k]) for k in ['technical','decode','qa','alignment']]
    results=[]; details=[]
    for name in NAMES:
        method=m['methods'][name]; clips=r['plans'][name]; ids=[x['shot_id'] for x in clips]; planned=method['clips']; rr=r['results'][name]; t=tech[name]; q=qa[name]
        require(ids==[x['shot_id'] for x in planned]==sorted(set(method['selection_order'])) and len(ids)==12 and set(ids)<=set(inv),'Selection mismatch: '+name)
        require(sum(x['n'] for x in clips)==1350,'Frame total mismatch')
        for x,y in zip(clips,planned):
            i=x['shot_id']; lo=float(inv[i]['start_sec']); hi=float(inv[i]['end_sec']); s=x['start_frame']; e=x['end_frame']
            require(x['planned_start']==y['start_sec'] and x['planned_end']==y['end_sec'] and e-s==x['n'] and 50<=x['n']<=150 and lo-1e-7<=s/25<e/25<=hi+1e-7 and x['start_sec']==s/25 and x['end_sec']==e/25,'Clip mismatch')
            details.append(dict(method=name,shot_id=i,rendered_duration_sec=x['n']/25,weighted_score=scores[i],temporal_bin=bins[i]))
        require(all(x['end_frame']<=y['start_frame'] for x,y in zip(clips,clips[1:])),'Nonchronological clips')
        ds=[x['n']/25 for x in clips]; pairs=[float(M[i-3,j-3]) for i,j in itertools.combinations(ids,2)]; counts=[sum(bins[i]==j for i in ids) for j in range(1,8)]
        metrics=dict(mean_base_score=statistics.mean(scores[i] for i in ids),mean_similarity=statistics.mean(pairs),max_similarity=max(pairs),pairs_above_085=sum(v>.85 for v in pairs),temporal_bins_covered=sum(v>0 for v in counts))
        require(all(abs(v-method['metrics'][k])<1e-6 for k,v in metrics.items()) and method['metrics']['bin_counts']=={str(j+1):v for j,v in enumerate(counts)},'Metric mismatch: '+name)
        f=T/(name+'.mp4'); require(sha(f)==rr['sha256'] and f.stat().st_size==rr['bytes'],'Trailer integrity mismatch')
        require(t['Resolution']=='636x480' and t['FPS']=='25/1' and int(t['Frames'])==1350 and t['VideoCodec']=='h264' and t['AudioCodec']=='aac' and t['PixelFormat']=='yuv420p' and float(t['VideoDuration'])==float(t['AudioDuration'])==54 and int(t['Channels'])==2 and int(t['SampleRate'])==44100 and float(t['AVDifferenceMs'])==0,'Technical evidence mismatch')
        require(int(dec[name]['ExitCode'])==0 and dec[name]['Passed'].lower()=='true','Decode failure')
        require(int(q['ChecksCompleted'])==int(q['ChecksPassed'])==9 and int(q['DefectsRecorded'])==0 and q['ReviewStatus']=='Passed','QA mismatch')
        start=[abs(x['start_sec']-x['planned_start'])*1000 for x in clips]; end=[abs(x['end_sec']-x['planned_end'])*1000 for x in clips]; adjusted=sum(max(s,e)>.001 for s,e in zip(start,end)); al=align[name]
        require(int(al['BoundaryViolations'])==0 and int(al['TotalFrames'])==1350 and int(al['ClipCount'])==12 and int(al['AdjustedClips'])==adjusted and all(abs(float(al[k])-v)<.001 for k,v in [('MeanStartAdjustmentMs',statistics.mean(start)),('MeanEndAdjustmentMs',statistics.mean(end)),('MaxAdjustmentMs',max(start+end))]),'Alignment evidence mismatch')
        result=dict(method=name,clip_count=12,**metrics,duration_weighted_score=sum(d*scores[i] for i,d in zip(ids,ds))/54,normalized_temporal_entropy=-sum((v/12)*math.log(v/12) for v in counts if v)/math.log(7),**{f'bin_{j+1}_count':v for j,v in enumerate(counts)})
        for k in FIELDS: result['mean_'+k]=statistics.mean(float(inv[i][k]) for i in ids)
        result.update(known_spoiler_count=len(set(ids)&set(c['known_spoiler_shot_ids'])),frames=1350,duration_sec=54,audio_channels=2,av_duration_difference_ms=0,adjusted_clips=adjusted,max_boundary_adjustment_ms=max(start+end),boundary_violations=0,decode_pass=True,qa_checks_passed=9,qa_checks_completed=9,file_bytes=f.stat().st_size,total_bitrate_mbps=f.stat().st_size*8/54/1e6,trailer_sha256=rr['sha256'])
        results.append(result)
    DEST.mkdir(parents=True,exist_ok=True); outputs=[DEST/'quantitative_metrics.csv',DEST/'clip_metrics.csv',DEST/'quantitative_summary.json']; require(not any(p.exists() for p in outputs),'Output exists; archive before rerun')
    write_csv(outputs[0],results); write_csv(outputs[1],details)
    summary=dict(validation_status='passed',created_utc=datetime.now(timezone.utc).isoformat(),input_sha256=hashes,script_sha256=sha(Path(__file__)),methods=results,limitations=['Relevance and similarity are model-derived proxies, not independent human quality measures.','Temporal entropy uses shot midpoint bins and clip counts, not playback duration.','Technical and QA records are checked against saved evidence; no new decoding or manual viewing is performed.','Known spoiler exclusions are shared by all methods.'])
    outputs[2].write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Method             MeanScore DurationScore Entropy HighPairs Bins')
    for x in results: print(f"{x['method']:18} {x['mean_base_score']:9.4f} {x['duration_weighted_score']:13.4f} {x['normalized_temporal_entropy']:7.4f} {x['pairs_above_085']:9} {x['temporal_bins_covered']:4}")
    print('All five methods passed quantitative and evidence checks.')
    print('Saved:',DEST)
if __name__=='__main__': main()
