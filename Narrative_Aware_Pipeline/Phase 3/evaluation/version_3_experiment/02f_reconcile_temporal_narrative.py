from pathlib import Path
import importlib, json, time, hashlib, datetime

u = importlib.import_module('02c_synthesize_global_story_context')
P = u.PHASE3
OUT = P / 'outputs' / 'story_context_v3_candidate.json'
LOG = P / 'logs' / 'temporal_reconciliation_v3'
PROMPTS = P / 'prompts' / 'temporal_reconciliation_v3'
METRICS = LOG / 'metrics.json'
REVIEW = P / 'outputs' / 'story_context_v3_semantic_review.txt'
ROLES = u.ROLES

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(p)

def schema(ids):
    string = {'type':'string','minLength':1}
    event = u.object_schema({'description':string,'interpretation':string,
        'narrative_role':{'type':'string','enum':ROLES},
        'supporting_shot_ids':u.id_array(ids,1,len(ids))})
    return u.object_schema({'segment_summary':string,
        'global_narrative_function':string,
        'events':{'type':'array','minItems':1,'maxItems':5,'items':event},
        'uncertainties':u.string_array(0,5)})

def main():
    if OUT.exists() or LOG.exists() or PROMPTS.exists():
        raise FileExistsError('Archive existing V3 output/log/prompt directories before a new run.')
    shots, events, local = u.load_inputs()
    groups = [list(range(i,min(i+10,71))) for i in range(3,71,10)]
    assert [i for g in groups for i in g] == sorted(shots)
    LOG.mkdir(parents=True); PROMPTS.mkdir(parents=True)
    metrics, segments = [], []
    full = '\n'.join(f'{i}: {shots[i]["verified_caption"]}' for i in sorted(shots))
    for b, ids in enumerate(groups,1):
        local_events = [e for e in events if set(e['supporting_shot_ids']) <= set(ids)]
        provisional = '\n'.join(f'{e["event_id"]} {e["supporting_shot_ids"]}: {e["description"]}' for e in local_events)
        sc = schema(ids)
        base = f'''Reconstruct the complete film narrative using only the verified visual captions. Do not use outside fable knowledge. Analyze ONLY target segment {b}, shots {ids[0]} through {ids[-1]}. The full inventory supplies chronological context, not evidence IDs for this segment. Describe observed actions separately from inferred meaning. Assign roles relative to the entire film, not the start or end of this segment. Distinguish activities from the main race. Do not infer sleep from reclining or invent dialogue. Include distinct actions, settings and transitions in the target segment. The film ending may be described accurately; this is not a trailer task. State uncertainty when captions are insufficient. Return 1 to 5 chronological events, each citing relevant target shot IDs. Do not repeat IDs within an event. Keep descriptions concise. Local interpretations are fallible; captions take precedence.
FULL CHRONOLOGICAL INVENTORY:
{full}
PROVISIONAL TARGET SEGMENT EVENTS:
{provisional}
Return structured JSON for target shots {ids}.'''
        feedback = ''
        for attempt in range(1,4):
            tag = f'batch_{b:02d}_attempt{attempt}'
            prompt = base + feedback
            pp = PROMPTS / (tag+'.txt'); pp.write_text(prompt,encoding='utf-8')
            save(LOG / (tag+'_schema.json'),sc)
            rec = {'batch_id':b,'attempt':attempt,'prompt_sha256':digest(pp),'model':u.MODEL,'context_length':u.CONTEXT_LENGTH,'max_output_tokens':u.MAX_OUTPUT_TOKENS,'temperature':u.TEMPERATURE,'seed':u.SEED}
            started = time.perf_counter()
            try:
                raw, elapsed = u.infer(prompt,sc)
                save(LOG / (tag+'_raw.json'),raw)
                n,m = raw.get('prompt_eval_count',0),raw.get('eval_count',0)
                rec.update(prompt_tokens=n,generated_tokens=m,completion_reason=raw.get('done_reason'))
                if raw.get('done') is not True or raw.get('done_reason')=='length' or n+m>=u.CONTEXT_LENGTH:
                    raise ValueError('Incomplete response or context limit')
                result = json.loads(raw['response']); u.validate_schema(result,sc)
                corrections = 0
                for e in result['events']:
                    old=e['supporting_shot_ids']; new=list(dict.fromkeys(old)); corrections+=len(old)-len(new); e['supporting_shot_ids']=new
                u.validate_schema(result,sc)
                positions=[min(e['supporting_shot_ids']) for e in result['events']]
                if positions != sorted(positions): raise ValueError('Events not chronological')
                cited=set()
                for j,e in enumerate(result['events'],1):
                    evidence=e['supporting_shot_ids']; cited.update(evidence)
                    e['event_id']=f'V3_B{b:02d}_E{j:02d}'
                    e['evidence']=[shots[i] for i in evidence]
                    e['known_spoiler_shot_ids']=sorted(set(evidence)&u.KNOWN_SPOILERS)
                    e['overlapping_local_event_ids']=[x['event_id'] for x in local_events if set(x['supporting_shot_ids'])&set(evidence)]
                if not (set(ids)&u.KNOWN_SPOILERS)<=cited: raise ValueError('Known spoiler shots missing from events')
                result.update(batch_id=b,shot_ids=ids,source_inventory=[shots[i] for i in ids],source_local_event_ids=[e['event_id'] for e in local_events],uncited_shot_ids=sorted(set(ids)-cited),evidence_coverage_percent=round(100*len(cited)/len(ids),2),known_spoiler_shot_ids=sorted(set(ids)&u.KNOWN_SPOILERS))
                rec.update(validation_status='passed',duplicates_removed=corrections,evidence_coverage_percent=result['evidence_coverage_percent'])
                segments.append(result); save(LOG / f'batch_{b:02d}_accepted.json',result)
            except Exception as exc:
                rec.update(validation_status='failed',validation_error=str(exc)); feedback='\nPrevious validation error: '+str(exc)[:400]
            finally:
                rec['wall_clock_seconds']=round(time.perf_counter()-started,3); metrics.append(rec); save(METRICS,metrics)
            print(f'Batch {b} attempt {attempt}: {rec["validation_status"]}',flush=True)
            if rec['validation_status']=='passed': break
            print(rec['validation_error'],flush=True)
        else: raise RuntimeError(f'Batch {b} failed; saved diagnostics retained')
    covered=[i for s in segments for i in s['shot_ids']]
    if covered!=sorted(shots): raise ValueError('Inventory coverage mismatch')
    cited={i for s in segments for e in s['events'] for i in e['supporting_shot_ids']}
    metadata={'version':3,'method':'temporally_constrained_reconciliation','model':u.MODEL,'dataset_sha256':digest(u.DATASET_FILE),'local_events_sha256':digest(u.LOCAL_EVENTS_FILE),'inventory_coverage_percent':100.0,'event_evidence_coverage_percent':round(100*len(cited)/len(shots),2),'uncited_shot_ids':sorted(set(shots)-cited),'total_events':sum(len(s['events']) for s in segments),'total_attempts':len(metrics),'failed_attempts':sum(r['validation_status']=='failed' for r in metrics),'prompt_tokens':sum(r.get('prompt_tokens',0) for r in metrics),'generated_tokens':sum(r.get('generated_tokens',0) for r in metrics),'reconciliation_wall_seconds':round(sum(r['wall_clock_seconds'] for r in metrics),3),'reused_local_extraction_wall_seconds':local['total_wall_clock_seconds'],'semantic_review_status':'pending','accepted_for_downstream_use':False}
    save(OUT,{'metadata':metadata,'segments':segments})
    lines=[json.dumps(metadata,indent=2)]
    for s in segments:
        lines.extend(['\n'+'='*65,f'SEGMENT {s["batch_id"]}: {s["shot_ids"]}',s['segment_summary'],s['global_narrative_function']])
        for e in s['events']:
            lines.extend([f'{e["event_id"]} | {e["narrative_role"]}',e['description'],'Interpretation: '+e['interpretation']])
            lines.extend(f'  Shot {x["shot_id"]}: {x["verified_caption"]}' for x in e['evidence'])
        lines.append('Uncited captions:')
        lines.extend(f'  Shot {i}: {shots[i]["verified_caption"]}' for i in s['uncited_shot_ids'])
        lines.append('Uncertainties: '+str(s['uncertainties']))
    REVIEW.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(metadata,indent=2)); print('Review:',REVIEW)

if __name__=='__main__': main()
