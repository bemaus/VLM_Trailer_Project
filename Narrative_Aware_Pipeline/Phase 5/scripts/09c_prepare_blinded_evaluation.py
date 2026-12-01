from pathlib import Path
import json, hashlib, random, shutil, csv
P=Path(__file__).resolve().parents[1]
ROOT=P.parent
OUT=P/'evaluation'/'pilot_packages'
KEY=P/'protocol'/'private_assignment_key.json'
METHODS=['B1_uniform','B2_clip','A1_weighted','A2_redundancy','P1_proposed']
QUESTIONS=['The trailer presents a coherent and understandable story.','The trailer clearly introduces the main characters.','The central conflict or competition is understandable.','The visual content maintains my interest.','The pacing and transitions feel appropriate.','The trailer avoids unnecessary repetition.','The trailer maintains suspense without revealing the outcome.','Overall, this is an effective movie trailer.']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Trailer evaluation</title><style>body{font:16px system-ui;max-width:850px;margin:30px auto;padding:0 20px;color:#203040;background:#f5f7fa}section,header{background:white;padding:24px;margin:18px 0;border:1px solid #d8dfe7;border-radius:12px}video{width:100%;max-height:480px;background:black}fieldset{border:0;border-bottom:1px solid #ddd;padding:14px 0}label{margin-right:18px}textarea{width:100%;box-sizing:border-box}button{padding:12px 20px;font:inherit;background:#234d70;color:white;border:0;border-radius:6px}small{color:#526070}</style><header><h1>Movie trailer evaluation</h1><p>Participant: <b id="pid"></b></p><p>This voluntary classroom pilot compares five trailers. Do not enter your name or contact details. You may stop at any time. Watch each trailer completely before rating it. Use the same viewing conditions throughout. Do not discuss ratings with other participants.</p></header><form id="form"><section><label><input type="checkbox" required> I am at least 18 years old and voluntarily agree to participate.</label><p>Before this session, how familiar were you with the original movie?</p><select id="familiar" required><option value="">Select</option><option>Never seen</option><option>Seen before, ending not remembered</option><option>Seen before, ending remembered</option><option>Know story but have not seen film</option></select></section><div id="items"></div><section><button type="submit">Export completed ratings (CSV)</button><p id="status" role="status"></p><small>Send the exported CSV to the project author. Responses are not transmitted automatically. Keep this page open until you have saved your file.</small></section></form><script>
const config=__CONFIG__; document.getElementById('pid').textContent=config.pid;
const watched=new Set(); const items=document.getElementById('items');
config.trailers.forEach((t,i)=>{const s=document.createElement('section');s.innerHTML=`<h2>Trailer ${i+1} of 5 — ${t.id}</h2><video controls preload="metadata" src="${t.id}.mp4"></video><p><small>Watch the complete trailer, then rate each statement. 1 = strongly disagree; 2 = disagree; 3 = neutral; 4 = agree; 5 = strongly agree.</small></p>`;const v=s.querySelector('video');v.addEventListener('ended',()=>watched.add(t.id));config.questions.forEach((q,j)=>{const f=document.createElement('fieldset');const l=document.createElement('legend');l.textContent=q;f.append(l);for(let n=1;n<=5;n++){const a=document.createElement('label');a.innerHTML=`<input type="radio" name="${t.id}_q${j+1}" value="${n}" required> ${n}`;f.append(a)}s.append(f)});const l=document.createElement('label');l.textContent='Optional comments';const a=document.createElement('textarea');a.name=t.id+'_comments';a.rows=3;l.append(a);s.append(l);items.append(s)});
const esc=x=>'"'+String(x??'').replace(/"/g,'""')+'"';document.getElementById('form').addEventListener('submit',e=>{e.preventDefault();const status=document.getElementById('status');if(watched.size!==5){status.textContent='Please finish playback of all five trailers before exporting.';return}const f=new FormData(e.target);const rows=[['participant_id','viewing_order','trailer_id','prior_familiarity',...config.questions.map((_,j)=>'q'+(j+1)),'comments']];config.trailers.forEach((t,i)=>rows.push([config.pid,i+1,t.id,document.getElementById('familiar').value,...config.questions.map((_,j)=>f.get(t.id+'_q'+(j+1))),f.get(t.id+'_comments')]));const blob=new Blob([rows.map(r=>r.map(esc).join(',')).join('\\r\\n')],{type:'text/csv;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=config.pid+'_responses.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status.textContent='CSV export requested. Verify the saved file in your Downloads folder.'});</script></html>'''
def main():
    if OUT.exists() or KEY.exists(): raise SystemExit('Existing pilot package/key found; refusing to overwrite.')
    q=json.loads((P/'outputs/quantitative/quantitative_summary.json').read_text(encoding='utf-8-sig'))
    if q['validation_status']!='passed': raise ValueError('Quantitative validation not passed')
    hashes={r['method']:r['trailer_sha256'].lower() for r in q['methods']}
    sources={m:ROOT/'Phase 4'/'outputs'/'trailers'/f'{m}.mp4' for m in METHODS}
    for m,p in sources.items():
        if sha(p)!=hashes[m]: raise ValueError(f'Hash mismatch: {m}')
    rng=random.Random(42); starts=METHODS.copy();rng.shuffle(starts)
    assignments=[]
    for i in range(4):
        pid=f'P{i+1:02d}'; order=[m for m in METHODS if m!=starts[i]];rng.shuffle(order);order.insert(0,starts[i]);folder=OUT/pid;folder.mkdir(parents=True)
        records=[]
        for j,m in enumerate(order,1):
            tid=f'T{j:02d}'; dest=folder/f'{tid}.mp4';shutil.copyfile(sources[m],dest)
            if sha(dest)!=hashes[m]: raise ValueError('Copy hash mismatch')
            records.append({'id':tid,'method':m,'sha256':hashes[m],'viewing_order':j})
        config={'pid':pid,'questions':QUESTIONS,'trailers':[{'id':r['id']} for r in records]}
        (folder/'index.html').write_text(HTML.replace('__CONFIG__',json.dumps(config)),encoding='utf-8')
        shutil.make_archive(str(OUT/pid),'zip',folder)
        assignments.append({'participant_id':pid,'trailers':records})
    KEY.parent.mkdir(parents=True,exist_ok=True)
    KEY.write_text(json.dumps({'seed':42,'design':'distinct randomized first conditions; shuffled remaining conditions','assignments':assignments,'source_summary_sha256':sha(P/'outputs/quantitative/quantitative_summary.json')},indent=2),encoding='utf-8')
    print('Four pilot packages created; all 20 video copies hash-verified.')
    print('Private key:',KEY);print('Packages:',OUT)
if __name__=='__main__': main()
