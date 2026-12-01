"""Descriptive analysis of explicitly selected genuine evaluation responses."""
import argparse, csv, hashlib, json, statistics as st
from pathlib import Path
P=Path(__file__).resolve().parents[1]
METHODS=['B1_uniform','B2_clip','A1_weighted','A2_redundancy','P1_proposed']
QS=[f'q{i}' for i in range(1,9)]
FIELDS=['participant_id','viewing_order','trailer_id','prior_familiarity',*QS,'comments']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--participants',nargs='+',default=['P01']);ap.add_argument('--confirm-genuine',action='store_true',help='Confirm selected responses are genuine, not QA test data');a=ap.parse_args()
    require(a.confirm_genuine,'Confirm response provenance before analysis.')
    require(len(set(a.participants))==len(a.participants) and set(a.participants)<= {'P01','P02','P03','P04'},'Invalid participant selection')
    keypath=P/'protocol/private_assignment_key.json';qpath=P/'outputs/quantitative/quantitative_summary.json'
    key=json.loads(keypath.read_text(encoding='utf-8-sig'));quant=json.loads(qpath.read_text(encoding='utf-8-sig'))
    require(key['source_summary_sha256']==sha(qpath),'Quantitative summary hash mismatch')
    require(quant['validation_status']=='passed','Quantitative validation not passed')
    hashes={r['method']:r['trailer_sha256'].lower() for r in quant['methods']}
    decoded=[];inputs={}
    for pid in a.participants:
        matches=[x for x in key['assignments'] if x['participant_id']==pid];require(len(matches)==1,'Invalid assignment')
        assignments=matches[0]['trailers'];mapping={x['id']:x for x in assignments}
        require(len(assignments)==len(mapping)==5 and {x['method'] for x in assignments}==set(METHODS),'Invalid method mapping')
        require(all(x['sha256'].lower()==hashes[x['method']] for x in assignments),'Assignment hash mismatch')
        path=P/'evaluation/participant_responses'/f'{pid}_responses.csv';inputs[pid]=sha(path)
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);require(reader.fieldnames==FIELDS,'Unexpected CSV schema');rows=list(reader)
        require(len(rows)==5 and {r['trailer_id'] for r in rows}==set(mapping),'Missing or duplicate trailers')
        require(len({r['prior_familiarity'] for r in rows})==1 and rows[0]['prior_familiarity'] in ['Never seen','Seen before, ending not remembered','Seen before, ending remembered','Know story but have not seen film'],'Invalid familiarity')
        for r in rows:
            require(None not in r and all(v is not None for v in r.values()),'Malformed row')
            m=mapping[r['trailer_id']];require(r['participant_id']==pid and int(r['viewing_order'])==m['viewing_order'],'Participant/order mismatch')
            require(all(r[q] in ['1','2','3','4','5'] for q in QS),'Invalid rating')
            decoded.append({**r,**{q:int(r[q]) for q in QS},'method':m['method']})
    n=len(a.participants);summary=[];paired=[];preferences=[]
    for m in METHODS:
        for q in QS:
            vals=[r[q] for r in decoded if r['method']==m]
            summary.append(dict(method=m,criterion=q,n=n,mean=st.mean(vals),median=st.median(vals),minimum=min(vals),maximum=max(vals),sample_sd=st.stdev(vals) if n>1 else ''))
    for pid in a.participants:
        d={r['method']:r for r in decoded if r['participant_id']==pid};best=max(r['q8'] for r in d.values())
        preferences.append(dict(participant_id=pid,highest_q8=best,top_methods=';'.join(m for m in METHODS if d[m]['q8']==best)))
        for m in METHODS[:-1]:
            for q in QS: paired.append(dict(participant_id=pid,comparison=m,criterion=q,proposed_rating=d['P1_proposed'][q],comparison_rating=d[m][q],difference=d['P1_proposed'][q]-d[m][q]))
    out=P/'outputs/human_evaluation'/('_'.join(a.participants));out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('decoded_responses',decoded),('criterion_summary',summary),('paired_differences',paired),('overall_preferences',preferences)]:write_csv(out/f'{name}.csv',rows)
    result=dict(validation_status='passed',participants=a.participants,n=n,trailer_evaluations=len(decoded),ratings=len(decoded)*8,primary_outcome='q8',analysis='descriptive only',provenance='operator-confirmed genuine responses; independence not independently verified',response_sha256=inputs,assignment_key_sha256=sha(keypath),quantitative_summary_sha256=sha(qpath),script_sha256=sha(Path(__file__)),overall_effectiveness=[r for r in summary if r['criterion']=='q8'],preferences=preferences)
    (out/'human_evaluation_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Outputs:',out)
if __name__=='__main__':main()
