from pathlib import Path
import csv, json, hashlib
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parents[1]
O=P/'outputs'; D=O/'figures'/'P01'; D.mkdir(parents=True,exist_ok=True)
methods=['B1_uniform','B2_clip','A1_weighted','A2_redundancy','P1_proposed']; labels=['B1','B2','A1','A2','P1']
paths=[O/'quantitative/quantitative_metrics.csv',O/'narrative_coverage/narrative_clip_metrics.csv',O/'human_evaluation/P01/decoded_responses.csv']
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
q={r['method']:r for r in read(paths[0])}; h={r['method']:r for r in read(paths[2])}; assert set(q)==set(h)==set(methods)
assert all(r['participant_id']=='P01' for r in h.values())
assert all(1<=int(r[f'q{i}'])<=5 for r in h.values() for i in range(1,9))
# Reference segments fixed in Phase 5.2; use actual rendered durations from quantitative clip inventory.
cp=O/'quantitative/clip_metrics.csv'; paths.append(cp)
seg=np.zeros((5,7)); counts=np.zeros((5,7))
for r in read(cp):
    m=methods.index(r['method']); s=int(r['shot_id']); b=int(r['temporal_bin']); assert 1<=b<=7
    k=next(i for i,(a,z) in enumerate([(3,10),(11,16),(17,20),(21,28),(29,40),(41,58),(59,67)]) if a<=s<=z)
    seg[m,k]+=float(r['rendered_duration_sec']); counts[m,b-1]+=1
assert np.allclose(seg.sum(axis=1),54) and np.all(counts.sum(axis=1)==12)
plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors=['#64748b']*4+['#007f86']; files=[]
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','svg']:
        p=D/f'{name}.{ext}'; fig.savefig(p,dpi=300,bbox_inches='tight'); files.append(p)
    plt.close(fig)
def vals(k):return [float(q[m][k]) for m in methods]
def bars(v,title,y,name,lim=None):
    f,a=plt.subplots(figsize=(7,4)); b=a.bar(labels,v,color=colors); a.bar_label(b,fmt='%.2f',padding=3); a.set(title=title,ylabel=y,ylim=lim); save(f,name)
def heat(v,x,y,title,name,vmax,cmap='Blues',vmin=0):
    f,a=plt.subplots(figsize=(8,4)); im=a.imshow(v,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto'); a.set_xticks(range(len(x)),x); a.set_yticks(range(len(y)),y); a.set_title(title)
    for i in range(len(y)):
        for j in range(len(x)):a.text(j,i,f'{v[i,j]:.0f}',ha='center',va='center',color='white' if v[i,j]>(vmax+vmin)/2 else 'black')
    f.colorbar(im,ax=a); save(f,name)
bars(vals('duration_weighted_score'),'Duration-weighted scene relevance','Weighted score','01_relevance',(0,10))
f,a=plt.subplots(figsize=(7,4)); b=a.bar(labels,vals('pairs_above_085'),color=colors); a.bar_label(b,padding=3); a.set(ylabel='Shot pairs above 0.85 similarity',title='High-similarity shot pairs',ylim=(0,13)); save(f,'02_redundancy')
heat(counts,[f'Bin {i}' for i in range(1,8)],labels,'Temporal coverage (clip counts)','03_temporal_coverage',max(1,counts.max()))
f,a=plt.subplots(figsize=(9,4)); bottom=np.zeros(5)
for i,n in enumerate(['Introduction','Race start','Early race','Overconfidence','School distraction','Athletic displays','Final race']):
    a.bar(labels,seg[:,i],bottom=bottom,label=n); bottom+=seg[:,i]
a.set(ylabel='Rendered screen time (seconds)',title='Narrative segment distribution',ylim=(0,54)); a.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8); save(f,'04_narrative_distribution')
f,a=plt.subplots(figsize=(7,4)); x=np.arange(3); a.plot(x,np.array(vals('duration_weighted_score'))[2:],marker='o',label='Duration-weighted relevance'); a.plot(x,np.array(vals('temporal_bins_covered'))[2:],marker='s',label='Temporal bins covered'); a.set_xticks(x,labels[2:]); a.set(title='Ablation: relevance and temporal coverage',ylabel='Score or bin count',ylim=(0,10)); a.legend(); save(f,'05_ablation')
r=np.array([[int(h[m][f'q{i}']) for i in range(1,9)] for m in methods]); heat(r,[f'Q{i}' for i in range(1,9)],labels,'Human evaluation ratings (n = 1)','06_human_ratings',5,vmin=1)
bars(r[:,-1],'Overall effectiveness (Q8; n = 1)','Rating (1–5)','07_effectiveness',(0,5.7))
f,a=plt.subplots(figsize=(7,4)); x=vals('duration_weighted_score'); a.scatter(x,r[:,-1],c=colors,s=65)
for i,l in enumerate(labels):a.annotate(l,(x[i],r[i,-1]),xytext=(6,6 if i!=3 else -12),textcoords='offset points')
a.set(xlabel='Duration-weighted relevance',ylabel='Overall effectiveness (Q8)',title='Computational relevance vs. perceived effectiveness (n = 1)',ylim=(1,5.5),xlim=(3.8,8.5)); save(f,'08_relevance_vs_effectiveness')
manifest={'status':'generated','n':1,'methods':methods,'inputs':{str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'figures':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limitations':['Descriptive single-evaluator ratings','Relevance is an internal model-derived metric','Narrative segments are author-defined']}
(D/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8'); print(f'Generated {len(files)} figure files and manifest in {D}')
