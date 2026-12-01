import csv, json, hashlib, subprocess, shutil, math
from pathlib import Path
P=Path(__file__).resolve().parents[1]; ROOT=P.parent
M=ROOT/'Phase 3/outputs/selection/narrative_selection.json'
R=ROOT/'Phase 3/outputs/ranked_scene_inventory.csv'
C=ROOT/'Phase 3/data/trailer_experiment_config.json'
SRC=ROOT/'tortoise_and_hare.mp4'; OUT=P/'outputs/trailers'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(x,msg):
    if not x: raise ValueError(msg)
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def probe(p): return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(p)],text=True))
def plan(clips,rows):
    require(len(clips)==12 and len({c['shot_id'] for c in clips})==12,'Invalid clip count')
    result=[]; prev=-1; total=0
    for c in clips:
        i=c['shot_id']; r=rows[i]; a,b=float(r['start_sec']),float(r['end_sec']); s,e=c['start_sec'],c['end_sec']; d=e-s
        require(a-1e-6<=s<e<=b+1e-6 and s>=prev-1e-6 and 2-1e-5<=d<=6+1e-5 and abs(d-c['duration_sec'])<1e-5,'Invalid clip boundaries')
        prev=e; total+=d; low=math.ceil(a*25-1e-7); high=math.floor(b*25+1e-7)
        result.append(dict(shot_id=i,planned_start=s,planned_end=e,ideal=d*25,low=low,high=high,n=min(150,high-low,max(50,round(d*25)))))
    require(abs(total-54)<1e-4,'Invalid planned duration')
    while sum(x['n'] for x in result)!=1350:
        step=1 if sum(x['n'] for x in result)<1350 else -1
        options=[x for x in result if 50<=x['n']+step<=min(150,x['high']-x['low'])]
        require(options,'Frame allocation infeasible')
        x=min(options,key=lambda x:((x['n']+step-x['ideal'])**2-(x['n']-x['ideal'])**2,x['shot_id'])); x['n']+=step
    for x in result:
        s=max(x['low'],min(x['high']-x['n'],round((x['planned_start']+x['planned_end'])*12.5-x['n']/2)))
        x.update(start_frame=s,end_frame=s+x['n'],start_sec=s/25,end_sec=(s+x['n'])/25)
    return result
def main():
    require(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg missing')
    m=load(M); require(m['validation_status']=='passed' and sha(R)==m['ranked_inventory_sha256'] and sha(C)==m['config_sha256'],'Upstream hash mismatch')
    with R.open(encoding='utf-8-sig',newline='') as f: rows={int(r['shot_id']):r for r in csv.DictReader(f)}
    require(set(rows)==set(range(3,68)),'Invalid inventory')
    names=['B1_uniform','B2_clip','A1_weighted','A2_redundancy','P1_proposed']; require(set(m['methods'])==set(names),'Invalid methods')
    p=probe(SRC); v=next(s for s in p['streams'] if s['codec_type']=='video'); a=next(s for s in p['streams'] if s['codec_type']=='audio')
    require((v['width'],v['height'],v['avg_frame_rate'],int(v['nb_frames']),a['sample_rate'],a['channels'])==(636,480,'25/1',12409,'44100',2),'Unexpected source metadata')
    plans={n:plan(m['methods'][n]['clips'],rows) for n in names}
    OUT.mkdir(parents=True,exist_ok=True); logs=P/'logs'; logs.mkdir(exist_ok=True)
    require(not any((OUT/(n+'.mp4')).exists() for n in names),'Output exists; archive before rerun')
    report=dict(source_sha256=sha(SRC),manifest_sha256=sha(M),script_sha256=sha(Path(__file__)),plans=plans,results={})
    (logs/'render_plan.json').write_text(json.dumps(report,indent=2))
    for name,clips in plans.items():
        filters=[]; links=[]
        for j,c in enumerate(clips):
            s,e=c['start_frame'],c['end_frame']; filters += [f'[0:v]trim=start_frame={s}:end_frame={e},setpts=PTS-STARTPTS[v{j}]',f'[0:a]atrim=start_sample={s*1764}:end_sample={e*1764},asetpts=PTS-STARTPTS[a{j}]']; links.append(f'[v{j}][a{j}]')
        filters.append(''.join(links)+'concat=n=12:v=1:a=1[v][a]')
        dest=OUT/(name+'.mp4'); cmd=['ffmpeg','-hide_banner','-nostdin','-n','-i',str(SRC),'-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-r','25','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:a','aac','-b:a','128k','-ar','44100','-ac','2','-movflags','+faststart',str(dest)]
        with (logs/(name+'_ffmpeg.txt')).open('w',encoding='utf-8') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        q=probe(dest); vv=next(s for s in q['streams'] if s['codec_type']=='video'); aa=next(s for s in q['streams'] if s['codec_type']=='audio')
        require(int(vv['nb_frames'])==1350 and abs(float(vv['duration'])-54)<.001 and abs(float(aa['duration'])-54)<.05,'Rendered duration mismatch')
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(dest),'-f','null','-'],check=True)
        report['results'][name]=dict(frames=int(vv['nb_frames']),video_duration=float(vv['duration']),audio_duration=float(aa['duration']),sha256=sha(dest),bytes=dest.stat().st_size,command=cmd)
        (logs/'render_validation.json').write_text(json.dumps(report,indent=2)); print(name,report['results'][name]['frames'],report['results'][name]['video_duration'],flush=True)
    print('All five trailers passed rendering checks.')
if __name__=='__main__': main()
