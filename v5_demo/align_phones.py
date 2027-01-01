"""Transcript-constrained phone timing using local PocketSphinx two-pass decoder.
Download only the licensed original clips for alignment, discard temporary video
bytes after each job; output timings, not real actor audio or video.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import re,json,pathlib,subprocess,urllib.request,time,hashlib,concurrent.futures
from pocketsphinx import Decoder
D=pathlib.Path(__file__).parent
SENT={'IEO':"it's eleven o'clock",'TIE':"that is exactly what happened",'IOM':"i'm on my way to the meeting",'IWW':"i wonder what this is about",'TAI':"the airplane is almost full",'MTI':"maybe tomorrow it will be cold",'IWL':"i would like a new alarm clock",'ITH':"i think i have a doctor's appointment",'DFA':"don't forget a jacket",'ITS':"i think i've seen this before",'TSI':"the surface is slick",'WSI':"we'll stop in a couple of minutes"}
def normalize(txt):return ' '.join(re.findall(r"[a-z]+(?:'[a-z]+)?",txt.lower()))
def align(pcm,txt,decoder=None):
    d=decoder or Decoder(samprate=16000,loglevel='FATAL',bestpath=False)
    t=normalize(txt);d.set_align_text(t)
    d.start_utt();d.process_raw(pcm,full_utt=True);d.end_utt()
    d.set_alignment()
    d.start_utt();d.process_raw(pcm,full_utt=True);d.end_utt()
    phones=[]; words=[]
    for w in d.get_alignment():
        words.append({'word':w.name,'start':w.start/100,'end':(w.start+w.duration)/100})
        for p in w: 
            phones.append({'phone':p.name,'word':w.name,'start':p.start/100,'end':(p.start+p.duration)/100})
    if len(phones)<5:raise RuntimeError('insufficient phonemes')
    return {'text':t,'phones':phones,'words':words,'audio_seconds':len(pcm)/32000}
def work(job):
    name=job['name']; p=D/'alignments'/f'{name}.json'
    if p.exists():return name,'cached',None
    text=SENT[name.split('_')[1]]
    try:
        source=job['source']
        # Original source verified to match the cache's provenance when possible.
        for i in range(3):
            try:
                with urllib.request.urlopen(source,timeout=30) as r: data=r.read()
                if hashlib.sha256(data).hexdigest()!=job['sha256']: raise ValueError('source hash mismatch')
                break
            except Exception:
                if i==2:raise
                time.sleep(i+1)
        pcm=subprocess.check_output(['ffmpeg','-v','error','-i','pipe:0','-vn','-ar','16000','-ac','1','-f','s16le','pipe:1'],input=data,timeout=30)
        a=align(pcm,text)
        a.update({'name':name,'split':job['split'],'actor':job['actor'],'emotion':job['emotion'],'source_sha256':job['sha256']})
        p.write_text(json.dumps(a,indent=2))
        return name,'ok',None
    except Exception as exc:return name,'failed',str(exc)
if __name__=='__main__':
    import sys
    (D/'alignments').mkdir(exist_ok=True)
    if '--demo' in sys.argv:
        story=json.load(open(D/'script.json'));out=[]
        for i,r in enumerate(story):
            pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(D/r['audio']),'-ar','16000','-ac','1','-f','s16le','-'])
            result=align(pcm,r['text']);result['emotion']=r['emotion'];out.append(result)
        (D/'demo_phone_alignment.json').write_text(json.dumps(out,indent=2))
        for x in out:print(x['text'],[(p['phone'],p['start'],p['end']) for p in x['phones']])
    else:
        jobs=json.load(open(D/'provenance.json'))
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            fs=[ex.submit(work,j) for j in jobs]
            for i,f in enumerate(concurrent.futures.as_completed(fs),1):
                n,status,err=f.result(); print(i,len(jobs),n,status,err or '',flush=True)
