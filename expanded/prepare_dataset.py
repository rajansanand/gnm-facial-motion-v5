"""Preserve V4 test actors; add 51 new performers and varied sentences.
Sequential incremental feature extraction with per-clip atomic checkpoints.
No identity vectors or raw actor recordings retained after processing.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import csv,json,random,concurrent.futures,time,hashlib,subprocess,sys
from pathlib import Path
from collections import defaultdict,Counter
import urllib.request
import numpy as np
import preprocess as pp
import align_phones as ap
from pocketsphinx import Decoder
D=Path(__file__).parent
def jobfn(j):
 n=j['name'];c=D/'clips'/f'{n}.flv';p=D/'alignments'/f'{n}.json'
 out=D/'cache'/f'{n}.npz'
 try:
  if not out.exists():
   if not c.exists():
    with urllib.request.urlopen(j['source'],timeout=35) as u:c.write_bytes(u.read())
   if hashlib.sha256(c.read_bytes()).hexdigest()!=j['sha256']: raise ValueError('source hash mismatch')
  r=pp.process(j)
  if r['status'] not in ('ok','cached'):return r
  # If this clip was interrupted after tracking, recover same source to align.
  url='https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/'+n+'.flv'
  if not p.exists():
   if not c.exists():
    with urllib.request.urlopen(url,timeout=35) as u:c.write_bytes(u.read())
   sha=hashlib.sha256(c.read_bytes()).hexdigest()
   if sha!=j['sha256']: raise ValueError('source hash mismatch')
   data=subprocess.check_output(['ffmpeg','-v','error','-i',str(c),'-vn','-ar','16000','-ac','1','-f','s16le','-'],timeout=30)
   for wide in (False,True):
    try:
     dec=Decoder(samprate=16000,loglevel='FATAL',bestpath=False,beam=1e-80,pbeam=1e-80,wbeam=1e-80) if wide else None
     a=ap.align(data,ap.SENT[n.split('_')[1]],dec);break
    except Exception:
     if wide:raise
   a.update(name=n,split=j['split'],actor=j['actor'],emotion=j['emotion'],source_sha256=sha)
   tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(a));tmp.replace(p)
  else:sha=json.load(open(p))['source_sha256']
  z=np.load(out)
  return dict(j,status='ok',source=url,sha256=sha,tracking_frames=int(z['valid'].sum()),total_frames=len(z['valid']),seconds=r.get('seconds',0))
 except Exception as exc:return dict(j,status='failed',error=str(exc))
 finally:
  c.unlink(missing_ok=True)
if __name__=='__main__':
 jobs=json.load(open(D/'source_manifest.json'))
 orig=set()
 for folder in ('clips','cache','alignments'):(D/folder).mkdir(exist_ok=True)
 seen={}
 if (D/'expanded_results.jsonl').exists():
  for l in (D/'expanded_results.jsonl').read_text().splitlines():
   try:r=json.loads(l);seen[r['name']]=r
   except Exception:pass
 pending=[j for j in jobs if j['name'] not in orig and seen.get(j['name'],{}).get('status')!='ok']
 limit=int(sys.argv[1]) if len(sys.argv)>1 else len(pending)
 print('Already processed',len(orig)+sum(r['status']=='ok' for r in seen.values()),'pending',len(pending),'this batch',min(limit,len(pending)),flush=True)
 start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(max_workers=8,initializer=pp.init) as pool:
  futures=[pool.submit(jobfn,j) for j in pending[:limit]]
  with (D/'expanded_results.jsonl').open('a') as f:
   for k,fu in enumerate(concurrent.futures.as_completed(futures),1):
    try:r=fu.result()
    except Exception as e:r={'status':'failed','name':'worker_error','error':str(e)}
    f.write(json.dumps(r)+'\n');f.flush()
    print(k,'/',len(futures),r['name'],r['status'],r.get('tracking_frames'),r.get('error',''),round(time.monotonic()-start,1),flush=True)
