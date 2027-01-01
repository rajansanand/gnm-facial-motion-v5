"""CREMA-D permitted acting data; track anonymous motion only, never retain identity coefficients.
Download public dataset files from original repository and extract frame-aligned audio features.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import csv,sys, pathlib, urllib.request, time, json, subprocess, concurrent.futures, random, hashlib
import numpy as np, cv2
from scipy.signal import resample_poly
from scipy.fft import dct
from scipy.spatial.transform import Rotation
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'lite'))
from predict import Estimator, camera_matrix
RATE=16000;FPS=15; N=512; HOP=160; WIN=400
EMO=['ANG','DIS','FEA','HAP','NEU','SAD']
# Shared audio front end for training and unseen inference: log-mel + local delta + energy.
def melbank():
    m=2595*np.log10(1+np.linspace(0,RATE/2,N//2+1)/700)
    pts=np.linspace(2595*np.log10(1+40/700),2595*np.log10(1+7600/700),42)
    return np.maximum(0,np.minimum((m[None,:]-pts[:-2,None])/(pts[1:-1,None]-pts[:-2,None]),(pts[2:,None]-m[None,:])/(pts[2:,None]-pts[1:-1,None]))).astype('f4')
BANK=melbank()
def features(wave,times):
    # Peak normalize speech, preserve relative energy. Local context includes future (offline generation).
    wave=np.array(wave,dtype='f4'); wave/=max(float(np.max(np.abs(wave))),1e-4)
    pad=np.pad(wave,(WIN//2,WIN//2+HOP))
    v=np.lib.stride_tricks.sliding_window_view(pad,WIN)[::HOP]
    S=np.abs(np.fft.rfft(v*np.hanning(WIN),n=N,axis=1))**2
    logmel=np.log(np.maximum(S@BANK.T,1e-8)).astype('f4')
    # Compact spectral representation plus loudness, context across neighboring phonemes.
    mf=dct(logmel,axis=1,norm='ortho')[:,:16]
    idx=np.round(np.asarray(times)*RATE/HOP).astype(int)
    offs=np.array([-12,-8,-4,-2,0,2,4,8,12])
    return mf[np.clip(idx[:,None]+offs,0,len(mf)-1)].reshape(len(idx),-1).astype('f4')
def choose():
    rows=list(csv.DictReader((D/'SentenceFilenames.csv').open()))
    names=[r['Filename'] for r in rows]
    ids=sorted({n[:4] for n in names}); rng=random.Random(20270101); rng.shuffle(ids)
    # 40 performers, one clip per emotion for each; distinct sentences chosen deterministically.
    ids=ids[:40]; selected=[]
    for i,aid in enumerate(ids):
        for emo in EMO:
            cs=[n for n in names if n.startswith(aid+'_') and ('_'+emo+'_') in n and n.endswith('_XX')]
            if not cs: cs=[n for n in names if n.startswith(aid+'_') and ('_'+emo+'_') in n]
            if cs: selected.append({'name':rng.choice(sorted(cs)),'actor':aid,'emotion':emo,'split':'test' if i>=34 else 'train'})
    return selected
EST=None
def init():
    global EST
    cv2.setNumThreads(1)
    EST=Estimator(refine=True,threads=1)
def process(job):
    start=time.monotonic(); name=job['name']; out=D/'cache'/f'{name}.npz'
    if out.exists(): return {**job,'status':'cached','frames':int(np.load(out)['valid'].sum())}
    clip=D/'clips'/f'{name}.flv';url='https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/'+name+'.flv'
    try:
        if not clip.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=30) as res: data=res.read()
                    if len(data)<1024:raise ValueError('not a valid media file')
                    clip.write_bytes(data);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(1+attempt)
        # Decode exact time-aligned 15fps frames and 16kHz mono PCM audio.
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',str(clip)]))
        W=meta['streams'][0]['width'];H=meta['streams'][0]['height']
        pix=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(clip),'-vf',f'fps={FPS}','-an','-f','rawvideo','-pix_fmt','bgr24','-threads','1','-'],timeout=40)
        frames=np.frombuffer(pix,np.uint8).reshape(-1,H,W,3)
        if len(frames)<12 or len(frames)>180:raise ValueError('unexpected duration '+str(len(frames)))
        aud=subprocess.check_output(['ffmpeg','-v','error','-i',str(clip),'-vn','-ar',str(RATE),'-ac','1','-f','f32le','-'],timeout=30)
        audio=np.frombuffer(aud,'<f4').copy()
        if len(audio)<RATE*.6 or np.max(np.abs(audio))<1e-4: raise ValueError('missing audio')
        EST.reset()
        camera=camera_matrix(W,H)
        result=[]; valid=np.zeros(len(frames),bool)
        expression=np.zeros((len(frames),383),np.float32);rot=np.zeros((len(frames),4,3,3),np.float32)
        for i,img in enumerate(frames):
            r=EST(img,camera)
            if r is not None:
                valid[i]=True;expression[i]=r['expression.coefficients'];rot[i]=r['rotations.rotmats']
        if valid.mean()<.7:raise ValueError('tracking coverage %.2f'%valid.mean())
        # Store identity-free expression and joint rotations, no photos or identity vectors.
        times=(np.arange(len(frames))+.5)/FPS
        afeats=features(audio,times)
        # retain only audio features; do not retain voice waveform or face identity in training cache.
        np.savez_compressed(out,expr=expression,rot=rot,valid=valid,features=afeats,times=times,
                          actor=job['actor'],emotion=job['emotion'],split=job['split'])
        return {**job,'url':url,'sha256':hashlib.sha256(clip.read_bytes()).hexdigest(),'status':'ok','frames':int(valid.sum()),'total':len(frames),'seconds':round(time.monotonic()-start,2)}
    except Exception as e: return {**job,'url':url,'status':'failed','error':str(e),'seconds':round(time.monotonic()-start,2)}
if __name__=='__main__':
    jobs=choose();(D/'manifest.json').write_text(json.dumps(jobs,indent=2))
    print('Selected',len(jobs),'clips',flush=True)
    if '--one' in sys.argv:
        init();print(process(jobs[0]),flush=True);sys.exit()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
        futures=[pool.submit(process,j) for j in jobs]
        with (D/'extraction.jsonl').open('a') as f:
            for k,fu in enumerate(concurrent.futures.as_completed(futures),1):
                try: r=fu.result()
                except Exception as e:r={'status':'failed','error':str(e)}
                f.write(json.dumps(r)+'\n');f.flush()
                print(k,'/',len(jobs),r.get('name'),r.get('status'),r.get('frames'),r.get('seconds'),r.get('error',''),flush=True)
