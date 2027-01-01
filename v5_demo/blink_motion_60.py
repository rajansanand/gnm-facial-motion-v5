"""Derive blink shape delta from brief bilateral closures in TRAINING clips.
GNM official sparse 68 barycentric landmarks (Apache-2.0), iBUG eye contours.
Apply naturally timed closure/reopening envelopes; gaze rotation remains independent.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,json
from pathlib import Path
D=Path(__file__).parent
g=np.load(D.parent/'gnm_head.npz'); E=g['expression_basis']; V=g['template_vertex_positions']
lm=np.loadtxt(D/'head_sparse_68.txt'); idx=lm[:,::2].astype(int); wt=lm[:,1::2];wt/=wt.sum(1,keepdims=True)
# iBUG 36..41 and 42..47: upper/lower eyelid spans.
pairs=[([37,38],[41,40]),([43,44],[47,46])]
lmE=(E[:,idx,1]*wt[None,:,:]).sum(-1)
def axes():
    return np.stack([1000*(lmE[:,a].mean(1)-lmE[:,b].mean(1)) for a,b in pairs])
ax=axes()
# measured gap of target identity neutral mesh; this is the exact same identity used by renderer.
ident=np.zeros(253,np.float32);ident[:15]=np.random.default_rng(73).normal(0,.65,15)
vert=V+(ident@g['vertex_identity_basis'].reshape(253,-1)).reshape(-1,3)
lmy=(vert[idx,1]*wt).sum(-1)
base=np.array([1000*(lmy[a].mean()-lmy[b].mean()) for a,b in pairs])
# The released blink direction is derived from training-only examples.
# Optional --relearn recomputes it from the extracted dataset.
import sys
if '--relearn' in sys.argv:
    candidates=[]
    for f in (D/'cache').glob('*.npz'):
        z=np.load(f)
        if str(z['split'])!='train': continue
        e=z['expr'][z['valid']]; gap=e@ax.T
        for i in range(3,len(e)-3):
            before=gap[i-3:i-1].mean(0);after=gap[i+2:i+4].mean(0)
            closure=(before+after)/2-gap[i]
            # true short bilateral close followed by recovery rather than persistent squint.
            if min(closure)>2.3 and min(before-gap[i])>1.4 and min(after-gap[i])>1.4:
                delta=e[i]-(e[i-3:i-1].mean(0)+e[i+2:i+4].mean(0))/2
                delta[200:]=0
                c=-ax@delta
                if min(c)>1.5:
                    candidates.append((float(min(closure)),delta/np.mean(c),f.stem,i))
    candidates.sort(key=lambda x:x[0],reverse=True)
    # select top events from distinct clips, up to 24.
    chosen=[];used=set()
    for a,d,name,i in candidates:
        if name not in used:chosen.append((a,d,name,i));used.add(name)
        if len(chosen)>=24:break
    if not chosen:raise RuntimeError('No captured bilateral blink events')
    shape=np.mean([d for a,d,n,i in chosen],axis=0)
    
    print('eye aperture template',base,'captured blink candidates',len(candidates),'selected',len(chosen),'delta response',ax@shape)
else:
    shape=np.load(D/'blink_shape_v5.npy'); chosen=[]
# Full-body mesh unaffected. Make both lids close to approx 0.6mm on plausible short envelope.
z=dict(np.load(D/'audio_generated_motion_temporal_60.npz'))
e=z['expression.coefficients'].copy()
gap=base+e@ax.T
# Smooth and nonperiodic blink events, in moments of change or during a brief pause.
blink_times=json.load(open(D/'blink_times.json')) if (D/'blink_times.json').exists() else [1.12,3.96,6.43,8.38]
blink_times=[t for t in blink_times if 0<=t<len(e)/60]
events=[]
for t in blink_times:
    peak=round(t*60-.5); before=5;after=8
    ii=np.arange(max(0,peak-before),min(len(e),peak+after+1))
    tt=ii-peak
    u=np.where(tt<=0,(tt+before)/before,1-tt/after);u=np.clip(u,0,1);u=u*u*(3-2*u)
    for k,weight in zip(ii,u):
        # closure from whatever ongoing eye expression already exists.
        required=max(0,float(gap[k].mean()-.55))
        e[k,:200]+=weight*required*shape[:200]
    events.append({'peak_frame':peak,'seconds':t,'duration_frames':before+after+1})
z['expression.coefficients']=e.astype('f4')
np.savez(D/'audio_generated_motion_temporal_blink_60.npz',**z)
aftergap=base+e@ax.T
report={'num_source_blinks':len(chosen),'source_examples':[{'clip':n,'frame_at_15fps':int(i),'measured_closure_mm':a} for a,d,n,i in chosen],
        'blink_events':events,'gap_peak_frames_mm':[aftergap[event['peak_frame']].tolist() for event in events],
        'target_neutral_gap_mm':base.tolist(),'before_peak_gaps_mm':[gap[event['peak_frame']].tolist() for event in events]}
(D/'blink_report_60.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='source_examples'},indent=2))
