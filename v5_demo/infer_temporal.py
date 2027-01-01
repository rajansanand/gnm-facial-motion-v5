"""Sequence-aware offline audio inference. 15 Hz model, continuous 24 fps output.
Region-specific acoustic time filters come from training. No reference footage.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import numpy as np,json,subprocess,pathlib
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.io.wavfile import write
from preprocess import features
from train_temporal import predict_seq
D=pathlib.Path(__file__).resolve().parent
m=dict(np.load(D/'gnm_audio_temporal_v5.npz'))
story=json.load(open(D/'script.json'))
audio_parts=[]; motion=[]; timeline=[];pos=0
for row in story:
    wav=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(D/row['audio']),'-ar','16000','-ac','1','-f','f32le','-']),'<f4').copy()
    dur=len(wav)/16000; n=int(np.ceil(dur*24)); t=(np.arange(n)+.5)/24
    # Train at 15Hz, infer 15Hz too; sample at same physical timestamps.
    st=(np.arange(max(3,int(np.ceil(dur*15))))+.5)/15
    x=features(wav,st);cue=np.tile((m['emotions']==row['emotion']).astype('f4'),(len(st),1))
    src=predict_seq(np.column_stack((x,cue)),m)
    y=PchipInterpolator(st,src,axis=0,extrapolate=False)(np.clip(t,st[0],st[-1]))
    # Blend emotion boundaries with a smooth quintic trajectory; only crossfade
    # face pose, not the audio. Temporal response of the mouth stays brisk.
    if motion:
        for a,b,K0 in [(0,200,9),(200,383,4),(383,395,10)]:
            K=min(K0,len(y));u=np.linspace(0,1,K);u=u*u*u*(u*(u*6-15)+10)
            y[:K,a:b]=motion[-1][-1,a:b]*(1-u[:,None])+y[:K,a:b]*u[:,None]
    length=round(n/24*16000);wav=np.pad(wav,(0,max(0,length-len(wav))))[:length]
    motion.append(y);audio_parts.append(wav);timeline.append({'action':row['emotion'],'start_frame':pos,'end_frame':pos+n,'caption':row['text']});pos+=n
y=np.concatenate(motion);audio=np.concatenate(audio_parts)
# Wide smoothing for head and eye rotations, lighter for speech articulation.
y[:,:200]=gaussian_filter1d(y[:,:200],1.0,axis=0,mode='nearest')
y[:,200:383]=gaussian_filter1d(y[:,200:383],.5,axis=0,mode='nearest')
y[:,383:]=gaussian_filter1d(y[:,383:],1.5,axis=0,mode='nearest')
e=m['neutral_expression']+y[:,:383]
# Pause closure with continuous energy envelope, rather than a frame-by-frame gate.
# Correct only jaw/mouth coefficients along the geometric upper/lower lip axis.
g=np.load(D.parent/'gnm_head.npz'); names=g['vertex_group_names']; gr=g['vertex_groups']
up=gr[np.where(names=='upper_lip')[0][0]]>.5;lo=gr[np.where(names=='lower_lip')[0][0]]>.5
identity=np.zeros(253,np.float32); identity[:15]=np.random.default_rng(73).normal(0,.65,15)
basehead=g['template_vertex_positions']+(identity@g['vertex_identity_basis'].reshape(253,-1)).reshape(-1,3)
basegap=(basehead[up,1].mean()-basehead[lo,1].mean())*1000
B=g['expression_basis']; ax=(B[:,up,1].mean(1)-B[:,lo,1].mean(1))*1000
direction=np.zeros_like(ax);direction[200:350]=ax[200:350]
level=np.array([np.sqrt(np.mean(audio[round(i*16000/24):round((i+1)*16000/24)]**2)) for i in range(len(e))])
level=gaussian_filter1d(level,.65,mode='nearest')
quiet=1-np.clip((level-.003)/.019,0,1);quiet=quiet**2*(3-2*quiet)
quiet=gaussian_filter1d(quiet,1.15,mode='nearest')
gap=basegap+e@ax;delta=quiet*np.clip(1.8-gap,-8,0)
delta=gaussian_filter1d(delta,.85,mode='nearest')
e=e+(delta[:,None]*direction[None,:]/max(1e-6,float(direction@direction)))
r=Rotation.from_rotvec((y[:,383:]/4).reshape(-1,3)).as_matrix().reshape(-1,4,3,3)
rot=np.einsum('jab,njbc->njac',m['neutral_rotations'],r)
np.savez(D/'audio_generated_motion_temporal.npz',**{'expression.coefficients':e.astype('f4'),'rotations.rotmats':rot.astype('f4'),'frame':np.arange(len(y))})
(D/'audio_generated_timeline_temporal.json').write_text(json.dumps(timeline,indent=2))
write(D/'demo_audio_temporal.wav',16000,np.int16(np.clip(audio,-1,1)*28000))
print('generated frames',len(y))
