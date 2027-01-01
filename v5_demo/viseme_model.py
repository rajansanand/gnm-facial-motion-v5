"""Transcript-aligned viseme residual model with continuous coarticulation.
All alignment labels originate from the exact licensed CREMA-D audio; no video
input during inference. Train/test split same actors as V3.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='3'
import numpy as np,time,json
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from train_intensive import D,read,actor_neutral,data,EMO
from train_temporal import predict_seq
VIS=['rest','mbp','fv','th','l','aa','ee','eh','oh','oo','s','sh','r','other']
MAP={}
for k,phones in {
 'rest':'SIL SP SPN NSN', 'mbp':'M B P', 'fv':'F V', 'th':'TH DH','l':'L',
 'aa':'AA AE AH AW AY','ee':'IY IH Y','eh':'EH EY','oh':'AO OW OY','oo':'UW UH W',
 's':'S Z T D N','sh':'SH ZH CH JH','r':'R ER','other':'K G NG HH'
}.items():
 for p in phones.split():MAP[p]=VIS.index(k)
def weights(phones,t):
    """Smooth coarticulation from 10ms phone boundaries. Blend before onset
    with ~25ms anticipation; diphthongs transition between characteristic vowels.
    """
    t=np.asarray(t,float)+.025; a=np.zeros((len(t),len(VIS)),np.float32)
    for p in phones:
        name=p['phone'].upper().rstrip('012'); st=p['start'];en=p['end']
        # distribution smooth at boundaries, integrated on a 10ms time axis
        # no frame-staircase; use smoothstep overlapping support.
        width=.028 if name not in ('SIL','SP') else .032
        near=np.maximum(0,1-np.maximum(st-t,t-en)/width);near=np.minimum(1,near);near=near*near*(3-2*near)
        idx=MAP.get(name,VIS.index('other'))
        if name in ('AY','AW','OY','EY'):
            dest={'AY':'ee','AW':'oo','OY':'ee','EY':'ee'}[name]
            frac=np.clip((t-st)/max(.04,en-st),0,1);frac=np.clip((frac-.38)/.62,0,1)
            a[:,idx]+=near*(1-frac);a[:,VIS.index(dest)]+=near*frac
        else:a[:,idx]+=near
    empty=a.sum(1)<1e-6;a[empty,0]=1
    a/=np.maximum(a.sum(1,keepdims=True),1e-8)
    return a
def fmap(p,t):
    # Predict current viseme residual from neighboring phonetic context.
    return np.column_stack((weights(p,t),weights(p,t-.055),weights(p,t+.055),np.ones(len(t),'f4')))
def getseq(rows,base,m):
    out=[]
    for r in rows:
        p=D/'alignments'/f"{r['name']}.json"
        if not p.exists():continue
        x,y,_=data([r],base);t=r['times'][r['valid']]
        ph=json.load(open(p))['phones'];b=predict_seq(x,m)[:,200:383]
        out.append((fmap(ph,t),y[:,200:383],b,r['split'],r['actor'],r['name']))
    return out
def train(seq,alpha=180):
    n=seq[0][0].shape[1];AA=np.eye(n)*alpha;CC=np.zeros((n,183))
    for x,y,b,*_ in seq:
        tgt=gaussian_filter1d(y-b,.35,axis=0,mode='nearest')
        dx=np.diff(x,axis=0);dy=np.diff(tgt,axis=0);ddx=np.diff(x,n=2,axis=0)
        AA+=x.T@x+.6*dx.T@dx+1.7*ddx.T@ddx
        CC+=x.T@tgt+.6*dx.T@dy
    return solve(AA,CC,assume_a='pos').astype('f4')
def metrics(seq,w):
    Y=np.concatenate([r[1] for r in seq]);B=np.concatenate([r[2] for r in seq]);X=np.concatenate([r[0] for r in seq]);P=B+X@w
    rmse=lambda x,y:float(np.sqrt(np.mean((x-y)**2)))
    g=np.load(D.parent/'gnm_head.npz');names=g['vertex_group_names'];gr=g['vertex_groups'];E=g['expression_basis'][200:383]
    u=gr[np.where(names=='upper_lip')[0][0]]>.5;l=gr[np.where(names=='lower_lip')[0][0]]>.5
    a=(E[:,u,1].mean(1)-E[:,l,1].mean(1))*1000
    return {'prior_mouth_rmse':rmse(B,Y),'aligned_mouth_rmse':rmse(P,Y),'prior_aperture_rmse_mm':rmse(B@a,Y@a),'aligned_aperture_rmse_mm':rmse(P@a,Y@a),'prior_aperture_corr':float(np.corrcoef(B@a,Y@a)[0,1]),'aligned_aperture_corr':float(np.corrcoef(P@a,Y@a)[0,1])}
