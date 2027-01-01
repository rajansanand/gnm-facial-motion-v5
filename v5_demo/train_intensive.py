"""Audio -> identity-independent GNM face coefficients and rotations (CPU).
No faces, identity coefficients, speaker IDs, or raw audio are network inputs.
Actor split is fixed before training; heldout scores never choose model architecture.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
import numpy as np, json,time, pathlib,sys
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
D=pathlib.Path(__file__).resolve().parent
EMO=['ANG','DIS','FEA','HAP','NEU','SAD']
def read():
    arr=[]
    for p in sorted((D/'cache').glob('*.npz')):
        z=dict(np.load(p)); z['name']=p.stem; z['actor']=str(z['actor']);z['emotion']=str(z['emotion']);z['split']=str(z['split']);arr.append(z)
    return arr
def neutral_samples(z):
    idx=np.where(z['valid'])[0]
    return np.r_[idx[:4],idx[-4:]]
def actor_neutral(rows):
    a={}
    for actor in sorted({r['actor'] for r in rows}):
        clips=[r for r in rows if r['actor']==actor]
        neutral=[r for r in clips if r['emotion']=='NEU'] or clips
        e=np.concatenate([r['expr'][neutral_samples(r)] for r in neutral]); r=np.concatenate([r['rot'][neutral_samples(r)] for r in neutral])
        a[actor]=(np.median(e,axis=0),np.stack([Rotation.from_matrix(r[:,j]).mean().as_matrix() for j in range(4)]))
    return a
def data(rows,baselines):
    X=[];Y=[]; meta=[]
    for r in rows:
        v=r['valid']; e0,ro=baselines[r['actor']]
        e=r['expr'][v]-e0
        # rotation relative to neutral clip per actor, not an identity output
        dr=np.einsum('jab,njbc->njac',ro.transpose(0,2,1),r['rot'][v])
        rv=Rotation.from_matrix(dr.reshape(-1,3,3)).as_rotvec().reshape(len(e),12)
        # prioritize lower-face dynamics and head motion enough to support dialogue.
        target=np.column_stack((e,rv*4)).astype('f4')
        emotion=np.zeros((len(e),6),'f4');emotion[:,EMO.index(r['emotion'])]=1
        feat=np.column_stack((r['features'][v],emotion))
        X.append(feat);Y.append(target);meta.extend([r['name']]*len(e))
    return np.concatenate(X),np.concatenate(Y),np.array(meta)
