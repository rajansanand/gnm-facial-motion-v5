"""CPU temporal motion regression trained on complete CREMA-D sequences.
Objective includes motion/velocity fit plus acceleration regularization. Each
facial region has a different time scale. The heldout six actors are not used
to fit parameters or select the fixed smoothing parameters.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
from pathlib import Path
import numpy as np,json,time
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.linalg import solve
from train_intensive import read,actor_neutral,data,D,EMO
# region, output range, temporal acoustic smoothing in 15 fps frames,
# target smoothing, velocity-fit weight, acceleration energy penalty, ridge.
REGIONS=[('eyes_brows',0,200,1.25,.8,.50,18.,4000.),
         ('mouth_tongue',200,383,.55,.30,.75,3.0,4000.),
         ('pose_gaze',383,395,2.1,1.1,.45,36.,4000.)]
def featmap(raw,mean,std):
    x=np.clip((raw[:,:-6]-mean)/std,-8,8)
    return np.column_stack([x,np.tanh(x),np.clip(x*x,0,16),raw[:,-6:],np.ones(len(x),np.float32)]).astype('f4')
def filt(z,s):
    return gaussian_filter1d(z,s,axis=0,mode='nearest') if s else z
def splitrows(rows,bas):
    seq=[]
    for r in rows:
        x,y,_=data([r],bas)
        seq.append((x,y,r['name']))
    return seq
def compose_base(X,Y):
    return np.stack([Y[np.argmax(X[:,-6:],1)==i].mean(0) for i in range(6)])
def train_region(seq,mean,std,base,cfg):
    _,a,b,sx,sy,vel,acc,alpha=cfg
    n=featmap(seq[0][0],mean,std).shape[1]; A=np.zeros((n,n),np.float64); C=np.zeros((n,b-a),np.float64)
    # whole sequences; all derivatives are computed strictly within source clips.
    for x,y,_ in seq:
        z=filt(featmap(x,mean,std),sx)
        b0=base[np.argmax(x[:,-6:],1),a:b]
        target=filt(y[:,a:b]-b0,sy)
        dz=np.diff(z,axis=0);dy=np.diff(target,axis=0); ddz=np.diff(z,n=2,axis=0)
        A+=z.T@z+vel*(dz.T@dz)+acc*(ddz.T@ddz)
        C+=z.T@target+vel*(dz.T@dy)
    A+=np.eye(n)*alpha;A[-1,-1]-=alpha*.99
    return solve(A,C,assume_a='pos').astype('f4')
def predict_seq(raw,model):
    z=featmap(raw,model['feature_mu'],model['feature_sd'])
    out=model['emotion_base'][np.argmax(raw[:,-6:],1)].copy()
    for cfg in REGIONS:
        name,a,b,sx,*_=cfg
        out[:,a:b]+=filt(z,sx)@model['w_'+name]
    return out
def previous_predict(raw,old):
    x=np.clip((raw[:,:-6]-old['feature_mu'])/old['feature_sd'],-8,8)
    z=np.column_stack([x,np.tanh(x),np.clip(x*x,0,16),raw[:,-6:]])
    return old['emotion_base'][np.argmax(raw[:,-6:],1)]+z@old['w']+old['b']
def metrics(seq,pred,axis):
    p=np.concatenate(pred);y=np.concatenate([r[1] for r in seq])
    rmse=lambda x,z:float(np.sqrt(np.mean((x-z)**2)))
    out={'motion_rmse':rmse(p,y),'lower_face_rmse':rmse(p[:,200:350],y[:,200:350]),'mouth_aperture_rmse_mm':rmse(p[:,:383]@axis,y[:,:383]@axis),
         'mouth_aperture_corr':float(np.corrcoef(p[:,:383]@axis,y[:,:383]@axis)[0,1])}
    # Acceleration proxy RMS on predicted 15fps parameters, never across clip boundaries.
    for name,a,b,*_ in REGIONS:
        dd=np.concatenate([np.diff(q[:,a:b],n=2,axis=0) for q in pred])
        out['acceleration_rms_'+name]=float(np.sqrt(np.mean(dd**2)))
    return out
