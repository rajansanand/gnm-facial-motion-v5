"""Retain V3 head/eyes/blinks verbatim and improve speech mouth movement using
aligned phones, trained temporal residual and GNM/OpenXR shape projection.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,json
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from viseme_model import VIS,weights,fmap
D=Path(__file__).parent
old=np.load(D/'audio_generated_motion_temporal_blink_60.npz')
e=old['expression.coefficients'].copy(); original=e.copy()
shape=np.load(D/'gnm_openxr_visemes.npz');w=np.load(D/'gnm_viseme_residual_v5.npz')['w']
timeline=json.load(open(D/'audio_generated_timeline_60.json'))
ph=json.load(open(D/'demo_phone_alignment.json'))
# Original V3 baseline already carries expression and gaze. Adjust 183 mouth/tongue directions.
V=[];XF=[];named=[]
for cue,ali in zip(timeline,ph):
    n=cue['end_frame']-cue['start_frame'];t=(np.arange(cue['start_frame'],cue['end_frame'])+.5)/60-cue['start_seconds']
    ww=weights(ali['phones'],t);V.append(ww);XF.append(fmap(ali['phones'],t))
    for a in ali['phones']:
        named.append({'phone':a['phone'],'word':a['word'],'start':a['start']+cue['start_seconds'],'end':a['end']+cue['start_seconds']})
v=np.concatenate(V);X=np.concatenate(XF);assert len(v)==len(e)
v=gaussian_filter1d(v,.825,axis=0,mode='nearest');v/=v.sum(axis=1,keepdims=True)
learned=e[:,200:383]+X@w
# Construct explicit semantic viseme pose on neutral shape; retain V3's
# learned expression with a weaker semantic guide (strong for rounded vowels/labiodentals).
strength=np.array([.55,.58,.60,.52,.50,.50,.44,.44,.60,.67,.45,.56,.48,.35])
s=(v@strength)[:,None]
# GNM shape deltas already operate around the component mean. Add a little model neutral bias except lip closure.
neutral=np.load(D/'gnm_audio_temporal_v5.npz')['neutral_expression'][200:383]
semantic=v@shape['delta']+neutral[None,:]*.25
mouth=(1-s)*learned+s*semantic
mouth=gaussian_filter1d(mouth,.9,axis=0,mode='nearest')
e[:,200:383]=mouth
# 3D anatomical inner-lip contact constraint using sparse GNM landmarks.
# Solve minimal-norm correction at the three inner lip pairs; carry over mouth width and emotion.
A=shape['gapA'][:,200:383];gap0=shape['gap0']; P=A.T@np.linalg.inv(A@A.T+np.eye(3)*.025)
rest=v[:,VIS.index('rest')];mbp=v[:,VIS.index('mbp')];fv=v[:,VIS.index('fv')]
# strong bilabial contact at true segment centers, ease onset/release.
closure=np.clip(rest*.96+mbp,0,1);closure=closure**2*(3-2*closure)
# On bilabials, the center must be closed even if advance coarticulation for
# the following vowel would otherwise weaken a short phone's peak.
ts=(np.arange(len(e))+.5)/60
for p in named:
    if p['phone'] not in ('M','B','P'): continue
    st,en=p['start'],p['end']; mid=(st+en)/2
    left=max(.025,(en-st)*.28); right=left
    onset=np.clip((ts-(st-.025))/max(.018,mid-left-(st-.025)),0,1)
    release=np.clip(((en+.018)-ts)/max(.018,(en+.018)-(mid+right)),0,1)
    q=np.minimum(onset,release);q=q*q*(3-2*q)
    closure=np.maximum(closure,q)
for i in range(len(e)):
    gap=gap0+shape['gapA']@e[i]
    # approximate physical contact; cap unlike a fully verified collision rig
    target=np.maximum(gap,0.2)
    target=(1-closure[i])*target+closure[i]*np.array([.35,.32,.35])
    # labiodental target keeps jaw nearly closed while GNM lower-lip-suck poses approach teeth.
    f=float(fv[i])*.75;target=(1-f)*target+f*np.array([1.6,1.5,1.6])
    e[i,200:383]+=(P@(target-gap)).astype('f4')
# Labiodental contact: derive a lower-lip / upper-incisor pair from actual
# GNM mesh geometry. Use same pair throughout each phone, prevent random
# nearest-neighbor switching. Only approximate contact, no full collision sim.
g=np.load(D.parent/'gnm_head.npz'); groups={k:z for k,z in zip(g['vertex_group_names'],g['vertex_groups'])}
ident=np.zeros(253,np.float32); ident[:15]=np.random.default_rng(73).normal(0,.65,15)
base=g['template_vertex_positions']+(ident@g['vertex_identity_basis'].reshape(253,-1)).reshape(-1,3)
EB=g['expression_basis']; lipids=np.where((groups['lower_lip']>.5)&(np.abs(base[:,0])<.014))[0]
toothids=np.where((groups['teeth']>.5)&(groups['upper_teeth_and_gums']>.5)&(np.abs(base[:,0])<.014))[0]
toothids=toothids[(base[toothids,2]>np.quantile(base[toothids,2],.5))&(base[toothids,1]<np.quantile(base[toothids,1],.45))]
from scipy.spatial.distance import cdist
contact_report=[]
for p in named:
    if p['phone'] not in ('F','V'):continue
    mid=(p['start']+p['end'])/2;i=int(np.clip(round(mid*60-.5),0,len(e)-1))
    ids=np.r_[lipids,toothids]; verts=base[ids]+(e[i]@EB[:,ids,:].reshape(383,-1)).reshape(-1,3)
    di=cdist(verts[:len(lipids)],verts[len(lipids):]);li,ti=np.unravel_index(np.argmin(di),di.shape)
    l,t=lipids[li],toothids[ti]
    J=(EB[200:383,l,:]-EB[200:383,t,:]).T*1000
    inv=J.T@np.linalg.inv(J@J.T+np.eye(3)*.10)
    a=verts[li]-verts[len(lipids)+ti];before_d=float(np.linalg.norm(a)*1000)
    # Gently bring the lower inner lip toward the upper incisor, never through it.
    for k in range(max(0,i-5),min(len(e),i+6)):
        u=max(0,1-abs(k-i)/5);u=u*u*(3-2*u)
        dvec=(base[l]-base[t]+e[k]@(EB[:,l,:]-EB[:,t,:]))*1000
        mag=float(np.linalg.norm(dvec))
        if mag>0.65:
            toward=(.65/mag-1)*dvec
            e[k,200:383]+=u*(inv@toward).astype('f4')
    final_d=float(np.linalg.norm((base[l]-base[t]+e[i]@(EB[:,l,:]-EB[:,t,:]))*1000))
    contact_report.append({'phone':p['phone'],'word':p['word'],'frame':i,'before_contact_filter_mm':before_d,'after_contact_filter_mm':final_d})
assert np.array_equal(e[:,:200],original[:,:200]) # exact facial acting/eyelids retained
assert np.isfinite(e).all()
new=dict(old);new['expression.coefficients']=e.astype('f4')
np.savez_compressed(D/'audio_generated_motion_v5_60.npz',**new)
(D/'audio_phone_timeline_v5_60.json').write_text(json.dumps(named,indent=2))
(D/'viseme_frames_v5_60.json').write_text(json.dumps([VIS[i] for i in np.argmax(v,axis=1)]))
# Quantify actual inner-lip gap at aligned bilabial centers (not phoneme accuracy guarantee).
before=gap0[None,:]+original@shape['gapA'].T;after=gap0[None,:]+e@shape['gapA'].T
frames=np.arange(len(e)); times=(frames+.5)/60
mbp_centers=[];fv_centers=[]
for a in named:
    p=a['phone']
    if p not in ['M','B','P','F','V']:continue
    i=int(np.clip(round(((a['start']+a['end'])/2)*60-.5),0,len(e)-1))
    item={**a,'frame':i,'prior_gap_mm':float(before[i].mean()),'v4_gap_mm':float(after[i].mean()),'weight':float(v[i,VIS.index('mbp' if p in ['M','B','P'] else 'fv')])}
    (mbp_centers if p in ['M','B','P'] else fv_centers).append(item)
qa={'phone_count_non_silence':sum(a['phone']!='SIL' for a in named),'bilabial_events':mbp_centers,'labiodental_events':fv_centers,
    'prior_bilabial_mean_gap_mm':float(np.mean([x['prior_gap_mm'] for x in mbp_centers])),
    'v4_bilabial_mean_gap_mm':float(np.mean([x['v4_gap_mm'] for x in mbp_centers])),
    'minimum_inner_gap_mm':float(after.min()),'labiodental_contact_geometry':contact_report,'head_eye_motion_identical':True,'frames':len(e)}
(D/'viseme_demo_qa_60.json').write_text(json.dumps(qa,indent=2));print(json.dumps(qa,indent=2))
