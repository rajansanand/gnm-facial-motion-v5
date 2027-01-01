"""Reproduce V5 on the fixed actor split. Trained release weights stay untouched.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='3';os.environ['OMP_NUM_THREADS']='3'
import numpy as np,json,time
from pathlib import Path
from train_intensive import read,actor_neutral,D,EMO
from train_temporal import splitrows,compose_base,train_region,REGIONS,predict_seq,metrics
from viseme_model import getseq,train,metrics as vis_metrics
from scipy.spatial.transform import Rotation
start=time.monotonic()
rows=read()
# Include only valid tracking + alignment (source SHA available).
rows=[r for r in rows if (D/'alignments'/f"{r['name']}.json").exists()]
tr=[r for r in rows if r['split']=='train'];te=[r for r in rows if r['split']=='test']
assert len(tr)>0 and len(te)>0
assert not {r['actor'] for r in tr}&{r['actor'] for r in te}
bas=actor_neutral(rows);trainseq=splitrows(tr,bas);testseq=splitrows(te,bas)
X=np.concatenate([r[0] for r in trainseq]);Y=np.concatenate([r[1] for r in trainseq])
mu=X[:,:-6].mean(0);sd=np.maximum(X[:,:-6].std(0),.05);base=compose_base(X,Y)
m={'feature_mu':mu,'feature_sd':sd,'emotion_base':base,'emotions':np.array(EMO)}
for cfg in REGIONS:
 m['w_'+cfg[0]]=train_region(trainseq,mu,sd,base,cfg)
 print('Fitted',cfg[0],flush=True)
old=dict(np.load(D/'gnm_audio_temporal_v5.npz'))
# Retain V4 neutral target avatar so comparison isolates motion training.
m['neutral_expression']=old['neutral_expression'];m['neutral_rotations']=old['neutral_rotations']
np.savez_compressed(D/'trained_temporal_v5.npz',**m)
seqnew=getseq(rows,bas,m)
w=train([r for r in seqnew if r[3]=='train'])
np.savez_compressed(D/'trained_viseme_v5.npz',w=w)
g=np.load(D.parent/'gnm_head.npz');names=g['vertex_group_names'];gr=g['vertex_groups']
u=gr[np.where(names=='upper_lip')[0][0]]>.5;l=gr[np.where(names=='lower_lip')[0][0]]>.5
axis=(g['expression_basis'][:,u,1].mean(1)-g['expression_basis'][:,l,1].mean(1))*1000
report={'clips':len(rows),'train_clips':len(tr),'test_clips':len(te),'train_actors':len({r['actor'] for r in tr}),'test_actors':len({r['actor'] for r in te}),'train_frames':len(X),'test_frames':sum(len(r[0]) for r in testseq),'training_seconds':round(time.monotonic()-start,2),'parameters':int(sum(m['w_'+c[0]].size for c in REGIONS)+base.size+w.size),'comparisons':{}}
report['comparisons']['all_test']={'clips':len(testseq),'v5_temporal':metrics(testseq,[predict_seq(x,m) for x,y,n in testseq],axis),'v5_viseme':vis_metrics([r for r in seqnew if r[3]=='test'],w)}
(D/'retrained_v5_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
