"""Sample V3 learned animation curves at 60Hz; regenerate blinks and V4 phones.
No encoded video is used to generate any output picture."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,json
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation,Slerp
from pathlib import Path
D=Path(__file__).parent
a=dict(np.load(D/'audio_generated_motion_temporal.npz'))
n=len(a['frame']);src=(np.arange(n)+.5)/24;dst=(np.arange(round(n*60/24))+.5)/60
t=np.clip(dst,src[0],src[-1])
a['expression.coefficients']=PchipInterpolator(src,a['expression.coefficients'],axis=0)(t).astype('f4')
rot=a['rotations.rotmats'];a['rotations.rotmats']=np.stack([Slerp(src,Rotation.from_matrix(rot[:,i]))(t).as_matrix() for i in range(4)],axis=1).astype('f4')
a['frame']=np.arange(len(dst))
np.savez_compressed(D/'audio_generated_motion_temporal_60.npz',**a)
old=json.load(open(D/'audio_generated_timeline_temporal.json'))
new=[dict(x,start_frame=round(x['start_frame']*2.5),end_frame=round(x['end_frame']*2.5),start_seconds=x['start_frame']/24,end_seconds=x['end_frame']/24) for x in old]
(D/'audio_generated_timeline_60.json').write_text(json.dumps(new,indent=2))
print('Sampled rig at',len(dst),'timestamps; same',n/24,'seconds')
