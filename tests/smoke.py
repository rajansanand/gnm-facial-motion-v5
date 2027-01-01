import json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]
manifest=json.loads((p/'expanded/source_manifest.json').read_text())
assert len(manifest)==1092 and len({x['name'] for x in manifest})==1092
train=[x for x in manifest if x['split']=='train']
test=[x for x in manifest if x['split']=='test']
assert len(train)==912 and len(test)==180
assert not ({x['actor'] for x in train}&{x['actor'] for x in test})
a=np.load(p/'expanded/gnm_audio_temporal_v5.npz');b=np.load(p/'expanded/gnm_viseme_residual_v5.npz')
assert a['neutral_expression'].shape==(383,)
assert b['w'].shape==(43,183)
assert sum(a[k].size for k in ['w_eyes_brows','w_mouth_tongue','w_pose_gaze','emotion_base'])+b['w'].size==183644
x=np.load(p/'v5_demo/audio_generated_motion_v5_60.npz')
assert x['expression.coefficients'].shape==(535,383)
assert x['rotations.rotmats'].shape==(535,4,3,3)
assert np.isfinite(x['expression.coefficients']).all()
print('Manifest, fixed actor split, model shapes, and 60 fps motion passed.')
