import os, time, sys, subprocess
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
os.environ["LP_NUM_THREADS"]="6"
import numpy as np, cv2, moderngl
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
base=Path(__file__).resolve().parent
d=dict(np.load(base.parent/'gnm_head.npz')); t=dict(np.load(base/'audio_generated_motion_v5_60.npz'))
v=d['template_vertex_positions']; tri=d['triangles']; w=d['skinning_weights'].T
groups={k:g for k,g in zip(d['vertex_group_names'],d['vertex_groups'])}
# Different synthetic identity, no identity copied from the driver.
rng=np.random.default_rng(73); ident=np.zeros(253,np.float32); ident[:15]=rng.normal(0, .65,15)
neutral=v+(ident@d['vertex_identity_basis'].reshape(253,-1)).reshape(-1,3)
joint=d['template_joint_positions']+(ident@d['joint_identity_basis'].reshape(253,-1)).reshape(4,3)
exp=t['expression.coefficients']; rots=t['rotations.rotmats']
# Use only generated neural-network predictions.
expressions=(exp@d['expression_basis'].reshape(383,-1)).reshape(len(exp),-1,3)
# Camera-space local rotations and linear blend skinning as in the lite refiner.
def mesh(i):
    R=rots[i].copy(); J=joint.copy()
    for j,p in [(1,0),(2,1),(3,1)]:
        R[j]=R[p]@R[j]; J[j]=J[p]+R[p]@(joint[j]-joint[p])
    shift=J-np.einsum('jab,jb->ja',R,joint)
    verts=np.einsum('nab,nb->na',(w@R.reshape(4,9)).reshape(-1,3,3),neutral+expressions[i])+w@shift
    return verts
m0=mesh(0); center=(m0.max(0)+m0.min(0))/2
print('bounds',m0.min(0),m0.max(0),'center',center,flush=True)
# Physically separate the cornea shell; use the underlying colored iris/sclera instead.
tri=tri[~(groups['eye_exteriors'][tri]>.5).all(1)].astype('i4')
# Matte character skin with colored anatomy, subtle cheek and lip tones.
col=np.repeat(np.array([[.69,.56,.47]],np.float32),len(v),axis=0)
def tint(g,c, strength=1):
    a=np.clip(groups[g],0,1)[:,None]*strength; col[:]=col*(1-a)+np.array(c)*a
tint('left_cheek_region',[.77,.42,.32],.22); tint('right_cheek_region',[.77,.42,.32],.22)
tint('upper_lip_region',[.63,.27,.24],.13); tint('lower_lip_region',[.74,.35,.31],.12)
tint('upper_lip',[.55,.24,.22],.25); tint('lower_lip',[.68,.31,.29],.25)
tint('mouth_sock',[.15,.055,.055]); tint('gums',[.64,.24,.27]); tint('teeth',[.96,.91,.78])
tint('tongue',[.64,.28,.28]); tint('scleras',[.93,.92,.86]); tint('irises',[.21,.37,.35]); tint('pupils',[.035,.045,.05])
# Soft eyebrow shade from existing anatomical brow regions, not an invented rig.
for g in ['left_brow_region','right_brow_region']:
    a=groups[g]*np.exp(-((neutral[:,1]-.319)/.005)**2)*0.12
    col[:]=col*(1-a[:,None])+np.array([.27,.16,.11])*a[:,None]
# Dark sweater material at the base of the sculpted neck.
cloth=np.clip((.146-neutral[:,1])/.015,0,1)[:,None]
col=col*(1-cloth)+np.array([.17,.25,.30])*cloth
ctx=moderngl.create_standalone_context(backend='egl')
W,H=1080,1130
prog=ctx.program(vertex_shader="""
#version 330
in vec3 pos; in vec3 norm; in vec3 rgb;
out vec3 N; out vec3 C; out vec3 P;
uniform vec3 center;
void main(){
 vec3 p=(pos-center)*vec3(1,-1,-1);
 // camera faces -Z in this coordinate convention; real camera-space rotation retained.
 gl_Position=vec4(p.x*5.1*1130.0/1080.0,p.y*5.1,-p.z*2.6,1.0);
 P=p; N=norm*vec3(1,-1,-1); C=rgb;
}
""",fragment_shader="""
#version 330
in vec3 N; in vec3 C; in vec3 P; out vec4 frag;
void main(){
 vec3 n=normalize(N);
 vec3 key=normalize(vec3(-.65,.85,1.3)); vec3 fill=normalize(vec3(.9,.15,.85));
 float k=max(dot(n,key),0.); float f=max(dot(n,fill),0.);
 float r=max(dot(n,normalize(vec3(.7,.4,-.7))),0.);
 vec3 light=vec3(.33,.34,.40)+k*vec3(.73,.68,.57)+f*vec3(.21,.28,.35)+r*vec3(.26,.38,.47);
 float spec=pow(max(dot(n,normalize(key+vec3(0.,0.,1.))),0.),32.)*.11;
 vec3 color=clamp(C*light+spec,0.,1.);
 frag=vec4(color,1.);
}
""")
prog['center'].value=tuple(float(x) for x in center)
vbo=ctx.buffer(reserve=len(v)*9*4); ibo=ctx.buffer(tri.tobytes()); vao=ctx.vertex_array(prog,[(vbo,'3f 3f 3f','pos','norm','rgb')],ibo)
tex=ctx.texture((W,H),4); dep=ctx.depth_renderbuffer((W,H)); fbo=ctx.framebuffer([tex],dep)
ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.CULL_FACE)
def waveform(i):
    a=mesh(i); face=np.cross(a[tri[:,1]]-a[tri[:,0]],a[tri[:,2]]-a[tri[:,0]])
    norm=np.zeros_like(a)
    for k in range(3): np.add.at(norm,tri[:,k],face)
    norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-8)
    vbo.write(np.concatenate((a,norm,col),axis=1).astype('f4').tobytes())
    fbo.use(); fbo.clear(.065,.095,.135,0.0); vao.render()
    return Image.frombytes('RGBA',(W,H),fbo.read(components=4)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
import json
from PIL import ImageFilter
timeline=json.loads((base/'audio_generated_timeline_60.json').read_text())
fontdir=Path('/usr/share/fonts/truetype/artifacts/manrope')
def F(n,b=False):
    p=fontdir/('Manrope_700Bold.ttf' if b else 'Manrope_400Regular.ttf')
    return ImageFont.truetype(str(p) if p.exists() else ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'),n)
# Native-resolution vignette, restrained design and large face for evaluating expression.
yy,xx=np.mgrid[:1920,:1080]
r=np.sqrt(((xx-540)/740)**2+((yy-850)/1100)**2); glow=np.exp(-r*r*1.7)[:,:,None]
bg=(np.array([13,19,28])+glow*np.array([36,52,57])).astype('uint8')
canvas0=Image.fromarray(bg); d0=ImageDraw.Draw(canvas0)
d0.text((65,80),'EXPANDED FACIAL MOTION',font=F(40,True),fill=(241,245,243))
d0.text((65,151),'GNM V5 / enlarged training corpus',font=F(31),fill=(160,206,199))
d0.line((65,213,1015,213),fill=(82,110,118),width=2)
d0.text((65,1830),'GNM AUDIO MOTION  /  ORIGINAL DIALOGUE',font=F(24,True),fill=(163,191,195))
def compose(i):
    canvas=canvas0.copy(); face=waveform(i)
    canvas.paste(face,(0,260),face)
    d=ImageDraw.Draw(canvas)
    cue=next(q for q in timeline if q['start_frame']<=i<q['end_frame'])
    d.rounded_rectangle((64,1440,1016,1760),radius=25,fill=(16,26,37),outline=(58,87,97),width=2)
    d.text((96,1472),'ACTING CUE  /  '+{'NEU':'NEUTRAL','HAP':'HAPPY','FEA':'FEAR','SAD':'SAD','ANG':'ANGRY','DIS':'DISGUST'}[cue['action']],font=F(31,True),fill=(99,212,194))
    # wrap on whitespace at max 870px
    words=cue['caption'].split(); lines=[]; line=''
    for word in words:
        cand=(line+' '+word).strip()
        if d.textlength(cand,font=F(48,True))>865 and line: lines.append(line);line=word
        else: line=cand
    if line:lines.append(line)
    for j,line in enumerate(lines):d.text((96,1555+j*64),line,font=F(48,True),fill=(235,241,246))
    d.rounded_rectangle((96,1721,984,1730),radius=4,fill=(54,79,89))
    d.rounded_rectangle((96,1721,96+max(6,int(888*(i+1)/len(exp))),1730),radius=4,fill=(99,212,194))
    d.text((1015,1833),f'{(i+1)/60:04.1f}s',font=F(24),fill=(163,191,195),anchor='ra')
    return canvas
if '--test' in sys.argv:
    for i in [x['frame'] for x in json.loads((base/'viseme_demo_qa_60.json').read_text())['bilabial_events']+json.loads((base/'viseme_demo_qa_60.json').read_text())['labiodental_events']]+[18,71,100,142,170,196]:
        compose(i).save(base/f'v4_60_test{i}.jpg',quality=92)
else:
    out=base/'GNM-V5-60fps-Silent.mp4'
    args=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r','60','-i','-','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE); started=time.monotonic()
    for i in range(len(exp)):
        proc.stdin.write(compose(i).tobytes())
        if i%120==0: print(i,round(time.monotonic()-started,2),flush=True)
    proc.stdin.close(); assert proc.wait()==0; print('Render seconds',time.monotonic()-started)
