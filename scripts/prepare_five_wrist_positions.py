"""Five fixed tabletop locations constrained by a reference wrist-camera projection."""
import sys,json,re
from pathlib import Path
import numpy as np,cv2,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv,episode_zero
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/five_positions_two_rounds'

def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'assets/b601_dm/mjcf/scene_task1_height150mm_camera_upright.xml'
    env=B601MuJoCoEnv(scene=source);env.reset(seed=0)
    base=env.data.qpos[env.box_adr:env.box_adr+3].copy()
    base[:2]+=np.random.default_rng(0).uniform(-.005,.005,2) # exact previous reference initialization
    records=json.loads((ROOT/'reports/camera_upright150_policy/smolvla_004000_seed0/trajectory.json').read_text());frame=60;state=records[frame]['state']
    env.data.qpos[env.qadr]=state[:6]
    f=.05*np.clip(-state[6]/4.712,0,1);env.data.qpos[env.left]=f;env.data.qpos[env.right]=-f
    mujoco.mj_forward(env.model,env.data)
    cam=env.model.camera('wrist').id;C=env.data.cam_xpos[cam].copy();R=env.data.cam_xmat[cam].reshape(3,3).copy()
    focal=180/np.tan(np.deg2rad(env.model.cam_fovy[cam]/2))
    def project(p):
        v=R.T@(p-C)
        if v[2]>=0:raise ValueError('Position behind reference wrist camera')
        return np.array([320+focal*v[0]/-v[2],240-focal*v[1]/-v[2]])
    uv=project(base);J=np.column_stack([(project(base+np.eye(3)[i]*1e-5)-uv)/1e-5 for i in range(2)])
    left=np.linalg.solve(J,[-1.,0.]);left/=np.linalg.norm(left)
    back=np.linalg.solve(J,[0.,-1.]);back/=np.linalg.norm(back)
    rng=np.random.default_rng(20261116)
    shifts=[(0.,0.)]
    while len(shifts)<5:
        candidate=(float(rng.uniform(.008,.035)),float(rng.uniform(.004,.035)))
        if all(np.linalg.norm(left*(candidate[0]-q[0])+back*(candidate[1]-q[1]))>=.008 for q in shifts):shifts.append(candidate)
    positions=[];previews=[]
    for i,(l,b) in enumerate(shifts,1):
        point=base.copy();point[:2]+=left*l+back*b;pixel=project(point)
        assert pixel[0]<=uv[0]+.05 and pixel[1]<=uv[1]+.05,(pixel,uv)
        path=source.parent/f'scene_five_positions_p{i}.xml'
        text=re.sub(r'(<body name="purple_box" pos=")[^"]+',lambda m:m.group(1)+' '.join(map(str,point)),source.read_text(encoding='utf-8'),count=1)
        path.write_text(text,encoding='utf-8')
        env.data.qpos[env.box_adr:env.box_adr+3]=point;mujoco.mj_forward(env.model,env.data)
        image=cv2.cvtColor(env.observe()['observation.images.wrist'],cv2.COLOR_RGB2BGR)
        cv2.putText(image,f'P{i}: left {l*1000:.0f}mm, back {b*1000:.0f}mm',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
        previews.append(image)
        positions.append({'id':i,'scene_path':str(path),'position_m':point.tolist(),'left_m':l,'back_m':b,'reference_wrist_uv':pixel.tolist()})
    env.close()
    panel=np.hstack([cv2.resize(im,(480,360)) for im in previews]);cv2.imwrite(str(OUT/'positions_wrist_preview.jpg'),panel)
    protocol={'reference_limit':1,'box_height_m':.15,'reference_pose':'previous SmolVLA actual state frame60 (t=2.03s), preview kinematics only; rollout initial state unchanged',
        'direction_definition':'left = negative image u; back = negative image v (away from fingers) at fixed reference wrist pose',
        'anchor_previous_seed':0,'anchor_previous_jitter_m':.005,'reference_wrist_uv':uv.tolist(),'world_left_xy':left.tolist(),'world_back_xy':back.tolist(),
        'positions':positions,'round_seeds':[101,202],'model':'smolvla_004000','steps':900,'fps':30,'execution_horizon':50,'jitter_m':0,
        'note':'Same five positions in both rounds. New model noise seed per round; no extra position jitter. Direction constraint is placement at reference pose, not guaranteed after robot motion.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(protocol),flush=True)

if __name__=='__main__':main()
