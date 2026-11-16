import sys,json,re
from pathlib import Path
import numpy as np,cv2,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/five_left_near_positions'
OUT.mkdir(exist_ok=True)
source=ROOT/'assets/b601_dm/mjcf/scene_task1_height150mm_camera_upright.xml'
e=B601MuJoCoEnv(scene=source);e.reset(seed=0)
base=e.data.qpos[e.box_adr:e.box_adr+3].copy();base[:2]+=np.random.default_rng(0).uniform(-.005,.005,2)
records=json.loads((ROOT/'reports/camera_upright150_policy/smolvla_004000_seed0/trajectory.json').read_text());state=records[60]['state']
e.data.qpos[e.qadr]=state[:6];e.data.qpos[e.left]=-.05*state[6]/4.712;e.data.qpos[e.right]=.05*state[6]/4.712;mujoco.mj_forward(e.model,e.data)
cam=e.model.camera('wrist').id;C=e.data.cam_xpos[cam].copy();R=e.data.cam_xmat[cam].reshape(3,3).copy();f=180/np.tan(np.deg2rad(e.model.cam_fovy[cam]/2))
def uv(p):
 v=R.T@(p-C);return np.array([320+f*v[0]/-v[2],240-f*v[1]/-v[2]])
J=np.column_stack([(uv(base+np.eye(3)[i]*1e-5)-uv(base))/1e-5 for i in range(2)])
left=np.linalg.solve(J,[-1,0]);left/=np.linalg.norm(left)
back=np.linalg.solve(J,[0,1]);back/=np.linalg.norm(back)
plate=e.data.site_xpos[e.plate_id,:2].copy();yaw=np.deg2rad(15);rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
def gap(point):
 local=rot.T@(plate-point[:2]);return np.linalg.norm(np.maximum(np.abs(local)-[.06,.0225],0))-.153
rng=np.random.default_rng(20261116);positions=[]
for _ in range(10000):
 l=float(rng.uniform(.04,.18));b=float(rng.uniform(.05,.085));point=base.copy();point[:2]+=left*l+back*b;pix=uv(point)
 if gap(point)<.025 or not (30<pix[0]<uv(base)[0]-20 and uv(base)[1]+20<pix[1]<385):continue
 if any(np.linalg.norm(point[:2]-np.array(p['position_m'])[:2])<.028 for p in positions):continue
 i=len(positions)+1;path=source.parent/f'scene_left_near_p{i}.xml'
 text=re.sub(r'(<body name="purple_box" pos=")[^"]+',lambda m:m.group(1)+' '.join(map(str,point)),source.read_text(encoding='utf-8'),count=1);path.write_text(text,encoding='utf-8')
 positions.append({'id':i,'scene_path':str(path),'position_m':point.tolist(),'left_m':l,'back_m':b,'reference_wrist_uv':pix.tolist(),'plate_footprint_gap_m':gap(point),'offset_distance_m':float(np.linalg.norm(point[:2]-base[:2]))})
 if len(positions)==5:break
assert len(positions)==5
images=[]
for p in positions:
 e.data.qpos[e.box_adr:e.box_adr+3]=p['position_m'];mujoco.mj_forward(e.model,e.data);im=cv2.cvtColor(e.observe()['observation.images.wrist'],cv2.COLOR_RGB2BGR)
 cv2.putText(im,f'P{p["id"]}: Left {p["left_m"]*1000:.0f} / Near {p["back_m"]*1000:.0f}mm',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA);images.append(im)
cv2.imwrite(str(OUT/'positions_preview.jpg'),np.hstack(images));e.close()
protocol={'reference_limit':1,'positions':positions,'model':'smolvla_004000','round_seeds':[101],'steps':900,'fps':30,'execution_horizon':50,'jitter_m':0,'box_height_m':.15,'reference_pose':'Previous actual wrist pose at frame60 for direction only; rollout reset unchanged','direction':'Left=negative image u; back/near=positive image v, toward wrist/robot; user confirmed','anchor_position_m':base.tolist(),'world_left_xy':left.tolist(),'world_back_near_xy':back.tolist()}
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(positions),flush=True)
