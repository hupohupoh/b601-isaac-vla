"""IK physics sanity controller, NOT a learned policy or a demonstration replay."""
import sys,json,argparse
from pathlib import Path
import numpy as np
import mujoco
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv,episode_zero

def run(seed,render=False):
    # Historical v2 sanity check, not acceptance of the new actuator profile.
    e=B601MuJoCoEnv(render=render,jitter=.005,max_steps=1000,actuation_profile='legacy');e.reset(seed=seed)
    m=e.model;d=e.data;kin=mujoco.MjData(m);kin.qpos[:]=d.qpos
    kin.qpos[e.qadr]=episode_zero()[0][175,:6];mujoco.mj_forward(m,kin)
    bid=m.body('end_link').id;rot=kin.xmat[bid].reshape(3,3).copy();q=e.initial_state[:6].copy()
    start_box=d.xpos[e.box_id].copy();xy=start_box[:2]
    directory=Path('reports/task1_scene_review');directory.mkdir(exist_ok=True)
    writers={cam:cv2.VideoWriter(str(directory/f'physics_seed{seed}_{cam}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(640,480)) for cam in ('external','wrist')} if render else {}
    def solve(xyz):
        def residual(a):
            kin.qpos[e.qadr]=a;mujoco.mj_forward(m,kin);R=kin.xmat[bid].reshape(3,3)
            return np.r_[10*(kin.xpos[bid]+R@np.array([-.038,0,0])-xyz),.5*Rotation.from_matrix(rot.T@R).as_rotvec()]
        lim=m.jnt_range[[j.id for j in e.joints]]
        res=least_squares(residual,np.clip(q,lim[:,0]+1e-6,lim[:,1]-1e-6),bounds=(lim[:,0]+1e-6,lim[:,1]-1e-6),max_nfev=200)
        if np.linalg.norm(res.fun)>.02:raise RuntimeError('Unreachable physics sanity waypoint')
        return res.x
    try:
        for target,grip,frames in [([*xy,.17],-4.712,60),([*xy,.070],-4.712,60),([*xy,.070],0,30),([*xy,.18],0,60),([.6,.1,.18],0,60),([.6,.1,.078],0,60),([.6,.1,.078],-4.712,30),([.6,.1,.18],-4.712,60),([.6,.1,.18],-4.712,60)]:
            goal=solve(target);start=q.copy()
            for f in range(frames):
                u=(f+1)/frames;q=start+(goal-start)*(3*u*u-2*u*u*u)
                obs,_,_,_,info=e.step(np.r_[q,grip])
                for cam,w in writers.items():w.write(cv2.cvtColor(obs['observation.images.'+cam],cv2.COLOR_RGB2BGR))
        return {'seed':seed,'controller':'privileged_IK_physics_sanity_not_VLA','uses_object_ground_truth':True,**info}
    finally:
        for w in writers.values():w.release()
        e.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a=p.parse_args()
    rows=[]
    for s in a.seeds:
        r=run(s,render=s==a.seeds[0]);print(json.dumps(r),flush=True);rows.append(r)
    Path('reports/task1_scene_review/physics_sanity.json').write_text(json.dumps(rows,indent=2))
