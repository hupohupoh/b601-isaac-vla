"""Task-1 synchronous MuJoCo environment. Approximate scene, not calibrated real hardware."""
from pathlib import Path
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parents[2]
RELEASE=Path('D:/B601_full_datasets_20261113/final/b601_dataset_v1')

def episode_zero():
    import pyarrow.parquet as pq
    table=pq.read_table(RELEASE/'dataset/data/chunk-000/file-000.parquet',
        columns=['episode_index','observation.state','action'],filters=[('episode_index','=',0)])
    return np.asarray(table['observation.state'].to_pylist()),np.asarray(table['action'].to_pylist())

class B601MuJoCoEnv:
    task='Pick up the purple box and place it in white plate'
    def __init__(self,scene=None,render=True,jitter=0.,max_steps=600,camera_profile='dataset'):
        if camera_profile not in ('dataset','full'):raise ValueError('Unknown camera profile')
        self.camera_profile=camera_profile
        default_scene='scene_task1_eval_dataset.xml' if camera_profile=='dataset' else 'scene_task1_eval.xml'
        self.model=mujoco.MjModel.from_xml_path(str(scene or ROOT/'assets/b601_dm/mjcf'/default_scene))
        self.data=mujoco.MjData(self.model);self.jitter=jitter;self.max_steps=max_steps
        self.joints=[self.model.joint(f'joint{i}') for i in range(1,7)]
        self.qadr=np.array([int(j.qposadr[0]) for j in self.joints]);self.dadr=np.array([int(j.dofadr[0]) for j in self.joints])
        self.left=int(self.model.joint('finger_left').qposadr[0]);self.right=int(self.model.joint('finger_right').qposadr[0])
        self.box_id=self.model.body('purple_box').id;self.plate_id=self.model.site('plate_center').id
        self.box_adr=int(self.model.joint('purple_box_joint').qposadr[0])
        self.box_vel=int(self.model.joint('purple_box_joint').dofadr[0])
        self.finger_ids={self.model.body(n).id for n in ['finger_left_link','finger_right_link']}
        self.initial_state=episode_zero()[0][0].astype(np.float64)
        self.renderer=mujoco.Renderer(self.model,height=360 if camera_profile=='dataset' else 480,width=640) if render else None
        self.reset()

    def reset(self,seed=None):
        mujoco.mj_resetData(self.model,self.data);rng=np.random.default_rng(seed)
        self.data.qpos[self.box_adr:self.box_adr+2]+=rng.uniform(-self.jitter,self.jitter,2)
        self.data.qpos[self.qadr]=self.initial_state[:6]
        f=.05*np.clip(-self.initial_state[6]/4.712,0,1)
        self.data.qpos[self.left]=f;self.data.qpos[self.right]=-f
        self.data.ctrl[:6]=self.initial_state[:6];self.data.ctrl[6]=f
        mujoco.mj_forward(self.model,self.data)
        self.steps=0;self.lifted=False;self.initial_z=float(self.data.xpos[self.box_id,2]);self.max_z=self.initial_z
        self.stable_time=0.;self.success=False;self.clipped=0;self.max_penetration=0.;self.tracking_error=0.
        self.grasped=False;self.grasp_duration=0.;self.max_grasp_duration=0.
        return self.observe(),self.info()

    def observe(self):
        state=np.r_[self.data.qpos[self.qadr],-4.712*np.clip(self.data.qpos[self.left]/.05,0,1)].astype(np.float32)
        obs={'observation.state':state,'task':self.task}
        if self.renderer:
            for cam in ('external','wrist'):
                self.renderer.update_scene(self.data,camera=cam)
                rgb=self.renderer.render().copy()
                if self.camera_profile=='dataset':rgb=np.pad(rgb,((60,60),(0,0),(0,0)))
                obs[f'observation.images.{cam}']=rgb
        return obs

    def step(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(7,) or not np.isfinite(a).all():raise ValueError('Expected seven finite absolute motor angles')
        lo=np.r_[self.model.jnt_range[[j.id for j in self.joints],0],-4.712]
        hi=np.r_[self.model.jnt_range[[j.id for j in self.joints],1],0.]
        clipped=np.clip(a,lo,hi);self.clipped+=int(np.any(a!=clipped))
        self.data.ctrl[:6]=clipped[:6];self.data.ctrl[6]=-.05*clipped[6]/4.712
        self.steps+=1;target=self.steps/30
        while self.data.time < target-1e-9:
            self.data.qfrc_applied[self.dadr]=self.data.qfrc_bias[self.dadr]
            mujoco.mj_step(self.model,self.data)
            if not np.isfinite(self.data.qpos).all():raise RuntimeError('Nonfinite simulation state')
        self.tracking_error=max(self.tracking_error,float(np.max(np.abs(self.data.qpos[self.qadr]-clipped[:6]))))
        pos=self.data.xpos[self.box_id];self.max_z=max(self.max_z,float(pos[2]));self.lifted=self.max_z-self.initial_z>.03
        finger_contact=False;touching_fingers=set()
        for c in self.data.contact:
            self.max_penetration=max(self.max_penetration,float(-c.dist))
            ids={int(self.model.geom_bodyid[c.geom1]),int(self.model.geom_bodyid[c.geom2])}
            if self.box_id in ids and ids & self.finger_ids:
                finger_contact=True;touching_fingers |= ids & self.finger_ids
        holding=len(touching_fingers)==2 and pos[2]-self.initial_z>.03
        self.grasp_duration=self.grasp_duration+1/30 if holding else 0.
        self.max_grasp_duration=max(self.max_grasp_duration,self.grasp_duration)
        self.grasped=self.grasped or self.max_grasp_duration>=.2-1e-8
        # Entire box footprint within usable plate, resting height, stationary,
        # released fingers; require one continuous second after sustained grasp.
        plate=self.data.site_xpos[self.plate_id]
        corners=np.array([[x,y,z] for x in [-.015,.015] for y in [-.0245,.0245] for z in [-.035,.035]])
        world=corners @ self.data.xmat[self.box_id].reshape(3,3).T+pos
        on_plate=bool(np.max(np.linalg.norm(world[:,:2]-plate[:2],axis=1))<.095)
        resting=abs(world[:,2].min()-(.037+.004))<.005
        still=np.linalg.norm(self.data.qvel[self.box_vel:self.box_vel+6])<.04
        released=not finger_contact and np.linalg.norm(self.data.site('tcp').xpos-pos)>.06
        self.stable_time=self.stable_time+1/30 if self.grasped and on_plate and resting and still and released else 0.
        self.success=self.stable_time>=1.-1e-6
        obs=self.observe();return obs,float(self.success),self.success,self.steps>=self.max_steps,self.info()

    def check_success(self):return bool(self.success)

    def info(self):
        return dict(success=bool(self.success),lifted=bool(self.lifted),lift_m=float(self.max_z-self.initial_z),
            grasped=bool(self.grasped),sustained_grasp_s=float(self.max_grasp_duration),
            stable_release_s=float(self.stable_time),steps=self.steps,sim_time=float(self.data.time),
            box_position=self.data.xpos[self.box_id].tolist(),plate_distance_m=float(np.linalg.norm(self.data.xpos[self.box_id,:2]-self.data.site_xpos[self.plate_id,:2])),
            clipped_action_steps=self.clipped,max_tracking_error_rad=self.tracking_error,max_penetration_m=self.max_penetration)

    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None
