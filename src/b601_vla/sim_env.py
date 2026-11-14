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
    def __init__(self,scene=None,render=True,jitter=0.,max_steps=600,camera_profile='dataset',actuation_profile='seeed_official'):
        if actuation_profile not in ('legacy','seeed_official'):raise ValueError('Unknown actuation profile')
        self.actuation_profile=actuation_profile
        if camera_profile not in ('dataset','full'):raise ValueError('Unknown camera profile')
        self.camera_profile=camera_profile
        default_scene='scene_task1_eval_dataset.xml' if camera_profile=='dataset' else 'scene_task1_eval.xml'
        if actuation_profile=='seeed_official':default_scene='scene_task1_seeed_actuators_final.xml'
        self.scene_path=Path(scene or ROOT/'assets/b601_dm/mjcf'/default_scene).resolve()
        self.model=mujoco.MjModel.from_xml_path(str(self.scene_path))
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
        self.max_reference_velocity=0.;self.max_reference_acceleration=0.;self.max_actual_velocity=0.
        self.max_actual_acceleration=0.;self.max_total_torque=np.zeros(6)
        self.max_servo_tracking_error=0.
        self.reference_position=self.data.ctrl.copy();self.reference_velocity=np.zeros(7)
        self.reference_acceleration=np.zeros(7)
        if self.actuation_profile=='seeed_official':
            from .reference_motion import ReferenceMotion
            self.motion=ReferenceMotion(self.data.ctrl.copy(),self.model.opt.timestep)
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
        target=np.r_[clipped[:6],-.05*clipped[6]/4.712]
        if self.actuation_profile=='seeed_official':self.motion.set_target(target)
        else:self.data.ctrl[:]=target
        self.steps+=1;target=self.steps/30
        while self.data.time < target-1e-9:
            if self.actuation_profile=='seeed_official':
                ref,vel,acc=self.motion.update();self.data.ctrl[:]=ref
                self.reference_position=ref;self.reference_velocity=vel;self.reference_acceleration=acc
                self.max_reference_velocity=max(self.max_reference_velocity,float(np.max(np.abs(vel[:6]))))
                self.max_reference_acceleration=max(self.max_reference_acceleration,float(np.max(np.abs(acc[:6]))))
            else:self.data.qfrc_applied[self.dadr]=self.data.qfrc_bias[self.dadr]
            mujoco.mj_step(self.model,self.data)
            self.max_actual_velocity=max(self.max_actual_velocity,float(np.max(np.abs(self.data.qvel[self.dadr]))))
            self.max_actual_acceleration=max(self.max_actual_acceleration,float(np.max(np.abs(self.data.qacc[self.dadr]))))
            self.max_total_torque=np.maximum(self.max_total_torque,np.abs(self.data.qfrc_actuator[self.dadr]))
            self.max_servo_tracking_error=max(self.max_servo_tracking_error,float(np.max(np.abs(self.data.qpos[self.qadr]-self.data.ctrl[:6]))))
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
        half=self.model.geom('purple_box_geom').size.copy()
        corners=np.array([[x,y,z] for x in [-half[0],half[0]] for y in [-half[1],half[1]] for z in [-half[2],half[2]]])
        world=corners @ self.data.xmat[self.box_id].reshape(3,3).T+pos
        base=self.data.geom('plate_base').xpos
        on_plate=bool(np.max(np.linalg.norm(world[:,:2]-base[:2],axis=1))<self.model.geom('plate_base').size[0])
        resting=abs(world[:,2].min()-(base[2]+self.model.geom('plate_base').size[1]))<.005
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
            actuation_profile=self.actuation_profile,scene_path=str(self.scene_path),reference_position=self.reference_position.tolist(),
            reference_velocity=self.reference_velocity.tolist(),reference_acceleration=self.reference_acceleration.tolist(),
            actual_joint_velocity=self.data.qvel[self.dadr].tolist(),total_joint_torque=self.data.qfrc_actuator[self.dadr].tolist(),
            max_reference_velocity_rad_s=self.max_reference_velocity,max_reference_acceleration_rad_s2=self.max_reference_acceleration,
            max_actual_velocity_rad_s=self.max_actual_velocity,max_actual_acceleration_rad_s2=self.max_actual_acceleration,
            max_total_joint_torque_nm=self.max_total_torque.tolist(),
            max_servo_tracking_error_rad=self.max_servo_tracking_error,
            clipped_action_steps=self.clipped,max_tracking_error_rad=self.tracking_error,max_penetration_m=self.max_penetration)

    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None
