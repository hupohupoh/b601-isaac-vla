"""Offline camera review. Fits approximate manual landmarks; no policy calls."""
import sys,json
from pathlib import Path
import cv2,numpy as np,mujoco
from scipy.optimize import least_squares
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv,episode_zero,RELEASE
OUT=Path('reports/task1_camera_revision')

def fit_robot_camera():
    frames=[0,100,140,160,200,250,300,350]
    uv=np.array([[374,75],[378,72],[360,137],[341,161],[337,195],[410,246],[420,218],[370,75]],float)
    env=B601MuJoCoEnv(render=False,actuation_profile='legacy');states=episode_zero()[0];points=[]
    for frame in frames:
        env.data.qpos[env.qadr]=states[frame,:6];mujoco.mj_forward(env.model,env.data)
        points.append(env.data.geom('gripper_base_visual1').xpos.copy())
    env.close();points=np.array(points)
    def residual(x):
        f=np.exp(x[6]);K=np.array([[f,0,320],[0,f,240],[0,0,1]],float)
        return (cv2.projectPoints(points,x[:3],x[3:6],K,None)[0][:,0]-uv).ravel()
    best=None
    for focal in [250,400,600,900]:
        K=np.array([[focal,0,320],[0,focal,240],[0,0,1]],float)
        _,rv,tv=cv2.solvePnP(points,uv,K,None)
        lower=np.r_[np.full(6,-np.inf),np.log(180/np.tan(np.deg2rad(40)))]
        upper=np.r_[np.full(6,np.inf),np.log(180/np.tan(np.deg2rad(7.5)))]
        result=least_squares(residual,np.r_[rv.ravel(),tv.ravel(),np.log(focal)],bounds=(lower,upper),loss='soft_l1',f_scale=5,max_nfev=2000)
        R=cv2.Rodrigues(result.x[:3])[0];pos=-R.T@result.x[3:6]
        error=float(np.sqrt(np.mean(np.sum(residual(result.x).reshape(-1,2)**2,axis=1))))
        if pos[2]>0 and (best is None or error<best[0]):best=(error,result,pos,R)
    error,result,pos,R=best
    fovy=float(np.rad2deg(2*np.arctan(180/np.exp(result.x[6]))))
    rotation=R.T@np.diag([1,-1,-1])
    report=dict(method='manual approximate gripper crossbar centers across 8 state poses; not calibrated ground truth',frames=frames,observed_pixels=uv.tolist(),world_points=points.tolist(),pixel_residuals=residual(result.x).reshape(-1,2).tolist(),rmse_px=error,camera_position=pos.tolist(),camera_rotation_world=rotation.tolist(),fovy=fovy)
    OUT.mkdir(exist_ok=True);(OUT/'robot_landmark_fit.json').write_text(json.dumps(report,indent=2))
    return report

def compare_views():
    import av
    (OUT/'real').mkdir(parents=True,exist_ok=True)
    for cam in ['external','wrist']:
        wanted=[0,100,140,160]
        if all((OUT/'real'/f'{cam}_{f:03}.png').exists() for f in wanted):continue
        with av.open(str(RELEASE/f'dataset/videos/observation.images.{cam}/chunk-000/file-000.mp4')) as video:
            for i,frame in enumerate(video.decode(video=0)):
                if i in wanted:cv2.imwrite(str(OUT/'real'/f'{cam}_{i:03}.png'),frame.to_ndarray(format='bgr24'))
                if i>=max(wanted):break
    old=B601MuJoCoEnv(render=False,actuation_profile='legacy')
    new=B601MuJoCoEnv(scene='assets/b601_dm/mjcf/scene_task1_camera_review.xml',render=False,actuation_profile='legacy')
    states=episode_zero()[0];renderer_old=mujoco.Renderer(old.model,height=360,width=640)
    renderer_new=mujoco.Renderer(new.model,height=360,width=640)
    OUT.mkdir(exist_ok=True);records=[]
    def pose(env,frame):
        env.data.qpos[env.qadr]=states[frame,:6]
        q=.05*np.clip(-states[frame,6]/4.712,0,1)
        env.data.qpos[env.left]=q;env.data.qpos[env.right]=-q
        mujoco.mj_forward(env.model,env.data)
    def picture(renderer,env,cam):
        renderer.update_scene(env.data,camera=cam)
        return np.pad(renderer.render().copy(),((60,60),(0,0),(0,0)))
    for frame in [0,100,140,160]:
        pose(old,frame);pose(new,frame);rows=[]
        for cam in ['external','wrist']:
            real=cv2.imread(str(OUT/'real'/f'{cam}_{frame:03}.png'))
            before=cv2.cvtColor(picture(renderer_old,old,cam),cv2.COLOR_RGB2BGR)
            after=cv2.cvtColor(picture(renderer_new,new,cam),cv2.COLOR_RGB2BGR)
            cells=[]
            for title,im in [('REAL',real),('PREVIOUS V2',before),('REVIEW CANDIDATE',after)]:
                cv2.putText(im,f'{title} | {cam} | frame {frame}',(8,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2);cells.append(im)
            rows.append(np.hstack(cells))
        cv2.imwrite(str(OUT/f'compare_{frame:03}.png'),np.vstack(rows))
    # Isolate camera effect using identical candidate geometry and recorded arm
    # poses. Hide robot only for a counterfactual unoccluded segmentation render.
    m=new.model;d=new.data;cam=m.camera('external').id;oldcam=old.model.camera('external').id
    candidate=(m.cam_pos[cam].copy(),m.cam_quat[cam].copy(),float(m.cam_fovy[cam]))
    previous=(old.model.cam_pos[oldcam].copy(),old.model.cam_quat[oldcam].copy(),float(old.model.cam_fovy[oldcam]))
    for i in range(m.ngeom):
        body=m.geom_bodyid[i]
        if m.body(body).name not in ('world','purple_box','white_plate'):m.geom_group[i]=3
    box=m.geom('purple_box_geom').id
    renderer_new.enable_segmentation_rendering()
    for frame in [0,50,100,120,140,160,170]:
        pose(new,frame)
        for label,params in [('previous_camera',previous),('candidate_camera',candidate)]:
            m.cam_pos[cam]=params[0];m.cam_quat[cam]=params[1];m.cam_fovy[cam]=params[2]
            mujoco.mj_forward(m,d)
            counts=[]
            for hidden in [False,True]:
                option=mujoco.MjvOption();option.geomgroup[3]=0 if hidden else 1
                renderer_new.update_scene(d,camera='external',scene_option=option)
                seg=renderer_new.render();counts.append(int(np.sum((seg[:,:,0]==box)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))))
            records.append(dict(frame=frame,camera=label,visible_box_pixels=counts[0],unoccluded_box_pixels=counts[1],visible_fraction=counts[0]/counts[1] if counts[1] else None))
    (OUT/'visibility.json').write_text(json.dumps(records,indent=2))
    renderer_old.close();renderer_new.close();old.close();new.close()
    print(json.dumps(records,indent=2))

if __name__=='__main__':
    compare_views()
