"""Approximate, constrained external-camera fit; do not change object orientation."""
import sys,json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,cv2
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv
ROOT=Path(__file__).resolve().parents[1]

def basis(azimuth,tilt):
    right=np.array([-np.sin(azimuth),np.cos(azimuth),0.])
    up=np.array([-np.cos(azimuth)*np.cos(tilt),-np.sin(azimuth)*np.cos(tilt),np.sin(tilt)])
    return np.array([right,up,np.cross(right,up)])

def project(points,C,B,fovy):
    v=(points-C)@np.array([B[0],-B[1],-B[2]]).T
    return (180/np.tan(fovy/2))*v[:,:2]/v[:,2:]+[320,240]

def main():
    directory=ROOT/'assets/b601_dm/mjcf';src=directory/'scene_task1_seeed_actuators_final.xml'
    xml=src.read_text();tree=ET.fromstring(xml)
    body=tree.find(".//body[@name='purple_box']");geom=body.find("geom[@name='purple_box_geom']")
    pos=np.array(list(map(float,body.get('pos').split())));half=np.array(list(map(float,geom.get('size').split())))
    bottom=pos[2]-half[2];half[2]=.075;pos[2]=bottom+.075
    xml=xml.replace('pos="'+body.get('pos')+'"','pos="'+' '.join(map(str,pos))+'"',1).replace('size="'+geom.get('size')+'"','size="'+' '.join(map(str,half))+'"',1)
    old=directory/'scene_task1_height150mm_camera_before.xml';old.write_text(xml)
    points=[]
    for i in range(4):points.append(list(map(float,tree.find(f".//geom[@name='review_tape_{i}']").get('fromto').split()))[:3])
    plate=np.array(list(map(float,tree.find(".//body[@name='white_plate']").get('pos').split())));plate[2]+=.008
    points.extend([plate.tolist(),list(map(float,tree.find(".//geom[@name='review_black_disc']").get('pos').split()))])
    points=np.array(points)
    observed=np.array([[239,129],[566,159],[557,359],[203,309],[393,300],[183,280]],float)
    def residual(x):return (project(points,x[:3],basis(x[3],x[4]),x[5])-observed).ravel()
    result=least_squares(residual,[.72,.1,.95,np.deg2rad(15),np.deg2rad(20),np.deg2rad(54)],
        bounds=([-.2,-.6,.5,np.deg2rad(7),np.deg2rad(15),np.deg2rad(25)], [1.6,1.,2.,np.deg2rad(23),np.deg2rad(45),np.deg2rad(75)]),loss='soft_l1',f_scale=5)
    C=result.x[:3];B=basis(*result.x[3:5]);fovy=np.rad2deg(result.x[5])
    camera=tree.find(".//camera[@name='external']")
    replacement='<camera name="external" pos="'+' '.join(map(str,C))+'" xyaxes="'+' '.join(map(str,B[:2].ravel()))+'" fovy="'+str(fovy)+'" />'
    import re
    xml=re.sub(r'<camera name="external"[^>]*/>',replacement,xml,count=1)
    new=directory/'scene_task1_height150mm_camera_upright.xml';new.write_text(xml)
    out=ROOT/'reports/camera_upright150';out.mkdir(exist_ok=True)
    real=cv2.imread(str(ROOT/'reports/task1_camera_revision/real/external_000.png'))
    rendered=[]
    for name,path in [('before',old),('after',new)]:
        env=B601MuJoCoEnv(scene=path,jitter=0,max_steps=1);obs,_=env.reset(seed=0)
        im=cv2.cvtColor(obs['observation.images.external'],cv2.COLOR_RGB2BGR);rendered.append(im);cv2.imwrite(str(out/f'{name}.png'),im);env.close()
    panel=np.zeros((540,1920,3),np.uint8)
    for i,(title,im) in enumerate(zip(['Before camera | height 150mm','Revised camera | height 150mm','Original real episode 0'],rendered+[real])):
        panel[40:520,i*640:(i+1)*640]=im;cv2.putText(panel,title,(i*640+10,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(out/'before_after_real.jpg'),panel)
    report={'method':'manual approximate table landmarks; zero camera roll about world vertical; camera azimuth constrained near object yaw; tilt 15..45deg. Not calibrated intrinsics.',
        'height_m':.15,'bottom_m':bottom,'camera_position':C.tolist(),'camera_xyaxes':B[:2].ravel().tolist(),'fovy':fovy,
        'azimuth_deg':float(np.rad2deg(result.x[3])),'tilt_from_vertical_deg':float(np.rad2deg(result.x[4])),
        'landmarks_world':points.tolist(),'landmarks_image':observed.tolist(),'reprojected':project(points,C,B,result.x[5]).tolist(),
        'landmark_rmse_px':float(np.sqrt(np.mean(np.sum(residual(result.x).reshape(-1,2)**2,axis=1)))),
        'box_physical_tilt_deg':0.,'scene':str(new)}
    (out/'fit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
