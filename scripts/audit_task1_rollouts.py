"""Re-simulate saved actions without rendering to audit sustained finger grasp.

Only audits completed trajectories; no model calls, no scene changes, no IK.
"""
import argparse,json,sys,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv

def audit(directory):
    result=json.loads((directory/'result.json').read_text())
    records=json.loads((directory/'trajectory.json').read_text())
    protocol_path=directory.parent/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    scene=result.get('scene_path',protocol.get('scene_path'))
    os.environ['B601_REFERENCE_LIMIT']=str(protocol.get('reference_limit',.2))
    e=B601MuJoCoEnv(scene=scene,render=False,jitter=result['jitter_m'],max_steps=result['steps'],
        camera_profile=result.get('camera_profile','full'),actuation_profile=result.get('actuation_profile','legacy'));e.reset(seed=result['seed'])
    duration=0.;longest=0.;deepest=(0.,None)
    try:
        for row in records:
            e.step(row['action']);fingers=set()
            for c in e.data.contact:
                bodies={int(e.model.geom_bodyid[c.geom1]),int(e.model.geom_bodyid[c.geom2])}
                if e.box_id in bodies:fingers |= bodies & e.finger_ids
                if -c.dist>deepest[0]:deepest=(float(-c.dist),[e.model.geom(c.geom1).name,e.model.geom(c.geom2).name])
            holding=len(fingers)==2 and e.data.xpos[e.box_id,2]-e.initial_z>.03
            duration=duration+1/30 if holding else 0.;longest=max(longest,duration)
        error=float(np.linalg.norm(e.data.xpos[e.box_id]-result['box_position']))
        if error>1e-7:raise RuntimeError(f'Action replay differs from saved rollout: {error}')
        return dict(model=result['model'],seed=result['seed'],geometric_success=result['success'],
            sustained_grasp_s=longest,grasped=longest>=.2-1e-8,
            strict_success=bool(result['success'] and longest>=.2-1e-8),
            deepest_penetration_m=deepest[0],deepest_contact=deepest[1],action_replay_error_m=error)
    finally:e.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('reports/task1_closed_loop_v1'));a=p.parse_args()
    rows=[]
    for directory in sorted(a.root.glob('*_seed*')):
        if not (directory/'result.json').exists():continue
        row=audit(directory);rows.append(row);print(json.dumps(row),flush=True)
    (a.root/'grasp_audit.json').write_text(json.dumps(rows,indent=2))
