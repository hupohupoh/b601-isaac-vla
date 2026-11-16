"""Synchronous closed-loop smoke evaluation; no demonstration actions after reset."""
import argparse,io,json,sys,time,urllib.request
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv

def main():
    p=argparse.ArgumentParser();p.add_argument('--request-timeout',type=int,default=180);p.add_argument('--scene',type=Path);p.add_argument('--server-url',default='http://127.0.0.1:18065');p.add_argument('--models',nargs='+',default=['base','004000','005000']);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--steps',type=int,default=600);p.add_argument('--out',type=Path,default=Path('reports/task1_closed_loop'));p.add_argument('--jitter',type=float,default=.005);p.add_argument('--camera-profile',choices=['dataset','full'],default='dataset');p.add_argument('--actuation-profile',choices=['legacy','seeed_official'],default='seeed_official');p.add_argument('--execution-horizon',type=int,default=10);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 1<=a.execution_horizon<=50:raise ValueError('execution-horizon must be in [1,50]')
    if any(a.out.glob('*_seed*/result.json')):
        raise FileExistsError('Completed results already exist; use a new --out directory')
    summaries=[]
    for model in a.models:
        for seed in a.seeds:
            e=B601MuJoCoEnv(scene=a.scene,jitter=a.jitter,max_steps=a.steps,camera_profile=a.camera_profile,actuation_profile=a.actuation_profile);obs,info=e.reset(seed=seed)
            directory=a.out/f'{model}_seed{seed}';directory.mkdir(exist_ok=True)
            writers={cam:cv2.VideoWriter(str(directory/f'{cam}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(640,480)) for cam in ('external','wrist')}
            if not all(w.isOpened() for w in writers.values()):raise RuntimeError('Video writer unavailable')
            records=[];latencies=[];started=time.perf_counter()
            try:
                done=False
                while not done:
                    b=io.BytesIO();np.savez_compressed(b,model=model,seed=seed,reset=e.steps==0,state=obs['observation.state'],task=e.task,external=obs['observation.images.external'],wrist=obs['observation.images.wrist'])
                    t=time.perf_counter()
                    with urllib.request.urlopen(urllib.request.Request(a.server_url,data=b.getvalue(),method='POST'),timeout=a.request_timeout) as res:result=json.load(res)
                    latencies.append(time.perf_counter()-t)
                    for action in result['actions'][:a.execution_horizon]:
                        obs,_,terminated,truncated,info=e.step(action)
                        records.append({'action':action,'state':obs['observation.state'].tolist(),**info})
                        for cam,w in writers.items():w.write(cv2.cvtColor(obs['observation.images.'+cam],cv2.COLOR_RGB2BGR))
                        if terminated or truncated:done=True;break
                item={'model':model,'seed':seed,'jitter_m':a.jitter,'camera_profile':a.camera_profile,'execution_horizon':a.execution_horizon,'inference_device':result.get('device','unknown'),'inference_threads':result.get('threads'),**info,'wall_s':time.perf_counter()-started,'requests':len(latencies),'mean_request_s':float(np.mean(latencies))}
                print(json.dumps(item),flush=True);summaries.append(item)
                (directory/'trajectory.json').write_text(json.dumps(records))
                (directory/'result.json').write_text(json.dumps(item,indent=2))
                (a.out/'summary.json').write_text(json.dumps(summaries,indent=2))
            finally:
                for w in writers.values():w.release()
                e.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
