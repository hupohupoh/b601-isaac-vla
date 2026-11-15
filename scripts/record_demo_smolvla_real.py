"""Record real demonstration commands through native actuators, beside a policy and real cameras."""
import os,sys,json,argparse
from pathlib import Path
os.environ['B601_REFERENCE_LIMIT']='1'
import av,cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv,episode_zero,RELEASE
from package_task1_eval_media import Video,label
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'reports/demo_smolvla_real_comparison');parser.add_argument('--policy',type=Path,default=ROOT/'reports/purple_single_comparison/smolvla_004000_seed0');args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    output=out/'six_views.mp4'
    if output.exists():raise FileExistsError('Completed comparison already exists')
    policy=args.policy
    result=json.loads((policy/'result.json').read_text())
    real={}
    for cam in ['external','wrist']:
        frames=[]
        with av.open(str(RELEASE/f'dataset/videos/observation.images.{cam}/chunk-000/file-000.mp4')) as v:
            for frame in v.decode(video=0):
                frames.append(frame.to_ndarray(format='bgr24'))
                if len(frames)==448:break
        assert len(frames)==448;real[cam]=frames
    _,actions=episode_zero();assert len(actions)==448
    env=B601MuJoCoEnv(scene=result['scene_path'],jitter=result['jitter_m'],max_steps=900,camera_profile='dataset',actuation_profile='seeed_official')
    env.reset(seed=result['seed'])
    caps={cam:cv2.VideoCapture(str(policy/f'{cam}.mp4')) for cam in ['external','wrist']}
    writer=Video(output,1920,1080)
    raw={cam:Video(out/f'demo_physics_{cam}.mp4',640,480) for cam in ['external','wrist']}
    records=[]
    try:
        for i in range(900):
            action=actions[min(i,len(actions)-1)]
            obs,_,_,_,info=env.step(action)
            records.append({'action':action.tolist(),'state':obs['observation.state'].tolist(),**info})
            canvas=np.zeros((1080,1920,3),np.uint8)
            for row,cam in enumerate(['external','wrist']):
                demo=cv2.cvtColor(obs['observation.images.'+cam],cv2.COLOR_RGB2BGR)
                raw[cam].write(demo)
                ok,learned=caps[cam].read();assert ok,'Missing policy recording'
                for col,(title,im) in enumerate([('Demo commands -> MuJoCo',demo),('SmolVLA single-task 004000',learned),('Real demonstration ep0',real[cam][min(i,447)])]):
                    x=col*640;y=40 if row==0 else 560
                    canvas[y:y+480,x:x+640]=im
                    label(canvas,title+' | '+cam,x+10,y-12,.55)
            label(canvas,f't={(i+1)/30:.2f}s | '+('holding final target' if i>=448 else 'original action through actuator'),10,1068,.56)
            label(canvas,f't={(i+1)/30:.2f}s | recorded closed-loop inference',650,1068,.56)
            label(canvas,'Real demo ended: final frame held' if i>=448 else f't={(i+1)/30:.2f}s | original cameras',1290,1068,.56)
            writer.write(canvas)
            if i in [0,180,447,899]:cv2.imwrite(str(out/f'preview_{i}.jpg'),canvas)
    finally:
        writer.close()
        for v in raw.values():v.close()
        for v in caps.values():v.release()
        env.close()
    (out/'demo_trajectory.json').write_text(json.dumps(records))
    (out/'demo_result.json').write_text(json.dumps(info,indent=2))
    checks={}
    for p in [output]+[out/f'demo_physics_{cam}.mp4' for cam in ['external','wrist']]:
        with av.open(str(p)) as v:
            stream=v.streams.video[0];count=sum(1 for _ in v.decode(video=0));assert count==900
            checks[p.name]={'frames':count,'fps':str(stream.average_rate),'codec':stream.codec_context.name}
    protocol={'reference_limit':1,'source_episode':0,'original_source_episode':0,'demo_frames':448,'simulation_frames':900,'jitter_m':result['jitter_m'],'seed':result['seed'],'scene_path':result['scene_path'],'policy_recording':str(policy),'policy':'single-task SmolVLA 004000','columns':['demonstration commands through native actuators','SmolVLA closed loop','real demonstration cameras'],'direct_qpos_replay':False,'demo_end':'hold last action; continue actual physics','real_end':'freeze final real frame','verification':checks}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (out/'说明.md').write_text('# 示范物理重放、SmolVLA、真实示范六路对比\n\n左列：原始ep0的action按30Hz送入当前MuJoCo原生执行器，实际状态由动力学生成，不是直接覆盖关节位置。中列：单任务SmolVLA 4000步检查点、seed0闭环录像。右列：同一数据来源的真实ep0双相机。上外部相机，下腕部相机。三列按播放时间比较，未按任务阶段人工对齐。\n\n与模型录像采用相同场景、seed0、±5mm扰动、1rad/s参考速度及1rad/s²参考加速度、18/7Nm总限矩。真实示范448帧约14.93秒，之后定格；左侧仅保持最后动作目标，物理仍继续运行，中间模型继续推理至30秒。\n\n左侧示范在当前仿真中未抓放成功，应先排查示范到仿真执行的映射与动态差异。视频用于定位差异，不证明模型训练失败。\n',encoding='utf-8')
    print(json.dumps({'output':str(output),'demo_success':info['success'],'demo_grasped':info['grasped'],'verification':checks}),flush=True)

if __name__=='__main__':main()
