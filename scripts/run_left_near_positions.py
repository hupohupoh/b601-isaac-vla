"""Five fresh left-and-near SmolVLA episodes in one ten-view video."""
import os,sys,json,subprocess,argparse
from pathlib import Path
import av,cv2,numpy as np
from package_task1_eval_media import Video,label
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/five_left_near_positions'

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);parser.add_argument('--server-url',default='http://127.0.0.1:18125');args=parser.parse_args();OUT=args.out.resolve()
    protocol=json.loads((OUT/'protocol.json').read_text());env=os.environ.copy();env['B601_REFERENCE_LIMIT']='1'
    for position in protocol['positions']:
        directory=OUT/f'p{position["id"]}';directory.mkdir(exist_ok=True)
        (directory/'protocol.json').write_text(json.dumps({'reference_limit':1,'position':position,'jitter_m':0},indent=2))
        if all((directory/f'{protocol["model"]}_seed{seed}/result.json').is_file() for seed in protocol['round_seeds']):
            continue
        subprocess.run([sys.executable,str(ROOT/'scripts/eval_task1_closed_loop.py'),
            '--server-url',args.server_url,'--scene',position['scene_path'],
            '--models',protocol['model'],'--seeds',*map(str,protocol['round_seeds']),
            '--steps','900','--execution-horizon','50','--jitter','0','--out',str(directory)],
            env=env,check=True,stdout=subprocess.PIPE,text=True)
        for seed in protocol['round_seeds']:
            result=json.loads((directory/f'{protocol["model"]}_seed{seed}/result.json').read_text())
            print(json.dumps({'position':position['id'],'seed':seed,'success':result['success'],'grasped':result['grasped'],'lift_m':result['lift_m']}),flush=True)
    summary=[]
    for round_id,seed in enumerate(protocol['round_seeds'],1):
        captures={}
        for p in protocol['positions']:
            d=OUT/f'p{p["id"]}'/f'{protocol["model"]}_seed{seed}'
            result=json.loads((d/'result.json').read_text());summary.append({'round':round_id,'position':p['id'],**result})
            for cam in ['external','wrist']:captures[p['id'],cam]=cv2.VideoCapture(str(d/f'{cam}.mp4'))
        output=OUT/'five_positions_ten_views.mp4'
        writer=Video(output,3200,1080);previous={}
        try:
            for i in range(900):
                panel=np.zeros((1080,3200,3),np.uint8)
                for col,p in enumerate(protocol['positions']):
                    for row,cam in enumerate(['external','wrist']):
                        key=(p['id'],cam);ok,im=captures[key].read()
                        if ok:previous[key]=im
                        else:im=previous[key] # preserve success-ended final frame
                        x=col*640;y=40 if row==0 else 560
                        panel[y:y+480,x:x+640]=im
                        label(panel,f'Round {round_id} | P{p["id"]} | {cam} | t={(i+1)/30:.1f}s',x+10,y-12,.62)
                    label(panel,f'L {p["left_m"]*1000:.0f}mm / Back {p["back_m"]*1000:.0f}mm'+(' | initial plate overlap' if p.get('initial_plate_overlap') else ' | SmolVLA 4000'),col*640+10,1068,.58)
                writer.write(panel)
                if i in [0,180,899]:cv2.imwrite(str(OUT/f'round_{round_id}_preview_{i}.jpg'),panel)
        finally:
            writer.close()
            for capture in captures.values():capture.release()
        with av.open(str(output)) as v:
            stream=v.streams.video[0];frames=sum(1 for _ in v.decode(video=0));assert frames==900 and str(stream.average_rate)=='30'
        print('Verified:',output,flush=True)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main()
