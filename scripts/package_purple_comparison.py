"""Six recorded camera views: two policies and the reference real episode."""
import argparse
from pathlib import Path
import av,cv2,numpy as np
from package_task1_eval_media import Video,label


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    release=Path('D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset')
    demos={}
    for cam in ['external','wrist']:
        with av.open(str(release/f'videos/observation.images.{cam}/chunk-000/file-000.mp4')) as v:
            frames=[]
            for frame in v.decode(video=0):
                frames.append(frame.to_ndarray(format='bgr24'))
                if len(frames)==448:break
        assert len(frames)==448;demos[cam]=frames
    for step in ['004000','005000']:
        names=[f'smolvla_{step}',f'act_{step}']
        caps={(n,c):cv2.VideoCapture(str(a.root/f'{n}_seed0/{c}.mp4')) for n in names for c in ['external','wrist']}
        out=a.root/f'smolvla_act_demo_{step}.mp4';writer=Video(out,1920,1080);previous={}
        try:
            for i in range(900):
                canvas=np.zeros((1080,1920,3),np.uint8)
                for col,name in enumerate(names+['real demo ep0']):
                    for row,cam in enumerate(['external','wrist']):
                        if col==2:im=demos[cam][min(i,447)]
                        else:
                            ok,im=caps[name,cam].read()
                            if ok:previous[name,cam]=im
                            else:im=previous[name,cam]
                        x=640*col;y=40 if row==0 else 560
                        canvas[y:y+480,x:x+640]=im
                        label(canvas,f'{name} | {cam}',x+10,y-12,.65)
                    text='DEMO ENDED: final frame held' if col==2 and i>=448 else (f't={min(i+1,448)/30:.2f}s real demo' if col==2 else f't={(i+1)/30:.2f}s simulation | ref 1 rad/s')
                    label(canvas,text,col*640+10,1068,.6)
                writer.write(canvas)
                if i==180:cv2.imwrite(str(a.root/f'preview_{step}.jpg'),canvas)
        finally:
            writer.close()
            for cap in caps.values():cap.release()
        with av.open(str(out)) as v:
            assert sum(1 for _ in v.decode(video=0))==900
        print('Verified video:',out,flush=True)

if __name__=='__main__':main()
