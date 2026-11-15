"""SSH-tunnel-only, bounded single-session SmolVLA inference; no training."""
import argparse,io,json,os,time,traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--port',type=int,default=18065);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--threads',type=int,default=2);args=p.parse_args()
    if not 1<=args.threads<=8:raise ValueError('threads must be in [1,8]')
    root=args.project
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import torch
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device=='cuda':torch.cuda.set_per_process_memory_fraction(.25)
    runs={'smolvla':'smolvla_b601_purple_20261115T023017Z_2889999','act':'act_b601_purple_train_20261115T023537Z_2944391'}
    current=None;policy=None;pre=None;post=None
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload=json.dumps({'status':'ready','model':current,'device':args.device,'threads':args.threads}).encode();self.send_response(200);self.end_headers();self.wfile.write(payload)
        def do_POST(self):
            nonlocal current,policy,pre,post
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<8000000:raise ValueError('Invalid payload length')
                with np.load(io.BytesIO(self.rfile.read(size)),allow_pickle=False) as z:
                    name=str(z['model'].item());seed=int(z['seed']);reset=bool(z['reset']);task=str(z['task'].item())
                    batch={'observation.state':torch.from_numpy(z['state'].copy()).float().unsqueeze(0),'task':[task]}
                    for cam in ('external','wrist'):
                        a=z[cam].copy()
                        if a.shape!=(480,640,3) or a.dtype!=np.uint8:raise ValueError('Invalid RGB observation')
                        batch['observation.images.'+cam]=torch.from_numpy(a).permute(2,0,1).float().div(255).unsqueeze(0)
                if name not in ('smolvla_004000','smolvla_005000','act_004000','act_005000'):raise ValueError('Unknown model')
                if current!=name:
                    policy=None;pre=None;post=None
                    import gc
                    gc.collect()
                    if args.device=='cuda':torch.cuda.empty_cache()
                    family,step=name.split('_')
                    ck=root/'outputs/train'/runs[family]/'checkpoints'/step/'pretrained_model'
                    from safetensors.torch import load_file
                    weights=load_file(str(ck/'model.safetensors'))
                    if not weights or not all(torch.isfinite(v).all() for v in weights.values()):raise ValueError('Nonfinite checkpoint')
                    del weights
                    if family=='act':
                        from lerobot.policies.act.configuration_act import ACTConfig
                        from lerobot.policies.act.modeling_act import ACTPolicy
                        cfg=ACTConfig.from_pretrained(str(ck),local_files_only=True)
                        cfg.pretrained_backbone_weights=None
                        policy_class=ACTPolicy
                    else:
                        cfg=SmolVLAConfig.from_pretrained(str(ck),local_files_only=True)
                        cfg.load_vlm_weights=False;cfg.compile_model=False
                        cfg.vlm_model_name=str(root/'models/SmolVLM2-500M-Video-Instruct')
                        policy_class=SmolVLAPolicy
                    cfg.device=args.device
                    policy=policy_class.from_pretrained(str(ck),config=cfg,strict=True,local_files_only=True).to(args.device).eval()
                    pre,post=make_pre_post_processors(cfg,pretrained_path=str(ck),
                        preprocessor_overrides={'device_processor':{'device':args.device}})
                    current=name;print('loaded',name,flush=True)
                if reset:
                    torch.manual_seed(seed)
                    if args.device=='cuda':torch.cuda.manual_seed_all(seed)
                    policy.reset()
                started=time.perf_counter()
                with torch.inference_mode():
                    normalized=pre(batch);chunk=policy.predict_action_chunk(normalized)
                    actions=post(chunk).detach().float().cpu().numpy()[0]
                if actions.shape!=(50,7) or not np.isfinite(actions).all():raise ValueError('Invalid action chunk')
                payload=json.dumps({'actions':actions.tolist(),'inference_s':time.perf_counter()-started,'model':name,'device':args.device,'threads':args.threads}).encode()
                self.send_response(200);self.end_headers();self.wfile.write(payload)
            except Exception as exc:
                traceback.print_exc();self.send_response(500);self.end_headers();self.wfile.write(str(exc).encode())
    print('ready',args.port,flush=True)
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

if __name__=='__main__':main()
