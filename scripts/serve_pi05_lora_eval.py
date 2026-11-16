"""SSH-tunnel-only, bounded single-session PI05 LoRA inference; no training."""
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
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    from lerobot.policies.factory import make_pre_post_processors
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device=='cuda':torch.cuda.set_per_process_memory_fraction(.5)
    run=root/'outputs/train/pi05_b601_purple_lora_train_20261115T075029Z_2002597/checkpoints'
    current=None;policy=None;pre=None;post=None;loaded=set()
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
                if name not in ('pi05_003500','pi05_005000'):raise ValueError('Unknown model')
                if current!=name:
                    step=name.split('_')[1]
                    ck=run/step/'pretrained_model'
                    from safetensors.torch import load_file
                    weights=load_file(str(ck/'adapter_model.safetensors'))
                    if not weights or not all(torch.isfinite(v).all() for v in weights.values()):raise ValueError('Nonfinite adapter')
                    cfg=PI05Config.from_pretrained(str(ck),local_files_only=True)
                    cfg.device=args.device;cfg.compile_model=False
                    cfg.text_tokenizer_name=str(root/'models/pi05_paligemma_tokenizer')
                    if policy is None:
                        from types import SimpleNamespace
                        from train_b601_pi05_purple import strict_pi05
                        base=strict_pi05(SimpleNamespace(base_model=root/'models/pi05_base',cfg=SimpleNamespace(policy=cfg)))
                        policy=PeftModel.from_pretrained(base,str(ck),adapter_name=name,is_trainable=False)
                        loaded.add(name)
                    elif name not in loaded:
                        policy.load_adapter(str(ck),adapter_name=name,is_trainable=False);loaded.add(name)
                    policy.set_adapter(name);policy.eval()
                    actual=get_peft_model_state_dict(policy,adapter_name=name)
                    if set(actual)!=set(weights):raise ValueError('Adapter key mismatch')
                    for key in weights:torch.testing.assert_close(actual[key].cpu(),weights[key],rtol=0,atol=0)
                    del weights,actual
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
