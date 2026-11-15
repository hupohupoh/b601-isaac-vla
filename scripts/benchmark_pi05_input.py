"""CPU-only video input throughput and cross-worker equivalence; no policy or CUDA."""
import os,sys,json,time,hashlib,argparse
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from pathlib import Path
import train_b601_v1 as base
import train_b601_pi05_purple as pi05
from train_b601_purple import single_helper


def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);a=p.parse_args()
    args=base.parse_args(['--project-root',str(a.project_root),'--run-name','pi05_b601_purple_loaderbench','--steps','5000','--batch-size','4','--check-only'])
    helper=single_helper(args);base._policy_config=pi05.policy_config
    ctx=base.prepare(args,helper=helper)
    import torch
    indices=np.random.default_rng(42).integers(0,len(ctx.train),size=4*24).tolist()
    rows=[];expected=None
    for workers in [0,4,8]:
        kw={'num_workers':workers,'pin_memory':False}
        if workers:kw.update(prefetch_factor=2,persistent_workers=True,multiprocessing_context='spawn')
        loader=torch.utils.data.DataLoader(base._ModelRows(ctx.train),batch_size=4,sampler=indices,**kw)
        it=iter(loader);times=[];fingerprints=[]
        for i in range(24):
            start=time.perf_counter();batch=next(it);times.append(time.perf_counter()-start)
            h=hashlib.sha256()
            for key in ['action','observation.state','action_is_pad']:
                h.update(batch[key].numpy().tobytes())
            for key in base.MODEL_KEYS[2:]:h.update(batch[key][0].numpy().tobytes())
            h.update(json.dumps(batch['task']).encode());fingerprints.append(h.hexdigest())
        if expected is None:expected=fingerprints
        else:assert fingerprints==expected,'Worker pipeline altered decoded images, labels, or temporal samples'
        row={'workers':workers,'batches':24,'batch_size':4,'first_batch_s':times[0],
            'steady_mean_s':float(np.mean(times[4:])),'steady_p95_s':float(np.quantile(times[4:],.95)),
            'all_batch_mean_s':float(np.mean(times)),'sample_equivalence':True}
        rows.append(row);print(json.dumps(row),flush=True)
        if workers:it._shutdown_workers()
        del it,loader
    out=a.project_root/'reports/pi05_lora';out.mkdir(exist_ok=True)
    (out/'input_benchmark.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
