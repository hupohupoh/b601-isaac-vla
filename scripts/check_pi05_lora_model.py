"""CPU-only strict pretrained load, PEFT target, and processor integration check."""
import os,json,dataclasses,time
os.environ['CUDA_VISIBLE_DEVICES']=''
import train_b601_v1 as base
from train_b601_purple import single_helper
from train_b601_pi05_lora import configure_runtime
from collections import Counter


def main():
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);a=p.parse_args()
    base.MAX_STEPS=5000;base.VAL_FRAMES_PER_SOURCE=160
    args=base.parse_args(['--project-root',str(a.project_root),'--run-name','pi05_b601_purple_lora_cpucheck','--steps','5000','--batch-size','1','--check-only'])
    helper=single_helper(args);configure_runtime(args,helper);ctx=base.prepare(args)
    start=time.perf_counter();model=ctx.model_loader();model=model.wrap_with_peft(peft_cli_overrides=dataclasses.asdict(ctx.cfg.peft))
    total=sum(p.numel() for p in model.parameters());trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0<trainable<total*.05
    pre,post=ctx.processor_factory()
    import torch
    batch=torch.utils.data.default_collate([base._ModelRows(ctx.train)[0]])
    converted=pre(batch)
    assert converted['action'].shape[-2:]==(50,7)
    result={'strict_pretrained_load':True,'total_parameters':total,'trainable_parameters':trainable,
            'trainable_percent':100*trainable/total,'dtypes':dict(Counter(str(p.dtype) for p in model.parameters())),
            'processor_loaded':True,'normalized_action_shape':list(converted['action'].shape),'elapsed_s':time.perf_counter()-start,
            'gpu_used':False,'forward_backward_tested':False}
    out=a.project_root/'reports/pi05_lora';out.mkdir(exist_ok=True);(out/'cpu_model_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
