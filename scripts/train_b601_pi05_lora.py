"""Isolated PI05 LoRA with parallel, prefetched loaders; shared entries unchanged."""
import os,json
import train_b601_v1 as base
import train_b601_pi05_purple as pi05
from train_b601_purple import single_helper


def configure_runtime(args,helper):
    policy_config=pi05.policy_config
    def lora_config(args,manifest,apis):
        cfg,model,tokenizer=policy_config(args,manifest,apis)
        cfg.use_peft=True;cfg.optimizer_lr=1e-4;cfg.scheduler_decay_lr=1e-5
        return cfg,model,tokenizer
    base._policy_config=lora_config;base.strict_policy=pi05.strict_pi05
    base._load_release_helper=lambda root:helper
    prepare=base.prepare
    def configured_prepare(*a,**kw):
        ctx=prepare(*a,**kw)
        from lerobot.configs.default import PeftConfig
        ctx.cfg.peft=PeftConfig(method_type='LORA',r=16,lora_alpha=16)
        ctx.cfg.num_workers=int(os.environ.get('B601_PI05_WORKERS','4'))
        if not 1<=ctx.cfg.num_workers<=8:raise ValueError('Workers must be in [1,8]')
        ctx.cfg.persistent_workers=True
        ctx.cfg.accelerator.gradient_accumulation.steps=int(os.environ.get('B601_PI05_ACCUM','1'))
        if ctx.cfg.accelerator.gradient_accumulation.steps<1:raise ValueError('Invalid accumulation')
        return ctx
    base.prepare=configured_prepare
    original=base.build_hooks
    def hooks(native,ctx):
        result=original(native,ctx);loader=result['make_dataloaders']
        def parallel_loaders(*a,**kw):
            previous=ctx.apis.torch.utils.data.DataLoader
            def configure(data,*aa,**kk):
                if kk.get('num_workers',ctx.cfg.num_workers)>0:
                    kk.update(num_workers=ctx.cfg.num_workers,persistent_workers=True,prefetch_factor=2,
                              multiprocessing_context='spawn')
                kk['pin_memory']=ctx.cfg.policy.device=='cuda'
                return previous(data,*aa,**kk)
            ctx.apis.torch.utils.data.DataLoader=configure
            try:return loader(*a,**kw)
            finally:ctx.apis.torch.utils.data.DataLoader=previous
        result['make_dataloaders']=parallel_loaders
        return result
    base.build_hooks=hooks
    check=base.check_context
    def checked(ctx):
        result=check(ctx)
        result['policy_loader_plan']={'architecture':'PI05','strict':True,'peft':'LORA','rank':16,'alpha':16,
            'targets':'official PI05 defaults: expert q/v and action/time projections',
            'base_model':str(ctx.base_model),'pretrained_sha256':'0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f'}
        result['input_pipeline']={'workers':ctx.cfg.num_workers,'prefetch_factor':2,'persistent_workers':True,
            'pin_memory':ctx.cfg.policy.device=='cuda','multiprocessing_context':'spawn',
            'micro_batch':ctx.cfg.batch_size,'gradient_accumulation':ctx.cfg.accelerator.gradient_accumulation.steps}
        return result
    base.check_context=checked


def main():
    base.MAX_STEPS=5000;base.VAL_FRAMES_PER_SOURCE=160
    args=base.parse_args()
    if not args.run_name.startswith('pi05_b601_purple_lora_') or args.resume_checkpoint is not None:
        raise ValueError('Independent LoRA prefix required; initial training only')
    helper=single_helper(args)
    p=args.project_root/'reports/purple_single'/(args.run_name+'.selection.json')
    d=json.loads(p.read_text());d['start']='PI05 pretrained + LoRA rank16';p.write_text(json.dumps(d,indent=2))
    configure_runtime(args,helper)
    return base.main()

if __name__=='__main__':raise SystemExit(main())
