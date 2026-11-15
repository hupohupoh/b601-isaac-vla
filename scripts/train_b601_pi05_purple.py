"""Independent PI05 preparation; no fallback to random pretrained weights."""
import json
from pathlib import Path
import train_b601_v1 as base
from train_b601_purple import single_helper


def policy_config(args,manifest,apis):
    import torch
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.configs.types import PolicyFeature,FeatureType
    model=args.project_root/'models/pi05_base'
    tokenizer=args.project_root/'models/pi05_paligemma_tokenizer'
    cfg=PI05Config.from_pretrained(str(model),local_files_only=True) if (model/'config.json').is_file() else PI05Config()
    cfg.input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(7,))}
    for key in base.MODEL_KEYS[2:]:
        h,w,c=manifest['info']['features'][key]['shape']
        cfg.input_features[key]=PolicyFeature(type=FeatureType.VISUAL,shape=(c,h,w))
    cfg.output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(7,))}
    cfg.device='cpu' if args.check_only else 'cuda';cfg.dtype=torch.bfloat16
    cfg.chunk_size=50;cfg.n_action_steps=50;cfg.empty_cameras=1
    cfg.use_relative_actions=False
    cfg.freeze_vision_encoder=False;cfg.train_expert_only=False
    cfg.gradient_checkpointing=True;cfg.compile_model=False;cfg.push_to_hub=False
    cfg.scheduler_warmup_steps=min(500,max(1,args.steps//10));cfg.scheduler_decay_steps=args.steps
    cfg.text_tokenizer_name=str(tokenizer)
    cfg.pretrained_path=model
    if not args.check_only:
        for path in [model/'model.safetensors',model/'config.json',tokenizer/'tokenizer_config.json']:
            if not path.is_file():raise FileNotFoundError('PI05 asset missing; training refused: '+str(path))
    return cfg,model,tokenizer


def strict_pi05(ctx):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors.torch import load_file
    # The installed compatibility from_pretrained may catch errors and return random weights.
    # Load/conversion/strict matching are explicit; any failure aborts the run.
    weights=load_file(str(ctx.base_model/'model.safetensors'),device='cpu')
    if not weights:raise ValueError('Empty PI05 checkpoint')
    model=PI05Policy(ctx.cfg.policy)
    weights=model._convert_openpi_state_dict(weights)
    model.load_state_dict(weights,strict=True)
    return model.to(ctx.cfg.policy.device)


def main():
    base.MAX_STEPS=5000;base.VAL_FRAMES_PER_SOURCE=160
    args=base.parse_args()
    if not args.run_name.startswith('pi05_b601_purple_') or args.resume_checkpoint is not None:
        raise ValueError('Dedicated PI05 prefix required; resume disabled')
    helper=single_helper(args)
    out=args.project_root/'reports/purple_single'/(args.run_name+'.selection.json')
    report=json.loads(out.read_text());report['start']='lerobot/pi05_base; strict loading; no random fallback';out.write_text(json.dumps(report,indent=2))
    base._load_release_helper=lambda root:helper
    base._policy_config=policy_config;base.strict_policy=strict_pi05
    original=base.check_context
    def check(ctx):
        result=original(ctx)
        assets={'model_config':(ctx.base_model/'config.json').is_file(),
                'model_weights':(ctx.base_model/'model.safetensors').is_file(),
                'tokenizer':(ctx.vlm_model/'tokenizer_config.json').is_file()}
        result['policy_loader_plan']={'architecture':'PI05','strict':True,'assets':assets,
            'scope':'Data/config CPU check only; model loading and forward/backward NOT tested',
            'ready_for_training':all(assets.values()),'quantiles':'single-task train-only q01/q99',
            'relative_actions':False,'empty_cameras':1,'gradient_checkpointing':True}
        return result
    base.check_context=check
    return base.main()

if __name__=='__main__':raise SystemExit(main())
