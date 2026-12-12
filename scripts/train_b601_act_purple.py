"""Independent ACT control: same purple data/split, random initialization."""
import json
from pathlib import Path
import train_b601_v1 as base
from train_b601_purple import single_helper


def policy_config(args,manifest,apis):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.configs.types import PolicyFeature,FeatureType
    features=manifest['info']['features']
    inputs={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(7,))}
    for key in base.MODEL_KEYS[2:]:
        h,w,c=features[key]['shape'];inputs[key]=PolicyFeature(type=FeatureType.VISUAL,shape=(c,h,w))
    cfg=ACTConfig(device='cpu' if args.check_only else 'cuda',input_features=inputs,
        output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(7,))},
        chunk_size=50,n_action_steps=50,pretrained_backbone_weights=None,push_to_hub=False)
    return cfg,Path('ACT_RANDOM_INITIALIZATION'),Path('NO_VLM')


def strict_act(ctx):
    from lerobot.policies.act.modeling_act import ACTPolicy
    return ACTPolicy(ctx.cfg.policy).to(ctx.cfg.policy.device)


def main():
    base.MAX_STEPS=5000;base.VAL_FRAMES_PER_SOURCE=160
    args=base.parse_args()
    if not args.run_name.startswith('act_b601_purple_') or args.resume_checkpoint is not None:
        raise ValueError('Independent ACT prefix required; fresh training only')
    helper=single_helper(args)
    out=args.project_root/'reports/purple_single'/(args.run_name+'.selection.json')
    report=json.loads(out.read_text());report['start']='ACT random weights, including ResNet18; no downloads';out.write_text(json.dumps(report,indent=2))
    base._load_release_helper=lambda root:helper
    base._policy_config=policy_config
    base.strict_policy=strict_act
    original=base.check_context
    def check(ctx):
        result=original(ctx)
        result['policy_loader_plan']={'architecture':'ACT','random_initialization':True,'vision_backbone':'resnet18','pretrained_backbone_weights':None}
        return result
    base.check_context=check
    return base.main()

if __name__=='__main__':raise SystemExit(main())
