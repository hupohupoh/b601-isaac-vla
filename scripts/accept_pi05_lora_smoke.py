"""Reload the saved adapter into a strictly loaded CPU base before formal training."""
import os,json,dataclasses,re
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from pathlib import Path
import train_b601_v1 as base
from train_b601_purple import single_helper
from train_b601_pi05_lora import configure_runtime


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,required=True);a=parser.parse_args()
    root=a.project_root;report=Path((root/'reports/pi05_lora/smoke_latest_report.txt').read_text().strip())
    status=json.loads(report.read_text());assert status['status']=='passed' and status['returncode']==0
    run=(root/'reports/pi05_lora/smoke_latest_run.txt').read_text().strip();ck=root/'outputs/train'/run/'checkpoints/000020/pretrained_model'
    for name in ['config.json','adapter_config.json','adapter_model.safetensors','policy_preprocessor.json','policy_postprocessor.json']:
        assert (ck/name).is_file(),name
    from safetensors.torch import load_file
    saved=load_file(str(ck/'adapter_model.safetensors'))
    assert saved and all(torch.isfinite(v).all() for v in saved.values())
    assert any(k.endswith('lora_B.weight') and v.abs().max()>0 for k,v in saved.items()),'Adapter did not learn'
    args=base.parse_args(['--project-root',str(root),'--run-name','pi05_b601_purple_lora_reloadcheck','--steps','5000','--batch-size','1','--check-only'])
    helper=single_helper(args);configure_runtime(args,helper);ctx=base.prepare(args);torch.set_num_threads(8)
    model=ctx.model_loader()
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    loaded=PeftModel.from_pretrained(model,str(ck),is_trainable=False)
    current=get_peft_model_state_dict(loaded)
    assert set(current)==set(saved)
    for key in saved:torch.testing.assert_close(current[key].cpu(),saved[key],rtol=0,atol=0)
    from lerobot.policies.factory import make_pre_post_processors
    pre,post=make_pre_post_processors(ctx.cfg.policy,pretrained_path=str(ck),preprocessor_overrides={'device_processor':{'device':'cpu'}})
    batch=torch.utils.data.default_collate([base._ModelRows(ctx.train)[0]])
    converted=pre(batch);assert converted['action'].shape==(1,50,7)
    log=report.with_suffix('.log').read_text(errors='replace')
    last=re.findall(r'[^\r\n]*step:20[^\r\n]*',log)[-1]
    result={'status':'passed','smoke_run':run,'checkpoint':str(ck),'adapter_tensor_count':len(saved),'adapter_reload_exact':True,
            'saved_processors_loaded':True,'gpu_forward_backward_smoke_passed':True,'validation_loss':float(re.findall(r'eval_loss=([0-9.]+)',log)[-1]),
            'last_training_log':last,'source_id':1,'train_episodes':90,'val_episodes':10,'batch_size':8,'workers':8,'rank':16}
    (root/'reports/pi05_lora/smoke_accepted.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
