"""Explicit asset download into this project; no training, no environment changes."""
import argparse,json,os
from pathlib import Path
os.environ.update(HF_HUB_ETAG_TIMEOUT='10',HF_HUB_DOWNLOAD_TIMEOUT='30')
from huggingface_hub import HfApi,snapshot_download
p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);a=p.parse_args()
root=a.project_root.resolve();api=HfApi();records=[]
for repo,directory,patterns in [
 ('google/paligemma-3b-pt-224','pi05_paligemma_tokenizer',['tokenizer*','special_tokens_map.json','added_tokens.json']),
 ('lerobot/pi05_base','pi05_base',['config.json','model.safetensors','model.safetensors.index.json','model-*.safetensors'])]:
 info=api.model_info(repo)
 path=root/'models'/directory;path.mkdir(parents=True,exist_ok=True)
 snapshot_download(repo,revision=info.sha,local_dir=path,allow_patterns=patterns,max_workers=2)
 records.append({'repo':repo,'sha':info.sha,'local_dir':str(path)})
report=root/'reports/pi05_purple';report.mkdir(parents=True,exist_ok=True)
(report/'assets.json').write_text(json.dumps(records,indent=2))
print('PI05 asset download completed; no training started')
