"""Isolated purple-box experiment; existing multi-source entry and artifacts untouched."""
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import train_b601_v1 as base


def single_helper(args):
    helper=base._load_release_helper(args.release_root)
    manifest=helper.read_release_config(args.release_root)
    task=[t for t in manifest['tasks'] if t['source_id']==1]
    if len(task)!=1 or task[0]['task']!='Pick up the purple box and place it in white plate':
        raise ValueError('Purple task identity mismatch')
    episodes=pq.read_table(args.release_root/'dataset/meta/episodes').to_pandas()
    selected=episodes[episodes.source_id==1]
    ids=set(int(x) for x in selected.episode_index)
    manifest['tasks']=task
    manifest['sources']=[s for s in manifest['sources'] if s['source_id']==1]
    manifest['splits']={k:[x for x in manifest['splits'][k] if x in ids] for k in ['train_episode_indices','val_episode_indices']}
    manifest['sampling']={'mode':'source_then_task','source_weights':{'1':1},'task_weights':{'1':1}}
    train_ids=manifest['splits']['train_episode_indices']
    if not train_ids or not manifest['splits']['val_episode_indices'] or set(train_ids)&set(manifest['splits']['val_episode_indices']):
        raise ValueError('Invalid single-source split')
    arrays=pq.read_table(args.release_root/'dataset/data',columns=['action','observation.state'],filters=[('episode_index','in',train_ids)])
    stats={}
    for key in ['action','observation.state']:
        a=np.asarray(arrays[key].to_pylist(),dtype=np.float64)
        if a.shape[1]!=7 or not np.isfinite(a).all():raise ValueError('Bad numeric features')
        stats[key]={'min':a.min(0),'max':a.max(0),'mean':a.mean(0),'std':a.std(0),'count':np.array([len(a)])}
        for quantile in [.01,.10,.50,.90,.99]:stats[key][f'q{round(quantile*100):02d}']=np.quantile(a,quantile,axis=0)
    def numeric_tree(value):
        # Arrow nested list columns may contain object arrays of arrays.
        if isinstance(value,np.ndarray):
            return numeric_tree(value.tolist())
        if isinstance(value,(list,tuple)):
            return [numeric_tree(item) for item in value]
        return float(value)
    # Aggregate only this task's training episodes for visual statistics.
    train_meta=selected[selected.episode_index.isin(train_ids)]
    for cam in ['external','wrist']:
        key='observation.images.'+cam;prefix='stats/'+key+'/'
        values=lambda name:[numeric_tree(v) for v in train_meta[prefix+name]]
        means=np.array(values('mean'));stds=np.array(values('std'));weights=np.array([np.asarray(v).item() for v in train_meta[prefix+'count']]);weights=weights/weights.sum()
        mean=np.average(means,axis=0,weights=weights)
        stats[key]={'mean':mean,'std':np.sqrt(np.maximum(0,np.average(stds**2+means**2,axis=0,weights=weights)-mean**2)),
                    'min':np.min(np.array(values('min')),axis=0),'max':np.max(np.array(values('max')),axis=0),
                    'count':np.array([sum(np.asarray(v).item() for v in train_meta[prefix+'count'])])}
    original_load=helper.load_training_dataset
    helper.read_release_config=lambda root:manifest
    helper._train_stats=lambda root:stats
    helper.load_training_dataset=original_load
    report={'source':manifest['sources'][0]['repo_id'],'task':task[0]['task'],'splits':manifest['splits'],
            'train_frames':len(arrays),'val_frames':int(selected[selected.episode_index.isin(manifest['splits']['val_episode_indices'])].length.sum()),
            'stats_scope':'single-task training episodes only','start':'official base; no previous fine-tuned checkpoint','step_limit':5000}
    out=args.project_root/'reports/purple_single';out.mkdir(parents=True,exist_ok=True)
    (out/(args.run_name+'.selection.json')).write_text(json.dumps(report,indent=2))
    (out/(args.run_name+'.stats.json')).write_text(json.dumps({k:{n:v.tolist() for n,v in d.items()} for k,d in stats.items()},indent=2))
    return helper


def main():
    base.MAX_STEPS=5000
    base.VAL_FRAMES_PER_SOURCE=160
    args=base.parse_args()
    if not args.run_name.startswith('smolvla_b601_purple_'):raise ValueError('Dedicated purple run-name prefix required')
    if args.resume_checkpoint is not None:raise ValueError('This experiment starts from official base; resume disabled')
    helper=single_helper(args)
    original=base._load_release_helper
    base._load_release_helper=lambda root:helper
    try:return base.main()
    finally:base._load_release_helper=original

if __name__=='__main__':raise SystemExit(main())
