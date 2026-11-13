Copy this directory to RELEASE/training/, with requirements-release.txt beside
these scripts. The sibling dataset/ is the merged LeRobot v3 dataset; configs/
contains tasks.json, sources.json, splits.json and sampling.json.

Check locally on CPU, with no downloads or training:

```bash
python training/check_release.py /path/to/RELEASE
python training/check_release.py /path/to/RELEASE --reader-samples 3
```

If HF_HOME/HF_DATASETS_CACHE are not already set, the reader defaults them to
RELEASE.parent/.b601_cache/huggingface and RELEASE.parent/.b601_cache/datasets,
respectively, before importing HF/LeRobot. Explicit environment settings are
preserved. Runtime caches are outside the release directory and are not part
of the package; set these variables explicitly when a server has a preferred
scratch/cache disk.

The default check reads only scalar Parquet columns and JSON. The optional
reader check decodes a few training samples with the official reader. Missing
files, missing tasks, invalid weights, mismatched IDs or invalid splits fail
explicitly. No validation episode is used by load_training_dataset. Its stats
come only from training/train_stats.json, converted to NumPy arrays.

Sampling is **source -> task -> frame**, with replacement. Default source
weights are all 1: each of eight sources has probability 1/8, regardless of
frame count. Within a source, tasks have equal probability by default; within
a task, frames are uniform. Thus twenty tasks in original dataset 5 (release
source_id 4) each receive 1/160
overall probability, and that source receives 1/8, not its raw frame share.
Finite sample counts fluctuate around these probabilities. A sampler epoch
defaults to the training frame count. JSON weight keys use one-based source_id
and task_id; build_sampler input uses zero-based task_index. Edit the weight
maps in configs/sampling.json to change the mixture. Explicit zero disables a
source/task, but totals must stay positive. Every declared task must still have
training frames; omissions are errors.

**The native LeRobot training CLI does not automatically read these sampling
JSON files or activate this sampler.** Integrate the returned sampler explicitly
with a DataLoader; do not also pass shuffle=True or a different sampler:

```python
import sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

release = Path('/path/to/RELEASE')
sys.path.insert(0, str(release / 'training'))
from release_dataset import load_training_dataset, MODEL_INPUT_KEYS

ds, sampler = load_training_dataset(
    release, delta_timestamps={'action': [i / 30 for i in range(50)]}
)

class PolicyRows(Dataset):
    def __len__(self):
        return len(ds)

    def __getitem__(self, index):
        row = ds[index]
        result = {key: row[key] for key in MODEL_INPUT_KEYS}
        # Keep the author's original language instruction and chunk padding mask.
        for key in ('task', 'action_is_pad'):
            if key in row:
                result[key] = row[key]
        return result

loader = DataLoader(PolicyRows(), sampler=sampler, batch_size=8, num_workers=0)
# Pass ds.meta.stats to the policy's normalizer/processor construction too.
# Constructing this loader does not start training.
```

task_id, source_id and source_episode_index are audit metadata, never model
inputs. Motor angles are already in the release's declared units: do not
normalize the gripper to 0..1 or apply an additional sign/scale conversion here.
Task sentences are not rewritten. This helper forces Hub/Datasets offline mode
for local reads; callers should use a dedicated process if other work needs
Hub network access. WeightedRandomSampler is a single-process sampler; distributed
training needs an explicitly coordinated sampler strategy, not one independent
copy per rank.
