# B601 data release v1

User scope: retain original author task text; include all eight retained datasets (old 1/3/4/5/6/7/8/9); public task numbers 1..27. Equal sampling across eight sources and then tasks within each source, as clarified in conversation. Preserve raw data, clean the task-owned data root, group process Markdown and evidence, deliver a single server-transfer archive.

## Design and assumptions

- Public task_id starts at 1, internal official LeRobot task_index starts at 0 because the installed loader uses iloc. Preserve an explicit mapping and original source identifiers.
- Accept official zero convention and DM/RS geometry difference as user-approved project assumptions. For old sources1/6/8, use degrees as the operational conversion assumption, clearly distinguished from capture-version proof. No sixfold gripper scaling on those sources; positive gripper values become zero, negatives unchanged.
- Retain validated v3 transforms for old sources3/4/5/7/9. Never repeat arm sign reversal or gripper scaling.
- Unified single LeRobot v3 dataset: 30Hz, seven joint motor angles in radians; external/wrist images. Source7 left stereo camera becomes external; right stereo is preserved in raw archive. Letterbox both source7 image streams to640x480, preserve aspect ratio and timestamps.
- Original task text retained, including twenty source5 color pairs. No label draft applied.
- Deterministic episode-level per-task train/validation split; keep at least one training episode and one validation episode per task. Publish train-only stats and portable sampler/loader, not an implication that merely writing weights changes native trainer behavior.
- Final archive contains only relative runtime paths and the finished dataset/configs/training utilities/docs/checksums. No Windows environment, model cache, raw duplicates or GPU jobs in the transfer archive.

## Execution

1. Export remaining sources1/6/8 to30Hz with the existing tested temporal converter; validate all numeric mappings and video frame counts.
2. Assemble source shards into one portable dataset; reindex all episodes/frames/tasks, standardize cameras, preserve task semantics and provenance, recompute affected statistics.
3. Integrate portable equal-source/task sampling helper, episode splits, train-only stats, and official-loader validation across all episode boundaries.
4. Validate transformations against all raw recordings; check original hashes and complete video/metadata consistency. Check sampling probabilities mathematically and test standalone training assets.
5. Group generated process Markdown under documents; move raw/intermediate sources and evidence into explicit archives, update useful launchers and retain relocation records. Delete only identified disposable partial/cache/empty test files after final validation.
6. Build a single portable tar archive, generate SHA256 and verify every archived member against a release manifest. Keep root tidy with final data, transfer, documents, archive, runtime/tools and a short text entry point.
7. Commit/push code, compact validation evidence and manifests. Report archive path/size/hash, task numbering/weight rule and operational assumptions. No training or motor access.
