# Source-preserving B601 motor-angle datasets

This offline CPU pipeline implements the user's approved native-angle / camera-role / 30 Hz processing. It does not enable motors, choose tasks, relabel instructions, train a policy, or claim a source-to-DM calibration.

## Results

Inputs: `D:/B601_full_datasets_20261113`, pinned by its download manifest.

Outputs: `D:/B601_full_datasets_20261113/processed_30hz_motor_angles_v1`.

Profiles 3, 5 and 7 produce 210 episodes and 361,152 rows. Profiles 1, 4, 6, 8 and 9 are skipped because their gripper/control definitions cannot be established reliably. Inclusion here is based on definitional evidence, not task preference.

All seven motor angles use radians, with source zero, signs, gearing and ordering retained. Gripper angles are not normalized into widths and are not wrapped to +/-pi. The indexed output names do not imply a common physical coordinate convention. The existing P0 runtime data_contract.json remains a separate legacy interface; do not feed these native motor-angle datasets through that normalized-gripper contract.

## Tools

- `src/b601_vla/dataset30hz.py`: global grid, interpolation, causal hold, units, statistics and camera-key transformations.
- `scripts/process_datasets_30hz.py`: immutable-source LeRobot v3 export. New outputs only; `.incomplete` staging on failure.
- `scripts/validate_datasets_30hz.py`: all-row numeric reconstruction, metadata/video counts, task/auxiliary hashes, official LeRobot boundary reads and 50-action chunks.
- `configs/datasets_30hz.json`: source evidence, camera mapping, gripper directions and explicit skip reasons.
- `tests/test_dataset30hz.py`: causal indices, cross-shard phase, motor-angle preservation, invalid indices, metadata renaming and lossless decoded color-frame comparisons.

Use the D-drive `processing_env` for these offline tools. Official loader checks use LeRobot 0.7.0 and PyAV; older readers using torchvision VideoReader are incompatible with the installed newer torchvision. No model weights or simulation libraries are installed by the pipeline.

```powershell
python -m unittest discover -s tests -q
python scripts/process_datasets_30hz.py --raw-root D:\B601_full_datasets_20261113 --output D:\B601_full_datasets_20261113\processed_30hz_reproduction
python scripts/validate_datasets_30hz.py --output D:\B601_full_datasets_20261113\processed_30hz_reproduction
```

Do not use an already-populated output directory for reproduction. Full transformation files are kept locally, not committed. Tasks are copied byte-for-byte. Extra raw state/torque/velocity and host timestamp fields are preserved under each output's processing/original_numeric directory instead of being misrepresented as position features.

## Time and statistics

The target grid is globally anchored across all episodes/shards of one source. States are linearly sampled in continuous motor-angle space; action targets and RGB frames hold the preceding source sample. 30 Hz videos are copied exactly. 25 Hz video is re-encoded with an upward timestamp quantization that implements causal hold. The tool expects checked CFR MP4 sources; coarse-PTS or arbitrary VFR containers need additional handling.

Original sampled image statistics are retained for unchanged videos. Resampled videos get per-episode image statistics sampled once per output second using stride-4 RGB pixels. All numeric statistics are regenerated. These full-source statistics are validation artifacts, not train-only statistics: recompute after the user selects datasets and splits by episode/session.

Selection and language annotation remain the user's responsibility. Cross-source joint references, source-specific gripper gearing/tools and the target DM calibration require separate acceptance before hardware deployment or assuming one common action space.
