# B601 30 Hz Native Motor Angle Processing Plan

> Execute the user's approved design in this session. Approval already supplied: preserve motor angles, resolve camera roles, produce 30 Hz copies, skip unresolved grippers, retain task text, and do not start training.

**Goal:** Produce independently readable LeRobot v3 source-preserving datasets with 30 Hz RGB and angle records, plus a documented skip list.

**Architecture:** Immutable raw datasets remain under D:/B601_full_datasets_20261113. Outputs go to processed_30hz_motor_angles_v1. All seven motor positions use radians, with original reference and signs preserved. Camera names become external/wrist. Source-specific reference systems remain separate; no unverified cross-source DM mapping. CPU-only conversion uses PyArrow, NumPy and FFmpeg. Existing P0 runtime contract is not used for these source-preserving datasets.

## Tasks

- [x] Add failing unit tests in tests/test_dataset30hz.py: causal image/action sampling, 25->30 phase alignment across episode/shard boundaries, 15->30 repetition, rad/degree conversion without normalization or wrapping, invalid frame sequences, metadata camera key renaming.
- [x] Implement src/b601_vla/dataset30hz.py and scripts/process_datasets_30hz.py. Use integer ceil division to align all shards to one source-global 30 Hz grid. Interpolate measured state linearly in continuous motor angle, hold executed action targets causally. Retain exact task IDs/text, preserve source frame provenance, regenerate all numeric episode/global statistics after transformation. Fail on unexplained measured angular discontinuities rather than guessing wrap corrections.
- [x] Confirm camera roles on multiple episodes per source before approving profile. Persist camera/angle evidence in configs/datasets_30hz.json. Re-encode only non-30 Hz video shards; copy 30 Hz video shards under renamed keys. Update every video/data reference, time offset, feature name, frame count and per-episode statistic.
- [x] Run unit tests with `python -m unittest discover -s tests -p test_dataset30hz.py -v`, then the full CPU test suite. Exercise video resampling on synthetic color frames at 25->30 and nonzero shard offsets, checking decoded colors against the causal source index.
- [x] Validate synthetic 25-to-30 color-frame fixtures and a complete source-3 export with the official loader before the remaining full profiles. Then convert all source profiles whose units/action semantics are established; record explicit reasons for skipped profiles.
- [x] Validate all output counts, frame IDs, task preservation, video frame counts/FPS, episode offsets, numeric finiteness, angle ranges, resampling provenance and statistics. Run an actual official LeRobot dataset read for both image/state/action samples and future action chunks. Keep full-video and loader checks separate from synthetic tests.
- [x] Publish results/report and resume instructions in the D output directory; update the old proposal to reflect native angles and 30 Hz. Commit and push reproducible code/config/tests/reports to the existing GitHub repository; never commit raw datasets or credentials.

## Acceptance limits

These outputs preserve the original hardware coordinate conventions. Successful format/read validation is not proof of DM calibration, source mixing compatibility, trained policy performance, or physical robot success. The user's task labels and first-stage selection remain untouched. A source with missing angle evidence is skipped rather than silently standardized.
