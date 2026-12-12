# Minimal synchronized gripper review GUI

Run `scripts/gripper_review_gui.py --root D:/B601_full_datasets_20261113` with the D-drive `processing_env` Python for original data. The local `查看夹爪.cmd` and `查看修正后夹爪.cmd` launchers now add `--processed-root D:/B601_full_datasets_20261113/processed_30hz_gripper_negative_v2`; `查看原始夹爪.cmd` preserves the original eight-source view. Corrected view title explicitly says 修正后, uses the completed processed sources and interprets their stored units as radians.

Two videos appear side by side (external and wrist by default), driven by the same original dataset frame index. Each camera resolves its own video shard and episode timestamp offset. A shared play/pause, seek and frame-step row updates both views and the values together. Both camera selectors remain available; the towel dataset also offers its stereo right eye.

Six joint values appear underneath, with gripper values enlarged. Each displays measured feedback and commanded target separately. Confirmed degrees/radians display in degrees; unresolved units display untouched raw values and are explicitly marked unconfirmed. No inference about motor direction, gearing or calibration is applied.

The two endpoint buttons append human observations to `D:/B601_full_datasets_20261113/gripper_definitions.jsonl`, retaining both displayed camera paths/timestamps, episode/frame ID, native-unit state/target and original source revision. Observations do not overwrite recordings or automatically change dataset processing profiles. The viewer reads all eight original sources, including the skipped ones.

Checks: 68 CPU tests; real playback/seek/step for all eight sources; metadata loading and camera path checks for all 631 episodes; actual Windows dual-video layout inspected. Tests do not insert endpoint observations into the user's real definition file. Errors go to `gripper_gui.log`.
