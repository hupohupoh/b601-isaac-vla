# Minimal gripper review GUI

User-approved scope: two synchronized videos side by side above, joint angles below (gripper prominent), basic text only. Local Tk window with dataset/episode/camera choices, shared play/pause, frame stepping and seek. Read all eight original datasets so unresolved grippers can be reviewed. Show measured state and commanded action separately. Confirmed radians display as degrees; unknown units stay raw and explicitly unconfirmed. Two optional endpoint buttons append observations without altering raw or processed data. No training or motor access.

- [x] Add failing tests for source metadata episode selection, seven-position selection from 21-state records, native-unit display, endpoint observations and two-camera offset synchronization.
- [x] Implement a small dataset/video reader and Tk window, with D-drive launcher and append-only definition records.
- [x] Test real playback/seek/step across all eight sources and metadata for all 631 episodes; run 68 CPU tests.
- [x] Launch and visually verify the actual Windows dual-video GUI; leave it available to the user.
- [x] Commit and push code to the existing repository, deliver the D-drive launcher location.
