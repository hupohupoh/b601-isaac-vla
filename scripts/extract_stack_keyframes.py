import cv2
from pathlib import Path

video_ext = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/videos/observation.images.external/chunk-000/file-014.mp4")
video_wrist = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/videos/observation.images.wrist/chunk-000/file-014.mp4")

out_dir = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/reports/real_stack_frames")
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_ext))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"External video: {total_frames} frames, {fps} fps")

# Extract keyframes within Episode 185: frames 0 to 548 (549 frames total)
key_frames = [0, 50, 150, 250, 350, 450, 540]
for kf in key_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, kf)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(str(out_dir / f"ep185_ext_{kf:03d}.jpg"), frame)
        print(f"Saved ep185_ext_{kf:03d}.jpg")
cap.release()

cap_w = cv2.VideoCapture(str(video_wrist))
for kf in key_frames:
    cap_w.set(cv2.CAP_PROP_POS_FRAMES, kf)
    ret, frame = cap_w.read()
    if ret:
        cv2.imwrite(str(out_dir / f"ep185_wrist_{kf:03d}.jpg"), frame)
        print(f"Saved ep185_wrist_{kf:03d}.jpg")
cap_w.release()
