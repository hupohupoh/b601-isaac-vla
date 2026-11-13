"""Read-only raw recording review with explicit state/action units."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def display_angles(values, unit):
    values = np.asarray(values, dtype=np.float64)
    if unit == "radians":
        return np.rad2deg(values), "°"
    if unit == "degrees":
        return values.copy(), "°"
    return values.copy(), ""


def append_observation(path, record):
    """Append observations, never edit source records or auto-apply a calibration."""
    from filelock import FileLock
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with FileLock(str(path) + ".lock", timeout=2):
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


class ReviewDataset:
    def __init__(self, root, *, number, unit=None, source_sha=None):
        self.root = Path(root)
        self.number, self.unit, self.source_sha = number, unit, source_sha
        self.info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        self.fps = self.info["fps"]
        tables = [pq.read_table(p) for p in sorted((self.root / "meta/episodes").rglob("*.parquet"))]
        self.episodes = {r["episode_index"]: r for r in pa.concat_tables(tables, promote_options="default").to_pylist()}
        self.episode_ids = sorted(self.episodes)
        self.cameras = [k.removeprefix("observation.images.") for k, v in self.info["features"].items() if v.get("dtype") == "video"]
        self.names = self.info["features"]["observation.state"]["names"]
        self.position_indices = [i for i, name in enumerate(self.names) if name.endswith(".pos")]
        if len(self.names) == 7:
            self.position_indices = list(range(7))
        if len(self.position_indices) != 7:
            raise ValueError("Cannot identify seven position fields")
        self._cache_path = None
        self._cache = None

    def load_episode(self, episode_id):
        metadata = self.episodes[int(episode_id)]
        path = self.root / self.info["data_path"].format(chunk_index=metadata["data/chunk_index"], file_index=metadata["data/file_index"])
        if path != self._cache_path:
            self._cache = pq.read_table(path).to_pandas()
            self._cache_path = path
        rows = self._cache[self._cache.episode_index == episode_id].sort_values("frame_index")
        if len(rows) != metadata["length"] or not np.array_equal(rows.frame_index, np.arange(len(rows))):
            raise ValueError("Episode frame sequence is incomplete")
        return ReviewEpisode(self, metadata, rows)


class ReviewEpisode:
    def __init__(self, dataset, metadata, rows):
        self.dataset, self.metadata = dataset, metadata
        self.length = len(rows)
        self.states_raw = np.stack(rows["observation.state"])
        self.states = self.states_raw[:, dataset.position_indices]
        self.actions = np.stack(rows["action"])
        self.timestamps = rows.timestamp.to_numpy()

    def sample(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        return {"state": self.states[index].tolist(), "action": self.actions[index].tolist(),
                "timestamp": float(self.timestamps[index])}

    def video_position(self, camera, index):
        key = "observation.images." + camera
        path = self.dataset.root / self.dataset.info["video_path"].format(video_key=key,
            chunk_index=self.metadata[f"videos/{key}/chunk_index"],
            file_index=self.metadata[f"videos/{key}/file_index"])
        return path, float(self.metadata[f"videos/{key}/from_timestamp"] + self.timestamps[index])

    def observation(self, label, camera, index):
        if label not in {"closed", "open"}:
            raise ValueError("Endpoint label must be closed or open")
        sample = self.sample(index)
        path, timestamp = self.video_position(camera, index)
        return {"version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_number": self.dataset.number, "source_sha": self.dataset.source_sha,
                "source_root": str(self.dataset.root), "episode_index": int(self.metadata["episode_index"]),
                "frame_index": int(index), "timestamp": sample["timestamp"], "camera": camera,
                "video_file": str(path), "video_timestamp": timestamp, "label": label,
                "unit": self.dataset.unit or "unconfirmed", "state_gripper_raw": sample["state"][-1],
                "action_gripper_raw": sample["action"][-1], "state_raw": self.states_raw[index].tolist(),
                "action_raw": sample["action"], "source": "human_visual_observation",
                "calibration_applied": False}

    def video_positions(self, cameras, index):
        return {camera: self.video_position(camera, index) for camera in cameras}


class VideoFrames:
    def __init__(self):
        self.path = None
        self.container = None
        self.stream = None
        self.iterator = None
        self.frame = None
        self.last_timestamp = -1.

    def close(self):
        if self.container is not None:
            self.container.close()
        self.container = None
        self.path = None
        self.frame = None
        self.last_timestamp = -1.

    def read(self, path, timestamp):
        import av
        path = Path(path)
        changed = self.path != path
        if changed:
            self.close()
            self.container = av.open(str(path))
            self.path = path
            self.stream = self.container.streams.video[0]
            self.stream.thread_count = 2
        if changed or timestamp < self.last_timestamp - 1e-5 or timestamp > self.last_timestamp + 1:
            self.container.seek(max(0, int(timestamp / self.stream.time_base)), stream=self.stream, backward=True)
            self.iterator = self.container.decode(self.stream)
            self.frame = None
        if self.frame is None or self.frame.time < timestamp - 1e-4:
            for frame in self.iterator:
                self.frame = frame
                if frame.time >= timestamp - 1e-4:
                    break
        if self.frame is None:
            raise ValueError("No video frame at the requested timestamp")
        self.last_timestamp = timestamp
        return self.frame.to_image()
