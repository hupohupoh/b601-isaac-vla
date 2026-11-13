"""Minimal video + native motor-angle review window. No hardware access."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox

from PIL import ImageOps, ImageTk

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from b601_vla.gripper_viewer import ReviewDataset, VideoFrames, display_angles, append_observation

TITLES = {1: "盒子", 3: "蓝方块", 4: "圆片", 5: "堆方块", 6: "试管", 7: "毛巾", 8: "夹具", 9: "冰球"}


class Viewer:
    def __init__(self, root, raw_root, processed_root=None):
        self.root, self.raw_root = root, Path(raw_root)
        self.processed_root = Path(processed_root) if processed_root else None
        self.manifest = json.loads((self.raw_root / "download_manifest.json").read_text(encoding="utf-8"))
        if self.processed_root:
            self.manifest = [d for d in self.manifest if (self.processed_root / d["folder"] / "meta/info.json").exists()]
        self.profiles = {p["number"]: p for p in json.loads((PROJECT / "configs/datasets_30hz.json").read_text(encoding="utf-8"))["profiles"]}
        self.entries = {f"{d['number']} {TITLES[d['number']]}": d for d in self.manifest}
        self.frames = [VideoFrames(), VideoFrames()]
        self.episode = None
        self.index = 0
        self.playing = False
        self.timer = None
        self.setting_slider = False
        self.pictures = [None, None]
        self.photos = [None, None]
        root.title("夹爪（修正后）" if self.processed_root else "夹爪")
        root.geometry(f"{min(1180, root.winfo_screenwidth() - 80)}x{min(780, root.winfo_screenheight() - 100)}")
        root.minsize(860, 600)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        controls = ttk.Frame(root, padding=6)
        controls.grid(row=0, column=0, sticky="ew")
        ttk.Label(controls, text="数据").pack(side="left")
        self.dataset_choice = ttk.Combobox(controls, state="readonly", values=list(self.entries), width=18)
        self.dataset_choice.pack(side="left", padx=(4, 12))
        self.dataset_choice.bind("<<ComboboxSelected>>", self.change_dataset)
        ttk.Label(controls, text="示范").pack(side="left")
        self.episode_choice = ttk.Combobox(controls, state="readonly", width=7)
        self.episode_choice.pack(side="left", padx=(4, 12))
        self.episode_choice.bind("<<ComboboxSelected>>", self.change_episode)
        videos = ttk.Frame(root)
        videos.grid(row=1, column=0, sticky="nsew", padx=6)
        videos.rowconfigure(1, weight=1)
        self.camera_choices, self.camera_roles, self.videos = [], [], []
        for slot in range(2):
            videos.columnconfigure(slot, weight=1, uniform="views")
            header = ttk.Frame(videos, padding=(3, 2))
            header.grid(row=0, column=slot, sticky="ew")
            role = ttk.Label(header, text="")
            role.pack(side="left", padx=(0, 5))
            choice = ttk.Combobox(header, state="readonly", width=22)
            choice.pack(side="left", fill="x", expand=True)
            choice.bind("<<ComboboxSelected>>", self.change_camera)
            video = tk.Label(videos, background="#111111", width=1, height=1)
            video.grid(row=1, column=slot, sticky="nsew", padx=2)
            video.bind("<Configure>", lambda event: self.paint())
            self.camera_choices.append(choice)
            self.camera_roles.append(role)
            self.videos.append(video)
        transport = ttk.Frame(root, padding=6)
        transport.grid(row=2, column=0, sticky="ew")
        ttk.Button(transport, text="上一帧", command=lambda: self.step(-1), width=8).pack(side="left")
        self.play_button = ttk.Button(transport, text="播放", command=self.toggle_play, width=8)
        self.play_button.pack(side="left", padx=3)
        ttk.Button(transport, text="下一帧", command=lambda: self.step(1), width=8).pack(side="left")
        self.position_label = ttk.Label(transport, text="", width=22, anchor="e")
        self.position_label.pack(side="right")
        self.slider = ttk.Scale(transport, from_=0, to=1, command=self.seek)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.unit_label = ttk.Label(root, text="", padding=(8, 2))
        self.unit_label.grid(row=3, column=0, sticky="w")
        joints = ttk.Frame(root, padding=(6, 3))
        joints.grid(row=4, column=0, sticky="ew")
        self.joint_labels = []
        for j in range(6):
            joints.columnconfigure(j, weight=1)
            label = ttk.Label(joints, text=f"J{j + 1}", anchor="center", justify="center", font=("Microsoft YaHei UI", 11))
            label.grid(row=0, column=j, sticky="ew")
            self.joint_labels.append(label)
        self.gripper = ttk.Label(root, text="夹爪", anchor="center", font=("Microsoft YaHei UI", 21))
        self.gripper.grid(row=5, column=0, sticky="ew", pady=8)
        annotate = ttk.Frame(root, padding=6)
        annotate.grid(row=6, column=0, sticky="ew")
        ttk.Button(annotate, text="记为闭合", command=lambda: self.record("closed")).pack(side="left", padx=(0, 5))
        ttk.Button(annotate, text="记为张开", command=lambda: self.record("open")).pack(side="left")
        self.status = ttk.Label(annotate, text="")
        self.status.pack(side="left", padx=10)
        root.bind("<space>", lambda event: self.toggle_play())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.callback_error
        self.dataset_choice.current(0)
        root.after(100, self.change_dataset)

    def callback_error(self, kind, value, traceback):
        logging.error("GUI callback failed", exc_info=(kind, value, traceback))
        self.pause()
        self.status.configure(text="读取失败，见 gripper_gui.log")

    def change_dataset(self, event=None):
        self.pause()
        for reader in self.frames:
            reader.close()
        desc = self.entries[self.dataset_choice.get()]
        profile = self.profiles[desc["number"]]
        dataset_root = (self.processed_root or self.raw_root) / desc["folder"]
        self.dataset = ReviewDataset(dataset_root, number=desc["number"],
            unit="radians" if self.processed_root else profile.get("unit"), source_sha=desc["sha"])
        self.active_camera_mapping = ({camera: camera for camera in self.dataset.cameras}
            if self.processed_root else profile["cameras"])
        self.episode_choice.configure(values=self.dataset.episode_ids)
        self.episode_choice.current(0)
        cameras = self.dataset.cameras
        preferred = next((old for old, role in self.active_camera_mapping.items() if role in {"external", "external_left"}), cameras[0])
        wrist = next((old for old, role in self.active_camera_mapping.items() if role == "wrist"), cameras[-1])
        for choice, selected in zip(self.camera_choices, [preferred, wrist]):
            choice.configure(values=cameras)
            choice.set(selected)
        self.update_camera_roles()
        self.unit_label.configure(text="关节：实测 / 指令（度）" if self.dataset.unit else "关节：实测 / 指令（原值，单位未确认）")
        self.change_episode()

    def change_episode(self, event=None):
        self.pause()
        for reader in self.frames:
            reader.close()
        self.episode = self.dataset.load_episode(int(self.episode_choice.get()))
        self.slider.configure(to=max(1, self.episode.length - 1))
        self.show(0)

    def change_camera(self, event=None):
        self.pause()
        for reader in self.frames:
            reader.close()
        self.update_camera_roles()
        self.show(self.index)

    def update_camera_roles(self):
        desc = self.entries[self.dataset_choice.get()]
        mapping = self.active_camera_mapping
        labels = {"external": "外部", "external_left": "外部左", "external_right": "外部右", "wrist": "腕部"}
        for choice, label in zip(self.camera_choices, self.camera_roles):
            label.configure(text=labels.get(mapping.get(choice.get()), "视频"))

    def show(self, index):
        if self.episode is None:
            return
        self.index = max(0, min(int(index), self.episode.length - 1))
        sample = self.episode.sample(self.index)
        state, suffix = display_angles(sample["state"], self.dataset.unit)
        action, _ = display_angles(sample["action"], self.dataset.unit)
        for j, label in enumerate(self.joint_labels):
            label.configure(text=f"J{j + 1}\n{state[j]:.2f} / {action[j]:.2f}")
        self.gripper.configure(text=f"夹爪   实测 {state[-1]:.2f}{suffix}    指令 {action[-1]:.2f}{suffix}")
        self.position_label.configure(text=f"{self.index + 1}/{self.episode.length}   {sample['timestamp']:.2f} 秒")
        self.setting_slider = True
        self.slider.set(self.index)
        self.setting_slider = False
        self.status.configure(text="")
        cameras = [choice.get() for choice in self.camera_choices]
        positions = self.episode.video_positions(cameras, self.index)
        for slot, camera in enumerate(cameras):
            path, timestamp = positions[camera]
            self.pictures[slot] = self.frames[slot].read(path, timestamp)
        self.paint()

    def paint(self):
        for slot, video in enumerate(self.videos):
            if self.pictures[slot] is not None:
                size = (max(1, video.winfo_width() - 2), max(1, video.winfo_height() - 2))
                image = ImageOps.contain(self.pictures[slot], size)
                self.photos[slot] = ImageTk.PhotoImage(image)
                video.configure(image=self.photos[slot])

    def seek(self, value):
        if self.setting_slider or self.episode is None:
            return
        self.pause()
        self.show(round(float(value)))

    def step(self, delta):
        self.pause()
        self.show(self.index + delta)

    def pause(self):
        self.playing = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="播放")

    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.episode is not None:
            if self.index == self.episode.length - 1:
                self.show(0)
            self.playing = True
            self.play_button.configure(text="暂停")
            self.play_started = time.perf_counter() - self.index / self.dataset.fps
            self.tick()

    def tick(self):
        self.timer = None
        if not self.playing:
            return
        index = int((time.perf_counter() - self.play_started) * self.dataset.fps)
        self.show(index)
        if self.index >= self.episode.length - 1:
            self.pause()
        else:
            next_due = self.play_started + (self.index + 1) / self.dataset.fps
            self.timer = self.root.after(max(1, round((next_due - time.perf_counter()) * 1000)), self.tick)

    def record(self, label):
        if self.episode is not None:
            self.pause()
            cameras = [choice.get() for choice in self.camera_choices]
            observation = self.episode.observation(label, cameras[0], self.index)
            observation["view_variant"] = self.processed_root.name if self.processed_root else "original"
            observation["views"] = [{"camera": camera, "video_file": str(path), "video_timestamp": timestamp}
                for camera, (path, timestamp) in self.episode.video_positions(cameras, self.index).items()]
            append_observation(self.raw_root / "gripper_definitions.jsonl", observation)
            self.status.configure(text="已记录闭合" if label == "closed" else "已记录张开")

    def close(self):
        self.pause()
        for reader in self.frames:
            reader.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/B601_full_datasets_20261113"))
    parser.add_argument("--processed-root", type=Path)
    args = parser.parse_args()
    logging.basicConfig(filename=args.root / "gripper_gui.log", level=logging.ERROR, encoding="utf-8")
    root = tk.Tk()
    try:
        Viewer(root, args.root, args.processed_root)
    except Exception:
        logging.exception("Cannot initialize viewer")
        messagebox.showerror("夹爪", "无法打开数据，见 gripper_gui.log")
        root.destroy()
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
