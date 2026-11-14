"""Create review videos from completed, recorded closed-loop runs; no simulation."""
import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np


class Video:
    def __init__(self, path, width, height):
        self.container = av.open(str(path), 'w')
        self.stream = self.container.add_stream('libx264', rate=30)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = 'yuv420p'
        self.stream.options = {'crf': '20', 'preset': 'fast'}

    def write(self, frame):
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format='bgr24')):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def label(frame, value, x, y, scale=.7, color=(240, 240, 240)):
    cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    models = ['base', '004000', '005000']
    protocol_path=args.root/'protocol.json'
    limit=json.loads(protocol_path.read_text()).get('reference_limit',.2) if protocol_path.exists() else .2
    rows = {name: json.loads((args.root / f'{name}_seed0/trajectory.json').read_text()) for name in models}
    lengths = {len(value) for value in rows.values()}
    if len(lengths) != 1:
        raise ValueError('Comparison requires equal-length completed recordings')
    captures = {(name, cam): cv2.VideoCapture(str(args.root / f'{name}_seed0/{cam}.mp4'))
                for name in models for cam in ['external', 'wrist']}
    comparison = Video(args.root / 'three_models_comparison.mp4', 1920, 1080)
    feedback = Video(args.root / '004000_feedback.mp4', 1280, 720)
    try:
        for index in range(next(iter(lengths))):
            frames = {}
            for key, capture in captures.items():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f'Missing recorded frame {index}: {key}')
                frames[key] = frame
            panel = np.zeros((1080, 1920, 3), np.uint8)
            for column, name in enumerate(models):
                x = column * 640
                panel[40:520, x:x+640] = frames[name, 'external']
                panel[560:1040, x:x+640] = frames[name, 'wrist']
                label(panel, f'{name} | external | t={(index+1)/30:.2f}s', x+12, 28)
                label(panel, f'{name} | wrist', x+12, 548)
                label(panel, 'Native MuJoCo servo | actual feedback', x+12, 1068, .55)
            comparison.write(panel)
            image = np.zeros((720, 1280, 3), np.uint8)
            image[:480, :640] = frames['004000', 'external']
            image[:480, 640:] = frames['004000', 'wrist']
            row = rows['004000'][index]
            label(image, f'004000 | t={(index+1)/30:.2f}s | external / wrist | simulated time, not realtime', 14, 505, .65)
            label(image, 'J1..J6 degrees:        1         2         3         4         5         6', 14, 538, .65)
            for y, title, key, color in [(570, 'VLA goal', 'action', (150, 200, 255)),
                                         (602, 'Servo ref', 'reference_position', (130, 245, 180)),
                                         (634, 'Actual', 'state', (245, 245, 245))]:
                angles = np.degrees(row[key][:6])
                label(image, f'{title:10s} ' + ' '.join(f'{v:8.1f}' for v in angles), 14, y, .65, color)
            label(image, f'Gripper goal / actual (motor rad): {row["action"][6]:.3f} / {row["state"][6]:.3f}', 14, 668, .65)
            label(image, f'Reference v <= {limit:g} rad/s | a <= {limit:g} rad/s^2 | total torque caps 18/7 Nm', 14, 701, .65)
            feedback.write(image)
    finally:
        comparison.close()
        feedback.close()
        for capture in captures.values():
            capture.release()
    print(json.dumps({'frames': next(iter(lengths)), 'fps': 30, 'videos': ['three_models_comparison.mp4', '004000_feedback.mp4']}))


if __name__ == '__main__':
    main()
