"""Synthetic forward-camera scene with known answers. Run: python test_pedestrian.py"""
import json, os
import cv2
import numpy as np
import pipeline
from config import Config
from pedestrian import remove_riders

W, H, FPS = 960, 540, 20
cfg = Config(rear_camera=False, cam_height=1.3, horizon_ratio=0.45)
f = W / 2                                   # 90 degree field of view


def box(X, Z, height, width, cls):
    cx, bottom = W / 2 + f * X / Z, H * cfg.horizon_ratio + f * cfg.cam_height / Z
    w, h = f * width / Z, f * height / Z
    return [cx - w / 2, bottom - h, cx + w / 2, bottom, cls]


os.makedirs("outputs_ped", exist_ok=True)
video = cv2.VideoWriter("outputs_ped/scene.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
frames = {}
for i in range(100):
    t = i / FPS
    boxes = [box(-5 + 1.2 * t, 28 - 5 * t, 1.7, 0.6, "person"),   # crosses our path
             box(6.0, 36 - 5 * t, 1.7, 0.6, "person")]            # waits on the pavement
    frames[str(i)] = boxes
    img = np.full((H, W, 3), 70, np.uint8)
    img[:int(H * cfg.horizon_ratio)] = (200, 170, 140)
    for x1, y1, x2, y2, _ in boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (30, 30, 30), -1)
    video.write(img)
video.release()
json.dump({"frames": frames}, open("outputs_ped/gt.json", "w"))

s = pipeline.run("outputs_ped/scene.mp4", "outputs_ped", cfg, "sim", gt="outputs_ped/gt.json")
found = [e for e in s["events"] if e["ctype"] == "PEDESTRIAN"]
for e in found:
    print(f"warning at t={e['t']:.1f}s, distance {e['Z']:.1f} m, time to reach {e['ttc']:.1f}s")
assert len(found) == 1, f"expected exactly 1 pedestrian conflict, got {len(found)}"

bike = (100, 200, 160, 300, 0.9, "motorcycle")
rider = (105, 150, 155, 270, 0.9, "person")
walker = (400, 150, 440, 300, 0.9, "person")
assert remove_riders([bike, rider, walker]) == [bike, walker]
print("PASS: crosser flagged, waiting pedestrian ignored, rider removed")
