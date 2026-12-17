#!/usr/bin/env python3
"""Caption rendered frames from the drive log and encode them (needs ffmpeg, Pillow, NumPy).

  compose.py out.mp4 "Title" frames_dir drive.npz [--pick start-end,start-end] [--size 1920x1080]

--pick keeps only those seconds of the drive, e.g. to cut a short version.
"""
import argparse
import json
import pathlib
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEWS = {"chase": "Chase camera", "front": "Front camera", "low": "Low front camera", "onboard": "On-robot view, forward",
         "stereo": "View from the left imaging unit", "crane": "Headland turn", "aerial": "Aerial"}
BOLD, REGULAR = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("title"); ap.add_argument("frames"); ap.add_argument("log")
ap.add_argument("--pick"); ap.add_argument("--size", default="1920x1080"); ap.add_argument("--crf", default="20")
a = ap.parse_args()
W, H = map(int, a.size.split("x"))
z = np.load(a.log)
L, E = z["log"], z["estimates"]
t = L[:, 0]
meta = json.loads(pathlib.Path(a.log).with_suffix(".json").read_text())
off = meta.get("gnss_off") or []
# Distance between the pose the robot steers on and the simulator's true pose.
err = np.hypot(np.interp(t, E[:, 0], E[:, 1]) - L[:, 1], np.interp(t, E[:, 0], E[:, 2]) - L[:, 2]) if len(E) else None
speed = np.convolve(np.hypot(np.gradient(L[:, 1], t), np.gradient(L[:, 2], t)), np.ones(9) / 9, "same")
pick = [tuple(map(float, p.split("-"))) for p in a.pick.split(",")] if a.pick else [(0, 1e9)]
index = [r for r in json.loads((pathlib.Path(a.frames) / "index.json").read_text()) if any(s <= t[r[1]] < e for s, e in pick)]
u = H / 1080
big, small = ImageFont.truetype(BOLD, round(34 * u)), ImageFont.truetype(REGULAR, round(26 * u))
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                       "-c:v", "libx264", "-preset", "slow", "-crf", a.crf, "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
                      stdin=subprocess.PIPE)
for k, i, kind in index:
    im = Image.open(pathlib.Path(a.frames) / f"{k:05d}.jpg").convert("RGB").resize((W, H), Image.LANCZOS)
    d = ImageDraw.Draw(im, "RGBA")
    state = {0: "Turning to next row", 1: "Following the row line", 2: "Route finished"}[int(L[i, -1])]
    if int(L[i, -1]) == 1 and abs(L[i, 2] - L[0, 2]) > .3 and abs(np.cos(np.arctan2(2 * (L[i, 7] * L[i, 6] + L[i, 4] * L[i, 5]), 1 - 2 * (L[i, 5] ** 2 + L[i, 6] ** 2)))) < .7:
        state = "Crossing the headland"
    lines = [(a.title, big), (VIEWS[kind], small), (f"{state}   {speed[i]:.1f} m/s   {abs(L[i, -3]) * 100:.0f} cm off line", small)]
    lost = any(p <= t[i] < q for p, q in off)
    if meta.get("pose_source") == "fusion":
        lines.append((("GNSS lost: cameras + IMU + wheels" if lost else "GNSS + cameras + IMU + wheels")
                      + f"   position error {err[i] * 100:.0f} cm", small))
    elif off:
        lines.append(("GNSS lost: robot stops" if lost else "GNSS only", small))
    w = max(d.textlength(s, font=f) for s, f in lines)
    h = 140 + 36 * (len(lines) - 3)
    x, y = round(36 * u), H - round((h + 36) * u)
    d.rounded_rectangle((x, y, x + w + 44 * u, y + h * u), radius=10 * u, fill=(0, 0, 0, 150))
    for (s, f), dy in zip(lines, (14, 60, 96, 132)):
        d.text((x + 22 * u, y + dy * u), s, font=f, fill=(255, 190, 90, 255) if s.startswith("GNSS lost") else (255, 255, 255, 255))
    ff.stdin.write(im.tobytes())
ff.stdin.close()
assert ff.wait() == 0
print(a.out, len(index), "frames", round(len(index) / 30, 1), "s")
