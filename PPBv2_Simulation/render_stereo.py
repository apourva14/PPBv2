#!/usr/bin/env python3
"""Render what the simulated navigation stereo camera sees during a logged drive.

Both cameras are rendered from the true poses logged by drive.py, at the same instant
(global shutter), as lossless colour PNGs <out>/cam{0,1}/<k>.png plus stamps.npy.
"""
import argparse
import pathlib
import sys
import time

from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("--world", required=True); ap.add_argument("--robot", required=True)
ap.add_argument("--log", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--subframes", type=int, default=4)
ap.add_argument("--max-frames", type=int)
ap.add_argument("--start", type=int, default=0, help="resume at this pair; earlier ones must exist in --out")
a = ap.parse_args()
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sensors as S

app = SimulationApp({"headless": True, "width": S.CAM_W, "height": S.CAM_H, "renderer": "RaytracedLighting", "anti_aliasing": 4})
import numpy as np
import omni.usd
from PIL import Image
from pxr import Gf, Usd, UsdGeom

z = np.load(a.log)
F, names = z["full"], [str(n) for n in z["names"]]
step = round(1 / (S.CAM_HZ * float(np.median(np.diff(F[:, 0])))))
rows = np.arange(0, len(F), step)[: a.max_frames]
omni.usd.get_context().open_stage(a.world)
app.update()
stage = omni.usd.get_context().get_stage()
stage.SetEditTarget(stage.GetSessionLayer())
UsdGeom.Xform.Define(stage, "/World/ppbv2").GetPrim().GetReferences().AddReference(a.robot)
ops = {n: UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/ppbv2/{n}")).GetOrderedXformOps() for n in names}
from nav_camera import StereoCamera
camera = StereoCamera(stage, a.subframes)
for i in (0, 1):
    (pathlib.Path(a.out) / f"cam{i}").mkdir(parents=True, exist_ok=True)


def place(r):
    for k, n in enumerate(names):
        v = F[r, 1 + 7 * k: 8 + 7 * k]
        ops[n][0].Set(Gf.Vec3d(*v[:3])); ops[n][1].Set(Gf.Quatd(v[6], v[3], v[4], v[5]))


place(rows[a.start])
camera.warm_up(F[rows[a.start], 1:8])
t0 = time.time()
for k, r in list(enumerate(rows))[a.start:]:
    place(r)
    for i, im in enumerate(camera.shoot(F[r, 1:8])):
        Image.fromarray(im).save(pathlib.Path(a.out) / f"cam{i}" / f"{k:05d}.png", compress_level=1)
    if k % 100 == 99:
        print(f"STEREO {k + 1}/{len(rows)} {(time.time() - t0) / (k + 1 - a.start):.2f} s/pair", flush=True)
np.save(pathlib.Path(a.out) / "stamps.npy", F[rows, 0])
print("RENDERED", len(rows), flush=True)
app.close()
