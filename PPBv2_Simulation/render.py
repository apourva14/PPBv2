#!/usr/bin/env python3
"""Film a drive logged by drive.py with the RTX renderer.

Physics is not run again: the robot's body and wheel poses are replayed from
the log frame by frame, so every camera sees the same drive.
"""
import argparse
import json
import pathlib
import time

from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("--world", required=True)
ap.add_argument("--robot", required=True)
ap.add_argument("--log", required=True, help=".npz written by drive.py")
ap.add_argument("--shots", required=True, help='JSON list of [camera, start_s, end_s]')
ap.add_argument("--out", required=True, help="directory for numbered JPEG frames")
ap.add_argument("--size", default="1920x1080")
ap.add_argument("--every", type=int, default=1, help="keep one log frame in N")
ap.add_argument("--subframes", type=int, default=4)
a = ap.parse_args()
W, H = map(int, a.size.split("x"))
app = SimulationApp({"headless": True, "width": W, "height": H, "renderer": "RaytracedLighting", "anti_aliasing": 3})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Usd, UsdGeom
from scipy.ndimage import gaussian_filter1d

z = np.load(a.log)
L, names = z["log"], [str(n) for n in z["names"]]
omni.usd.get_context().open_stage(a.world)
app.update()
stage = omni.usd.get_context().get_stage()
stage.SetEditTarget(stage.GetSessionLayer())
rob = UsdGeom.Xform.Define(stage, "/World/ppbv2")
rob.GetPrim().GetReferences().AddReference(a.robot)
ops = {}
for n in names:
    x = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/ppbv2/{n}"))
    ops[n] = x.GetOrderedXformOps()     # translate, orient (from build_robot.py)

t = L[:, 0]
pos = gaussian_filter1d(L[:, 1:4], 6, axis=0)
yaw = np.unwrap(np.arctan2(2 * (L[:, 7] * L[:, 6] + L[:, 4] * L[:, 5]), 1 - 2 * (L[:, 5] ** 2 + L[:, 6] ** 2)))
slow_yaw = gaussian_filter1d(yaw, 24)   # camera swings later and softer than the robot
base_yaw = gaussian_filter1d(yaw, 2)


def at(i, f, l, u, y):
    c, s = np.cos(y), np.sin(y)
    return np.array([pos[i, 0] + c * f - s * l, pos[i, 1] + s * f + c * l, u])


def view(kind, i, i0, i1):
    """Eye, target, focal length (mm, 20.955 mm aperture)."""
    u = (i - i0) / max(i1 - i0, 1)
    y = slow_yaw[i]
    if kind == "chase":
        return at(i, -4.4, 0.0, 2.35, y), at(i, 1.6, 0, 0.85, y), 17
    if kind == "front":
        return at(i, 4.2, 0.75, 1.25, y), at(i, 0, 0, 0.95, y), 19
    if kind == "low":
        return at(i, 2.6, -1.15, 0.45, y), at(i, 0, 0, 0.80, y), 15
    if kind == "onboard":
        return at(i, 0.62, 0.0, 1.55, base_yaw[i]), at(i, 5.0, 0, 1.05, base_yaw[i]), 15
    if kind == "stereo":                # what the left imaging unit looks at
        return at(i, 0.0, 0.58, 1.27, base_yaw[i]), at(i, 0, 3, 1.27, base_yaw[i]), 15
    if kind == "crane":                 # fixed, rising slowly, watching the turn
        m = pos[i0:i1].mean(axis=0)
        out = np.sign(m[0])
        return np.array([m[0] + out * 5.0, m[1] - 1.0, 4.2 + 1.2 * u]), np.array([*(0.5 * m[:2] + 0.5 * pos[i, :2]), 0.6]), 17
    if kind == "aerial":
        m = pos[i0:i1].mean(axis=0)
        return np.array([pos[i, 0] - 9.0 * np.cos(y), m[1] - 4.0, 8.5]), np.array([pos[i, 0] + 2.0 * np.cos(y), m[1], 0.3]), 20
    raise ValueError(kind)


cam = UsdGeom.Camera.Define(stage, "/World/film_cam")
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2000))
cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955 * H / W)
cam_op = UsdGeom.Xformable(cam).AddTransformOp()
rp = rep.create.render_product("/World/film_cam", (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach([rp])


def place(i, kind, i0, i1):
    for k, n in enumerate(names):
        v = L[i, 1 + 7 * k: 8 + 7 * k]
        ops[n][0].Set(Gf.Vec3d(*v[:3]))
        ops[n][1].Set(Gf.Quatd(v[6], v[3], v[4], v[5]))
    eye, tgt, f = view(kind, i, i0, i1)
    cam.GetFocalLengthAttr().Set(float(f))
    cam_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse())


def draw(n):
    """Redraw the same pose with n subframes. Plain app.update() loops give stale or empty frames."""
    rep.orchestrator.step(rt_subframes=n, delta_time=0.0)


out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
shots, index, k, t0 = json.loads(a.shots), [], 0, time.time()
place(0, shots[0][0], 0, 1)
draw(60)
for kind, s0, s1 in shots:
    i0, i1 = np.searchsorted(t, [s0, s1])
    i1 = min(i1, len(t) - 1)
    place(i0, kind, i0, i1)
    draw(24)                            # settle after a cut
    for i in range(i0, i1, a.every):
        place(i, kind, i0, i1)
        draw(a.subframes)
        Image.fromarray(np.asarray(rgb.get_data())[..., :3]).save(out / f"{k:05d}.jpg", quality=95, subsampling=0)
        index.append([k, int(i), kind])
        k += 1
        if k % 100 == 0:
            print(f"FRAME {k} {kind} t={t[i]:.1f} {(time.time() - t0) / k:.2f} s/frame", flush=True)
(out / "index.json").write_text(json.dumps(index))
print("RENDERED", k, flush=True)
app.close()
