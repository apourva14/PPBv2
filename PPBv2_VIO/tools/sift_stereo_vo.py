#!/usr/bin/env python3
"""Frame-to-frame stereo odometry (SIFT + PnP) for sparse image pairs such as field2021.

    sift_stereo_vo.py --images raw/zedB --fb F_TIMES_B --fx FX --out relative_motion.csv

A baseline without map, motion model or temporal smoothing: every pair of consecutive stereo
images is matched on its own, so it does not mind 0.3 m between images, but it drifts more
than a tracker that keeps a map. Same output as field2021_vo.py (left camera, optical frame).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import pathlib

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--images', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--fb', type=float, required=True); ap.add_argument('--fx', type=float, required=True)
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
d = pathlib.Path(a.images)
L, R = (sorted((d / s).glob('*.png'), key=lambda p: int(p.stem)) for s in ('RGB_imgL', 'RGB_imgR'))
stamp = [min(int(x.stem), int(y.stem)) for x, y in zip(L, R)]


def match(da, db, ratio):
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    return [x for x, y in (p for p in m if len(p) == 2) if x.distance < ratio * y.distance]


def stereo(i):
    """Left keypoints with their right-image column, and descriptors."""
    sift = cv2.SIFT_create(6000, contrastThreshold=0.02)
    gl, gr = cv2.imread(str(L[i]), 0), cv2.imread(str(R[i]), 0)
    (kl, dl), (kr, dr) = sift.detectAndCompute(gl, None), sift.detectAndCompute(gr, None)
    m = match(dl, dr, 0.8)
    p = np.array([[*kl[x.queryIdx].pt, *kr[x.trainIdx].pt] for x in m])
    ok = (np.abs(p[:, 1] - p[:, 3]) < 1.5) & (p[:, 0] - p[:, 2] > 1.5)
    return p[ok][:, :3], dl[[x.queryIdx for x in m]][ok], gl.shape


def motion(i):
    """Pose of left camera i + 1 in left camera i."""
    cv2.setNumThreads(1)
    (pa, da, (h, w)), (pb, db, _) = stereo(i), stereo(i + 1)
    k = np.array([[a.fx, 0, (w - 1) / 2], [0, a.fx, (h - 1) / 2], [0, 0, 1.0]])
    z = a.fb / (pa[:, 0] - pa[:, 2])
    x = np.column_stack([(pa[:, 0] - k[0, 2]) * z / a.fx, (pa[:, 1] - k[1, 2]) * z / a.fx, z])
    m = match(da, db, 0.8)
    if len(m) < 12:
        return i, False, np.zeros(3), np.array([0, 0, 0, 1.0]), 0
    x, uv = x[[q.queryIdx for q in m]], pb[[q.trainIdx for q in m]]
    ok, r, t, inl = cv2.solvePnPRansac(x, uv[:, :2], k, None, iterationsCount=1000, reprojectionError=2.0, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 12:
        return i, False, np.zeros(3), np.array([0, 0, 0, 1.0]), 0
    x, uv = x[inl[:, 0]], uv[inl[:, 0]]

    def res(v):                         # reprojection in both images of the second pair
        c = Rotation.from_rotvec(v[:3]).apply(x) + v[3:]
        u = a.fx * c[:, 0] / c[:, 2] + k[0, 2]
        return np.concatenate([u - uv[:, 0], a.fx * c[:, 1] / c[:, 2] + k[1, 2] - uv[:, 1], u - a.fb / c[:, 2] - uv[:, 2]])
    v = least_squares(res, np.r_[r[:, 0], t[:, 0]], loss='huber', f_scale=1.0).x
    rot = Rotation.from_rotvec(v[:3]).inv()
    return i, len(inl) >= 20, -rot.apply(v[3:]), rot.as_quat(), len(inl)


if __name__ == '__main__':
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(motion, range(len(L) - 1), chunksize=8))
    with open(a.out, 'w') as f:
        f.write('t0_ns,t1_ns,valid,x,y,z,qx,qy,qz,qw,inliers\n')
        for i, ok, t, q, n in rows:
            f.write(f'{stamp[i]},{stamp[i + 1]},{int(ok)},' + ','.join(f'{v:.9g}' for v in (*t, *q)) + f',{n}\n')
    n = np.array([r[4] for r in rows])
    print(f'{sum(r[1] for r in rows)}/{len(rows)} motions valid, inliers median {np.median(n):.0f}, 5% {np.percentile(n, 5):.0f}')
