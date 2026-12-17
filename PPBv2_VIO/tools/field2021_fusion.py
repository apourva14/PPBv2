#!/usr/bin/env python3
"""GTSAM fusion of visual odometry and RTK positions on the 2021-10-19 vineyard recording.

Two steps, because the two Python environments differ:
    prepare (SciPy):  field2021_fusion.py prepare --gps GPS.csv --eval eval --name sift --vo relative_motion.csv
    fuse (GTSAM):     field2021_fusion.py fuse --eval eval --name sift

One pose per image pair, at the GPS point. Factors: camera motion between poses, RTK position
(no recorded heading: it is off by up to 6 deg and changes between rows, so heading comes from
the motion), a loose level-ground prior. Estimates are causal: pose k uses data up to k only.
  holdover  RTK always on; from every 4th pose the camera alone carries on for 3-60 s
  outages   RTK off for --off s, on for --on s, repeating: error over time and the jump when RTK returns
The recording has neither raw IMU nor wheel odometry, so both are missing here.
"""
import argparse
import json
import pathlib

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('step', choices=('prepare', 'fuse')); ap.add_argument('--eval', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--gps'); ap.add_argument('--vo')
ap.add_argument('--off', type=float, default=60); ap.add_argument('--on', type=float, default=30)
a = ap.parse_args()
d = pathlib.Path(a.eval)

if a.step == 'prepare':
    import eval_field2021 as ev
    f = ev.Field(ev.load_gps(a.gps), ev.load_vo(a.vo))
    z = np.load(d / f'{a.name}.npz')
    t = f.tv + z['mount'][6]
    p, y = f.ref(t)
    rtk = np.array([not ((f.gaps[:, 0] < x) & (x < f.gaps[:, 1])).any() for x in t]) & (t > 0) & (t < f.tg[-1])
    np.savez(d / f'{a.name}_in.npz', t=t, rel=np.array([f.rel(z['mount'], i, i + 1) for i in range(len(t) - 1)]),
             ok=f.ok, p=p, rtk=rtk, yaw=y - z['yaw0'])
    raise SystemExit

import gtsam  # noqa: E402
from gtsam.symbol_shorthand import X  # noqa: E402

z = np.load(d / f'{a.name}_in.npz')
t, rel, ok, p, rtk, yaw = (z[k] for k in ('t', 'rel', 'ok', 'p', 'rtk', 'yaw'))
origin = p[0].copy(); p = p - origin
sig = gtsam.noiseModel.Diagonal.Sigmas
huber = lambda n: gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345), n)  # noqa: E731
good = huber(sig(np.r_[np.radians([.3, .3, .2]), .02, .02, .02]))
lost = sig(np.r_[np.radians([5, 5, 5]), .15, .1, .05])    # motion not seen: repeat the last one, loosely
gps_noise = huber(sig(np.array([.02, .02, .04])))
level = sig(np.array([np.radians(3), np.radians(3)]))
up = gtsam.Unit3(np.array([0, 0, 1.0]))


def run(use):
    """Causal poses (N, 4, 4), using RTK at pose k where use[k]."""
    isam, out = gtsam.ISAM2(), []
    pose = gtsam.Pose3(gtsam.Rot3.Yaw(float(yaw[0])), p[0])
    for k in range(len(t)):
        g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
        if k == 0:
            g.add(gtsam.PriorFactorPose3(X(0), pose, sig(np.r_[np.radians([3, 3, 10]), .02, .02, .04])))
        else:
            m = gtsam.Pose3(rel[k - 1])
            g.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), m, good if ok[k - 1] else lost))
            pose = pose.compose(m)
        g.add(gtsam.Pose3AttitudeFactor(X(k), up, level, up))
        if use[k]:
            g.add(gtsam.GPSFactor(X(k), p[k], gps_noise))
        v.insert(X(k), pose)
        isam.update(g, v)
        pose = isam.calculateEstimatePose3(X(k))
        out.append(pose.matrix())
    return np.array(out)


TEST = (t >= 300) & (t <= 1207)
full = run(rtk)
res, rows = {'holdover': {}}, []
idx = np.flatnonzero(TEST)
for T in (3, 5, 10, 20, 30, 60):
    e = []
    for i in idx[::4]:
        j = int(np.searchsorted(t, t[i] + T))
        if j > idx[-1]:
            break
        m = full[i]
        for q in range(i, j):
            m = m @ rel[q]
        dd = m[:3, 3] - p[j]; h = np.arctan2(full[i][1, 0], full[i][0, 0])
        e.append([T, t[i], np.hypot(dd[0], dd[1]), -np.sin(h) * dd[0] + np.cos(h) * dd[1], np.hypot(*(p[j] - p[i])[:2])])
    e = np.array(e); rows.append(e)
    res['holdover'][T] = {'n': len(e), 'median_m': np.median(e[:, 2]), 'p90_m': np.percentile(e[:, 2], 90), 'max_m': e[:, 2].max(),
                          'lateral_median_m': np.median(abs(e[:, 3])), 'lateral_p90_m': np.percentile(abs(e[:, 3]), 90), 'distance_m': np.median(e[:, 4])}
    print(a.name, T, {k: round(float(x), 3) for k, x in res['holdover'][T].items()})
phase = (t - 300) % (a.off + a.on)
cut = TEST & (phase >= a.on)
est = run(rtk & ~cut)
err = np.hypot(*(est[:, :2, 3] - p[:, :2]).T)
corr = np.r_[0, [np.linalg.norm((est[k - 1] @ rel[k - 1])[:2, 3] - est[k][:2, 3]) for k in range(1, len(t))]]
ends = [k for k in range(1, len(t)) if cut[k - 1] and not cut[k]]
res['outages'] = {'off_s': a.off, 'on_s': a.on, 'count': len(ends), 'end_error_m': [float(err[k - 1]) for k in ends],
                  'jump_on_return_m': [float(corr[k:k + 3].max()) for k in ends], 'rms_on_m': float(np.sqrt(np.mean(err[TEST & ~cut & rtk] ** 2)))}
print(a.name, 'outages', {k: (np.round(x, 2).tolist() if isinstance(x, list) else round(x, 3)) for k, x in res['outages'].items()})
np.savez(d / f'{a.name}_fused.npz', t=t, est=est[:, :3, 3], p=p, cut=cut, err=err, holdover=np.concatenate(rows), rtk=rtk, ok=np.r_[ok, True])
(d / f'{a.name}_fused.json').write_text(json.dumps(res, indent=1, default=float))
