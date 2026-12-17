#!/usr/bin/env python3
"""Score visual odometry on the 2021-10-19 vineyard recording against its RTK track.

    eval_field2021.py --gps GPS.csv --out DIR name=relative_motion.csv [name=...]

Camera mounting (rotation, offset to the GPS point) and the camera-GPS clock offset are
fitted on the first pass (t < 285 s) and then fixed; everything is scored on the later
passes (300-1207 s). Simulated GNSS loss: from the RTK position and heading at the start of
the outage, visual odometry alone carries the pose; the error is the horizontal distance to
the RTK track at the end. Invalid motions repeat the last valid one (constant velocity).
"""
import argparse
import json
import pathlib

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

TRAIN, TEST = (5.0, 285.0), (300.0, 1207.0)
T0 = 1634666381100000095


def load_gps(path):
    g = np.loadtxt(path, delimiter=',')
    t = (g[:, 0] - T0) * 1e-9
    q = g[:, 4:8]
    return t, np.column_stack([-g[:, 2], g[:, 1], g[:, 3]]), np.unwrap(2 * np.arctan2(q[:, 2], q[:, 3]))


def load_vo(path):
    r = np.genfromtxt(path, delimiter=',', skip_header=1)
    raw = [s.split(',')[:2] for s in pathlib.Path(path).read_text().split()[1:]]
    ns = np.array([[int(v) for v in s] for s in raw])
    t = np.r_[ns[0, 0], ns[:, 1]]
    t = (t - T0) * 1e-9
    ok, rel = r[:, 2] == 1, np.tile(np.eye(4), (len(r), 1, 1))
    last, dt_last = np.eye(4), 1.0
    for i in range(len(r)):
        dt = t[i + 1] - t[i]
        if ok[i]:
            last = np.eye(4)
            last[:3, :3], last[:3, 3], dt_last = Rot.from_quat(r[i, 6:10]).as_matrix(), r[i, 3:6], dt
            rel[i] = last
        else:
            s = dt / dt_last
            rel[i, :3, :3] = Rot.from_rotvec(s * Rot.from_matrix(last[:3, :3]).as_rotvec()).as_matrix()
            rel[i, :3, 3] = s * last[:3, 3]
    pose = [np.eye(4)]
    for m in rel:
        pose.append(pose[-1] @ m)
    return t, np.array(pose), ok


class Field:
    """Vehicle frame: x forward, y left, z up at the GPS point. v = mounting parameters:
    rotation vector on top of the nominal forward-looking camera, camera position, clock."""

    def __init__(self, gps, vo):
        (self.tg, self.pg, self.yg), (self.tv, self.cam, self.ok) = gps, vo
        self.nominal = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
        k = np.diff(self.tg) > 0.15     # RTK missing: the robot stands, interpolation is close
        self.gaps = np.column_stack([self.tg[:-1][k], self.tg[1:][k]])

    def mount(self, v):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = Rot.from_rotvec(v[:3]).as_matrix() @ self.nominal, v[3:6]
        return m

    def ref(self, t):
        return (np.column_stack([np.interp(t, self.tg, self.pg[:, c]) for c in range(3)]), np.interp(t, self.tg, self.yg))

    def rel(self, v, i, j):
        """Motion of the vehicle from frame i to j, in the vehicle frame at i (camera only)."""
        m = self.mount(v)
        return m @ np.linalg.inv(self.cam[i]) @ self.cam[j] @ np.linalg.inv(m)

    def error(self, v, i, j, yaw0):
        """Predicted minus RTK, in the vehicle frame at i: dx, dy, dz, dyaw."""
        (p, y) = self.ref(self.tv[[i, j]] + v[6])
        d = Rot.from_euler('z', -(y[0] - yaw0)).apply(p[1] - p[0])
        a = self.rel(v, i, j)
        return np.r_[a[:3, 3] - d, np.angle(np.exp(1j * (np.arctan2(a[1, 0], a[0, 0]) - (y[1] - y[0]))))]


def fit(f, span, yaw0):
    i0, i1 = np.searchsorted(f.tv, span)
    seg = [(i, i + n) for n in (4, 12) for i in range(i0, i1 - n, 2) if f.ok[i:i + n].all()]
    w = np.array([1 / .05, 1 / .05, 1 / .05, 1 / .01])
    r = least_squares(lambda v: np.concatenate([np.concatenate([w * f.error(v, i, j, yaw0) for i, j in seg]), v[3:6] / 1.0, [v[6] / .3]]),
                      np.zeros(7), loss='soft_l1', f_scale=2.0)
    return r.x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gps', required=True); ap.add_argument('--out', required=True); ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gps = load_gps(a.gps)
    step = np.diff(gps[1], axis=0)
    fast = np.hypot(*step[:, :2].T) > 0.03
    yaw0 = float(np.median(np.angle(np.exp(1j * (gps[2][:-1] - np.arctan2(step[:, 1], step[:, 0])))[fast & (gps[0][:-1] < TRAIN[1])])))
    summary = {'heading_offset_deg': np.degrees(yaw0)}
    for name, path in (s.split('=') for s in a.runs):
        f = Field(gps, load_vo(path))
        v = fit(f, TRAIN, yaw0)
        res = {'valid': float(f.ok.mean()), 'mount_rotvec_deg': np.degrees(v[:3]).round(2).tolist(),
               'camera_from_gps_m': v[3:6].round(3).tolist(), 'clock_s': round(float(v[6]), 3), 'outages': {}}
        i0, i1 = np.searchsorted(f.tv, TEST)
        rows = []
        for T in (3, 5, 10, 20, 30, 60):
            e = []
            for i in range(i0, i1, 4):
                j = int(np.searchsorted(f.tv, f.tv[i] + T))
                if j >= i1:
                    break
                d = f.error(v, i, j, yaw0)
                p = f.ref(f.tv[[i, j]] + v[6])[0]
                e.append([T, f.tv[i], *d, np.hypot(*(p[1] - p[0])[:2]), f.ok[i:j].mean()])
            e = np.array(e); rows.append(e)
            h = np.hypot(e[:, 2], e[:, 3])
            res['outages'][T] = {'n': len(e), 'median_m': float(np.median(h)), 'p90_m': float(np.percentile(h, 90)), 'max_m': float(h.max()),
                                 'lateral_median_m': float(np.median(np.abs(e[:, 3]))), 'lateral_p90_m': float(np.percentile(np.abs(e[:, 3]), 90)),
                                 'yaw_median_deg': float(np.degrees(np.median(np.abs(e[:, 5])))), 'distance_m': float(np.median(e[:, 6]))}
            o = res['outages'][T]
            print(f"{name:12s} {T:3d} s: median {o['median_m']:.3f} p90 {o['p90_m']:.3f} max {o['max_m']:.2f} m | sideways median "
                  f"{o['lateral_median_m']:.3f} p90 {o['lateral_p90_m']:.3f} | heading {o['yaw_median_deg']:.2f} deg | drove {o['distance_m']:.1f} m (n {len(e)})")
        s = [np.linalg.norm(f.rel(v, i, i + 12)[:2, 3]) / np.hypot(*(np.diff(f.ref(f.tv[[i, i + 12]] + v[6])[0], axis=0)[0, :2]))
             for i in range(i0, i1 - 12, 6) if f.ok[i:i + 12].all() and np.hypot(*np.diff(f.ref(f.tv[[i, i + 12]])[0], axis=0)[0, :2]) > 2]
        res['scale_vs_gps'] = float(np.median(s)) if s else None
        print(name, {k: x for k, x in res.items() if k != 'outages'})
        np.savez(out / f'{name}.npz', errors=np.concatenate(rows), mount=v, yaw0=yaw0)
        summary[name] = res
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
