#!/usr/bin/env python3
"""Live localisation for the simulated robot: ORB-SLAM3 + GTSAM, one message at a time.

Started by drive.py --pose fusion in the fusion venv. It runs the bench's own code: the
ORB-SLAM3 runner (orbslam3_serial, fed through a pipe) and tools/gtsam_fusion.FusionGraph,
with a fusion profile of src/ppb_vio/config/fusion/. Keyframes, factors and noise are
those of the offline bench; between keyframes the pose is carried forward with the IMU.
GNSS is added to a keyframe once a fix on each side of it has arrived.

stdin: length-prefixed JSON records, a pair record followed by the pixels. stdout: one
JSON line per "query" record: {"pose": [x, y, yaw, z]} of base_link in the map, or null.
"""
import argparse
import json
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--vio", required=True); ap.add_argument("--calibration", required=True, help="a sim dataset folder")
ap.add_argument("--fusion-profile", required=True); ap.add_argument("--orb-profile")
ap.add_argument("--run-dir", required=True); ap.add_argument("--no-camera", action="store_true")
a = ap.parse_args()
sys.path[:0] = [f"{a.vio}/tools", f"{a.vio}/src/ppb_vio"]
from gtsam_fusion import FusionGraph
from ppb_vio_tools import fusion_inputs as fi
from ppb_vio_tools.euroc import _read_sensor_yaml

run, cal = pathlib.Path(a.run_dir), pathlib.Path(a.calibration)
run.mkdir(parents=True, exist_ok=True)
profile = yaml.safe_load(pathlib.Path(a.fusion_profile).read_text())
g_cfg = profile["gnss"]
k = _read_sensor_yaml(cal / "openvins" / "kalibr_imu_chain.yaml")["imu0"]
noise = {"acc_n": k["accelerometer_noise_density"], "gyr_n": k["gyroscope_noise_density"],
         "acc_w": k["accelerometer_random_walk"], "gyr_w": k["gyroscope_random_walk"]}
noise.update(profile["imu"].get("noise_override") or {})
t_bi = fi.base_from_imu(cal / "platform.yaml")
t_ib = fi.inverse(t_bi)
lever_b = np.array(yaml.safe_load((cal / "dataset.yaml").read_text())["gnss"]["point_in_base"])
graph = FusionGraph(profile, noise, t_bi, lever_b)

orb = None
if not a.no_camera:
    cfg = subprocess.run([os.environ["VIO_TOOLS_PYTHON"], "-I", f"{a.vio}/tools/orbslam3_config.py", "--profile", a.orb_profile,
                          "--calibration-dir", str(cal / "openvins"), "--platform", str(cal / "platform.yaml"),
                          "--run-dir", str(run)], check=True, capture_output=True, text=True).stdout.strip()
    ws = os.environ["ORBSLAM3_WS"]
    cmd = (f"set +u; source {a.vio}/scripts/vio_env.sh orbslam3; exec {ws}/install/ppb_vio_orbslam3/lib/ppb_vio_orbslam3/"
           f"orbslam3_serial {cfg} {ws}/src/ORB_SLAM3/Vocabulary/ORBvoc.txt - {run}/estimator")
    orb = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(run / "orb.err", "wb"))
    log = open(run / "orb.log", "w")


def orb_line():
    s = orb.stdout.readline().decode()
    if not s:
        raise RuntimeError(f"ORB-SLAM3 stopped (exit {orb.wait()}); see {run}/orb.err")
    log.write(s)
    return s


if orb:
    while orb_line() != "READY\n":
        pass

imu = []                                # (t, acc, gyr)
wheel, fixes = [], []                   # (t, x, y, yaw) and (t, x, y, z, yaw)
kf_t, last_gnss, waiting, started, states = None, -np.inf, None, False, []


def imu_data(since):
    rows = [r for r in imu[-4000:] if r[0] >= since]
    return fi.ImuData(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))


def wheel_data():
    w = np.array(wheel[-60:])
    return fi.WheelData(w[:, 0], w[:, 1:3], np.unwrap(w[:, 3]))


def gnss_at(t):
    """Fix interpolated to time t when two fixes at most 0.25 s apart bracket it."""
    f = np.array(fixes[-30:])
    if len(f) < 2:
        return None
    f[:, 0] -= g_cfg.get("delay_s", 0.0)
    z = fi.interpolate_positions(f[:, 0], f[:, 1:4], t, 0.25)[0]
    return (z, float(np.interp(t, f[:, 0], np.unwrap(f[:, 4])))) if np.isfinite(z).all() else None


def keyframe(t0, t1, visual):
    """Add the motion t0 -> t1; on the first call also start the graph at t0."""
    global kf_t, last_gnss, started
    if not started:
        z = fixes[0]
        r_wi, _ = fi.initial_attitude(imu_data(t0 - 1), t0, profile["initial"]["attitude_window_s"])
        r_wi = fi.rot_z(z[4] - fi.heading_of_base(r_wi, t_bi)) @ r_wi
        graph.start(r_wi, np.array(z[1:4]) - r_wi @ graph.lever_i, fi.wheel_speed(wheel_data(), t0),
                    2 * graph.heading_sigma, g_cfg["sigma_h_m"])
        started = True
    elif t0 - last_gnss >= 1.0 / g_cfg["rate_hz"] - 1e-6:
        fix = gnss_at(t0)
        if fix:
            graph.add_gnss(*fix)
            last_gnss = t0
    graph.add_motion(fi.imu_segments(imu_data(t0 - 0.1), t0, t1), visual, fi.wheel_delta(wheel_data(), t0, t1))
    graph.solve()
    kf_t = t1


def drain_pair():
    """Wait until ORB-SLAM3 has finished the outstanding pair; handle its motion."""
    global waiting
    while True:
        s = orb_line().split()
        if s[:1] == ["REL"]:
            v = s[1].split(",")
            pose = fi.transform(fi.quat_to_rot([float(x) for x in v[6:10]]), [float(x) for x in v[3:6]])
            ok = v[2] == "1" and profile["visual"]["use"]
            motions.append((int(v[0]) * 1e-9, int(v[1]) * 1e-9, (pose, np.zeros((6, 6))) if ok else None))
        elif s[:1] == ["PAIR"]:
            waiting = None
            return


motions = []
stdin, out = sys.stdin.buffer, sys.stdout
while True:
    head = stdin.read(4)
    if len(head) < 4:
        break
    m = json.loads(stdin.read(struct.unpack("<I", head)[0]))
    kind = m["type"]
    if kind == "imu":
        t = m["ns"] * 1e-9
        imu.append((t, m["acc"], m["gyr"]))
        if orb:
            orb.stdin.write(b"I" + struct.pack("<q6d", m["ns"], *m["acc"], *m["gyr"])); orb.stdin.flush()
            if waiting is not None and m["ns"] > waiting:
                drain_pair()
    elif kind == "wheel":
        wheel.append(tuple(m["v"]))
    elif kind == "gnss":
        fixes.append(tuple(m["v"]))
    elif kind == "pair":
        orb.stdin.write(b"S" + struct.pack("<qii", m["ns"], m["w"], m["h"]) + stdin.read(2 * m["w"] * m["h"])); orb.stdin.flush()
        waiting = m["ns"]
    elif kind == "tick":                # keyframe times without a camera
        motions.append((m["from_ns"] * 1e-9, m["to_ns"] * 1e-9, None))
    elif kind == "query":
        # Motions are used once the wheels and the IMU have caught up with them.
        while motions and fixes and imu and imu[-1][0] >= motions[0][1] and wheel and wheel[-1][0] > motions[0][1]:
            keyframe(*motions.pop(0))
        pose = None
        if started:
            p, _ = graph.predict(fi.imu_segments(imu_data(kf_t - 0.1), kf_t, m["ns"] * 1e-9)) if m["ns"] * 1e-9 > kf_t else (graph.pose, None)
            b = p.matrix() @ t_ib
            pose = [float(b[0, 3]), float(b[1, 3]), float(np.arctan2(b[1, 0], b[0, 0])), float(b[2, 3])]
            states.append([m["ns"] * 1e-9, *pose])
        out.write(json.dumps({"pose": pose}) + "\n"); out.flush()
if orb:
    orb.stdin.close()
    for _ in orb.stdout:
        pass
    orb.wait()
np.save(run / "live_pose.npy", np.array(states))
(run / "live_summary.json").write_text(json.dumps({"keyframes": graph.k + 1, "factors": graph.counts}))
