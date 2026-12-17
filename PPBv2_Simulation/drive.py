#!/usr/bin/env python3
"""Drive the robot through a world with PhysX and log the result (no rendering).

The steering is PPBv2's own code: the pid_line tracker and the in-place turn
controller from amiga_navigation, with config/waypoint_follower_params.yaml,
run at the configured 10 Hz in the same order as waypoint_follower.py. ROS is
not involved. The pose they steer on is --pose:
  truth  the simulator's true pose
  gnss   the simulated dual-antenna receiver, read through PPBv2's own um982_protocol
         parser and driver checks (what the robot drives on today)
  fusion the live estimate of estimator.py: ORB-SLAM3 on the rendered stereo camera, IMU,
         wheels and GNSS in the GTSAM graph (--no-camera: the same without ORB-SLAM3)
--gnss-off "30-90,120-180" makes the receiver lose its RTK fix in those seconds.
Simulated GNSS is logged in every case, with the state of every physics step, from which
make_dataset.py builds the IMU, wheel and camera data.
"""
import argparse
import dataclasses
import json
import pathlib
import sys

from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("--world", required=True, help="scene.usd of the world (never written to)")
ap.add_argument("--robot", required=True)
ap.add_argument("--nav", required=True, help="PPBv2_Navigation/src/amiga_navigation")
ap.add_argument("--route", required=True, help="JSON list of [x, y]; the robot starts at the first")
ap.add_argument("--out", required=True)
ap.add_argument("--track-scale", type=float, default=1.92,
                help="effective / geometric track; above 1 makes up for skid-steer slip in turns")
ap.add_argument("--pose", choices=("truth", "gnss", "fusion"), default="truth")
ap.add_argument("--gnss-off", default="")
ap.add_argument("--no-camera", action="store_true")
ap.add_argument("--estimator", help="fusion: command line that starts estimator.py")
ap.add_argument("--seed", type=int, default=1, help="sensor noise")
ap.add_argument("--max-time", type=float, default=300.0)
a = ap.parse_args()
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sensors
camera_on = a.pose == "fusion" and not a.no_camera
app = SimulationApp({"headless": True, "width": sensors.CAM_W, "height": sensors.CAM_H,
                     "renderer": "RaytracedLighting", "anti_aliasing": 4} if camera_on else {"headless": True})

import numpy as np
import omni.physx
import omni.usd
import yaml
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdUtils

sys.path.insert(0, a.nav)
from amiga_navigation.utils.alignment_turn_controller import TurnConfig, compute_turn_command
from amiga_navigation.utils.pid_line_controller import LineTrackingConfig, LineTrackingController
from amiga_navigation.utils.tracking_geometry import compute_segment_metrics, is_goal_reached

from amiga_navigation import um982_protocol

R, TRACK = sensors.WHEEL_RADIUS, sensors.TRACK
HZ, LOG_EVERY = 240, 8                 # physics rate; film log at 30 Hz
ACC_V, ACC_W = 0.8, 1.5                # assumed base acceleration limits, m/s^2 and rad/s^2
NAMES = ["base_link", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]

P = yaml.safe_load(open(f"{a.nav}/config/waypoint_follower_params.yaml"))["/waypoint_follower"]["ros__parameters"]
assert P["controller_type"] == "pid_line"
tracker = LineTrackingController(LineTrackingConfig(**{f.name: P[f.name] for f in dataclasses.fields(LineTrackingConfig)}))
turn = TurnConfig(P["alignment_threshold"], P["turn_gain"], P["turn_min_speed"], P["turn_max_speed"],
                  P["turn_enable_slowdown_near_target"], P["turn_slowdown_angle"], P["turn_near_target_min_speed_ratio"])
gnss = sensors.Gnss(um982_protocol, yaml.safe_load(open(f"{a.nav}/config/bringup.yaml"))["um982_driver"]["ros__parameters"], a.seed)
GNSS_EVERY, GNSS_DELAY = round(HZ / sensors.GNSS_HZ), round(sensors.GNSS_DELAY_S * HZ)
off = [tuple(map(float, w.split("-"))) for w in a.gnss_off.split(",") if w]
CONTROL_EVERY = round(HZ / P["control_frequency"])

route = [list(map(float, p)) for p in json.loads(a.route)]
omni.usd.get_context().open_stage(a.world)
app.update()
stage = omni.usd.get_context().get_stage()
stage.SetEditTarget(stage.GetSessionLayer())
start_yaw = float(np.arctan2(route[1][1] - route[0][1], route[1][0] - route[0][0]))
rob = UsdGeom.Xform.Define(stage, "/World/ppbv2")
rob.GetPrim().GetReferences().AddReference(a.robot)
rob.AddTranslateOp().Set(Gf.Vec3d(*route[0], 0.01))
rob.AddRotateZOp().Set(np.degrees(start_yaw))
# The worlds carry two coincident ground colliders, a mesh and a plane. Tyres touching both
# turn erratically, so only the plane is kept (session layer: the file is not changed).
mesh = stage.GetPrimAtPath("/World/Ground/GroundPlane/CollisionMesh")
if mesh and stage.GetPrimAtPath("/World/Ground/GroundPlane/CollisionPlane"):
    UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Set(False)
drives = {}
for n in NAMES:
    c = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(f"/World/ppbv2/{n}"))
    c.CreateThresholdAttr(0.0)
    if n != "base_link":
        drives[n] = UsdPhysics.DriveAPI(stage.GetPrimAtPath(f"/World/ppbv2/joints/{n}"), "angular").GetTargetVelocityAttr()

sim = omni.physx.get_physx_simulation_interface()
phx = omni.physx.get_physx_interface()
sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
sim.attach_stage(sid)


def body(n):
    t = phx.get_rigidbody_transformation(f"/World/ppbv2/{n}")
    assert t["ret_val"], n
    return list(t["position"]) + list(t["rotation"])   # xyz, quaternion xyzw


def pose2d(b):
    x, y, z, w = b[3:]
    return [b[0], b[1], float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))]


EPOCH, FRAME_EVERY, KEYFRAME_EVERY = 1_800_000_000, round(HZ / sensors.CAM_HZ), 5
ns = lambda step: EPOCH * 10**9 + round(step * 10**9 / HZ)
est = camera = None
if a.pose == "fusion":
    import shlex
    import struct
    import subprocess
    est = subprocess.Popen(shlex.split(a.estimator), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    imu, wheels = sensors.LiveImu(1 / HZ, a.seed + 10), sensors.LiveWheels(HZ, a.track_scale, a.seed + 11)
    grain = np.random.default_rng(a.seed + 12)
    if camera_on:
        from nav_camera import StereoCamera
        camera = StereoCamera(stage)


def tell(blob=b"", **m):
    h = json.dumps(m).encode()
    est.stdin.write(struct.pack("<I", len(h)) + h + blob); est.stdin.flush()


def ask(step):
    tell(type="query", ns=ns(step))
    line = est.stdout.readline()
    if not line:
        raise RuntimeError("the estimator stopped")
    return json.loads(line)["pose"]


log, touches, events, estimates, fault = [], {}, [], [], None
full, fixes, pending, robot_odom, stale = [], [], [], None, 0
seg, aligned, phase, done = 0, False, "align", False
cmd, vel, xt = np.zeros(2), np.zeros(2), 0.0
wp = [list(p) for p in route]
stuck_from = (0.0, np.zeros(2))         # since when, and from where, it has been told to drive
step = 0
settle = HZ                             # one second to settle on the tyres
while step < settle + a.max_time * HZ:
    t = step / HZ
    bodies = [body(n) for n in NAMES]
    b0 = bodies[0]
    full.append([t, *(v for b in bodies for v in b)])
    if step % GNSS_EVERY == 0:
        pending.append((step + GNSS_DELAY, gnss.solve(*gnss.sentences(b0, not any(x <= t < y for x, y in off)))))
    if pending and pending[0][0] <= step:
        sol = pending.pop(0)[1]
        if sol is not None:             # stamped on arrival, as um982_driver does
            fixes.append([t, *sol])
            robot_odom = (t, [sol[0], sol[1], sol[3]])
            if est:
                tell(type="gnss", v=[EPOCH + t, *sol])
    if est:
        # Asked before this step's data goes in: an estimate steers one control tick
        # (0.1 s) after its newest image at the latest, as on a computer that takes time.
        if step % CONTROL_EVERY == 0:
            fused = ask(step - 1) if step else None
            if fused:
                estimates.append([t, *fused])
        m = imu.step(t, b0)
        if m:
            tell(type="imu", ns=ns(step - 1), acc=m[1].tolist(), gyr=m[2].tolist())
        m = wheels.step(t, bodies)
        if m:
            tell(type="wheel", v=[EPOCH + m[0], *m[1:]])
        if step % FRAME_EVERY == 0:
            if camera:
                if step == 0:
                    camera.warm_up(b0)
                left, right = (sensors.grey(x, grain) for x in camera.shoot(b0))
                tell(left.tobytes() + right.tobytes(), type="pair", ns=ns(step), w=sensors.CAM_W, h=sensors.CAM_H)
            elif step and step % (FRAME_EVERY * KEYFRAME_EVERY) == 0:
                tell(type="tick", from_ns=ns(step - FRAME_EVERY * KEYFRAME_EVERY), to_ns=ns(step))
    if a.pose == "fusion":
        pose, fresh = (fused[:3], True) if fused else (pose2d(b0), False)
    else:
        pose = pose2d(b0) if a.pose == "truth" or robot_odom is None else robot_odom[1]
        fresh = a.pose == "truth" or (robot_odom is not None and t - robot_odom[0] <= P["max_odom_age_sec"])
    if step == settle:
        wp[0] = pose[:2]                # the follower inserts the first pose as waypoint 0
    if step >= settle and (step - settle) % CONTROL_EVERY == 0:
        while True:
            if not fresh:               # the follower's stale-odometry stop
                stale, cmd = stale + 1, np.zeros(2)
                break
            if seg >= len(wp) - 1:
                done, cmd, phase = True, np.zeros(2), "done"
                break
            s = [wp[seg], wp[seg + 1]]
            if np.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1]) < P["min_segment_length_m"] or is_goal_reached(s, pose, P["goal_threshold"]):
                events.append({"t": t, "reached": seg + 1, "pose": pose})
                print("REACHED", seg + 1, round(t, 1), np.round(pose, 3), flush=True)
                seg, aligned = seg + 1, False
                tracker.reset()
                continue
            if not aligned:
                c = compute_turn_command(s, pose, turn)
                if not c.aligned:
                    cmd, phase = np.array([0.0, c.angular_velocity]), "align"
                    break
                aligned = True
                tracker.reset()
            try:
                c = tracker.compute_command(s, pose)
            except ValueError as exc:   # the follower latches a stop on a controller error
                fault, cmd, done = {"t": t, "error": str(exc), "pose": pose}, np.zeros(2), True
                break
            cmd, phase = np.array([c.linear_velocity, c.angular_velocity]), "track"
            break
        # Scored on the true pose, whatever the controller steered on.
        xt = compute_segment_metrics([wp[min(seg, len(wp) - 2)], wp[min(seg, len(wp) - 2) + 1]], pose2d(b0)).cross_track_error
    # An in-place turn waits until the base has braked to a stop. Besides being how a heavy
    # base behaves, starting it while rolling locks PhysX's friction into a state that turns
    # about six times too slowly (measured on a flat plane, any solver iteration count).
    want = np.array([cmd[0], 0.0]) if cmd[0] == 0 and vel[0] > 1e-3 else cmd
    vel += np.clip(want - vel, [-ACC_V / HZ, -ACC_W / HZ], [ACC_V / HZ, ACC_W / HZ])
    for n, attr in drives.items():
        side = -1 if n.endswith("l") else 1   # left wheels slow down for a left (positive) turn
        attr.Set(float(np.degrees((vel[0] + side * vel[1] * TRACK * a.track_scale / 2) / R)))
    here = np.array(b0[:2])
    if vel[0] < 0.2 or np.hypot(*(here - stuck_from[1])) > 0.1:
        stuck_from = (t, here)
    elif t - stuck_from[0] > 5:         # jammed, or the physics engine has failed
        fault, done = {"t": t, "error": "told to drive for 5 s without moving", "pose": pose2d(b0)}, True
        print("FAULT", fault, flush=True)
        break
    sim.simulate(1 / HZ, t)
    sim.fetch_results()
    heads, _ = sim.get_contact_report()[:2]
    for h in heads:
        for me, other in ((h.actor0, h.collider1), (h.actor1, h.collider0)):
            m, o = str(PhysicsSchemaTools.intToSdfPath(me)), str(PhysicsSchemaTools.intToSdfPath(other))
            if m.startswith("/World/ppbv2") and not o.startswith(("/World/ppbv2", "/World/Ground")):
                touches.setdefault(o, [t, m])
    if step % LOG_EVERY == 0:
        log.append([t] + [v for n in NAMES for v in body(n)] + [*cmd, *vel, xt, seg, {"align": 0, "track": 1, "done": 2}[phase]])
    if step % (10 * HZ) == 0:
        print(f"t={t:.0f} pose={np.round(pose, 2)} seg={seg} {phase} cmd={np.round(cmd, 2)} xt={xt:.3f} z={b0[2]:.3f}", flush=True)
    step += 1
    if done:
        settle_end = settle_end - 1 if "settle_end" in globals() else 2 * HZ
        if settle_end <= 0:
            break

L = np.array(log)
xy, yaw = L[:, 1:3], np.unwrap(np.arctan2(2 * (L[:, 7] * L[:, 6] + L[:, 4] * L[:, 5]), 1 - 2 * (L[:, 5] ** 2 + L[:, 6] ** 2)))
trk, aln = L[:, -1] == 1, (L[:, -1] == 0) & (np.abs(L[:, 39]) > 0.25)
rate = np.gradient(yaw, L[:, 0])
out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
summary = {
    "world": a.world, "route": route, "finished": done and fault is None, "fault": fault, "gnss_off": off, "seconds": round(float(L[-1, 0] - 1), 1),
    "distance_m": round(float(np.sum(np.hypot(*np.diff(xy, axis=0).T))), 2),
    "cross_track_rms_m": round(float(np.sqrt(np.mean(L[trk, -3] ** 2))), 4),
    "cross_track_max_m": round(float(np.max(np.abs(L[trk, -3]))), 4),
    "turn_rate_achieved_over_commanded": round(float(np.median(rate[aln] / L[aln, 39])), 3) if aln.any() else None,
    "track_scale": a.track_scale, "contacts": touches, "events": events, "pose_source": a.pose,
    "gnss_fixes": len(fixes), "gnss_rejected": gnss.rejected, "stale_stops": stale, "seed": a.seed,
}
np.savez_compressed(out.with_suffix(".npz"), log=L, names=NAMES, estimates=np.array(estimates), full=np.array(full), gnss=np.array(fixes), track_scale=a.track_scale)
out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "events"}), flush=True)
if est:
    est.stdin.close(); est.wait()
sim.detach_stage()
app.close()
