"""Simulated PPBv2 sensors: the mounting and the noise, shared by every script here.

PPBv2's navigation camera and IMU are still planned hardware, so their mounting and
noise are assumptions, typical of the class. The GNSS noise is what an RTK-fixed
dual-antenna receiver with a 1.18 m baseline usually gives. Change them here only.
"""
import math

import numpy as np

WHEEL_RADIUS, TRACK = 0.25, 1.15            # must match build_robot.py
# Forward stereo camera, same image size and focal length as the ZED of the Rosario
# recordings the VIO profiles were tuned on. Ideal pinhole, global shutter, no distortion.
CAM_W, CAM_H, CAM_F, CAM_HZ, CAM_BASELINE = 672, 376, 350.0, 15, 0.12
CAM_CX, CAM_CY = (CAM_W - 1) / 2, (CAM_H - 1) / 2
CAM_XYZ, CAM_PITCH_DOWN_DEG = (0.62, 0.0, 1.32), 12.0
IMU_XYZ = (0.30, 0.0, 0.95)                 # axes parallel to base_link
ANT1, ANT2 = (0.0, -0.59, 1.772), (0.0, 0.59, 1.772)   # master right, slave left (bringup.yaml: -90 deg)
ANT_MID = (0.0, 0.0, 1.772)

IMU_NOISE = {"accelerometer_noise_density": 0.02, "gyroscope_noise_density": 1e-3,
             "accelerometer_random_walk": 1e-3, "gyroscope_random_walk": 5e-5}
IMU_BIAS0 = (0.05, 0.003)                   # turn-on bias sigma, m/s^2 and rad/s
GRAVITY = 9.81

GNSS_HZ, GNSS_DELAY_S = 10, 0.05            # receiver delay; the driver stamps on arrival
GNSS_WHITE_M, GNSS_SLOW_M = (0.006, 0.006, 0.012), (0.010, 0.010, 0.020)   # per antenna epoch, E N U
HEAD_WHITE_DEG, HEAD_SLOW_DEG, GNSS_TAU_S = 0.10, 0.15, 40.0
WHEEL_HZ, WHEEL_SCALE_ERR, WHEEL_NOISE = 20, 0.003, 0.01
DATUM = (40.0, -100.0, 200.0)               # arbitrary place, not a real field


def rot_of(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cam_in_base(i):
    """4x4 pose of camera i's optical frame (x right, y down, z forward) in base_link."""
    p = math.radians(CAM_PITCH_DOWN_DEG)
    fwd, right = np.array([math.cos(p), 0, -math.sin(p)]), np.array([0.0, -1.0, 0.0])
    t = np.eye(4)
    t[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], axis=1)
    t[:3, 3] = np.array(CAM_XYZ) + [0, CAM_BASELINE / 2 * (1 - 2 * i), 0]
    return t


class Gnss:
    """UM982: truth -> receiver sentences -> PPBv2's own um982_protocol parsing -> /robot/odom pose.

    `protocol` is amiga_navigation.um982_protocol and `params` the um982_driver section of
    config/bringup.yaml; the acceptance checks are those of um982_driver._process_fix.
    """

    def __init__(self, protocol, params, seed):
        from pyproj import Transformer
        self.p, self.c, self.rng = protocol, params, np.random.default_rng(seed)
        crs = f"+proj=tmerc +lat_0={DATUM[0]} +lon_0={DATUM[1]} +k=1 +x_0=0 +y_0=0 +datum=WGS84"
        self.to_map = Transformer.from_crs("epsg:4326", crs, always_xy=True)
        self.to_geo = Transformer.from_crs(crs, "epsg:4326", always_xy=True)
        self.slow, self.slow_h = self.rng.normal(size=3) * GNSS_SLOW_M, self.rng.normal() * HEAD_SLOW_DEG
        self.rejected = {}

    def sentences(self, base, fixed=True):
        """GGA + UNIHEADINGA text for a true base pose [x y z qx qy qz qw]."""
        a = math.exp(-1 / (GNSS_HZ * GNSS_TAU_S))
        b = math.sqrt(1 - a * a)
        self.slow = a * self.slow + b * self.rng.normal(size=3) * GNSS_SLOW_M
        self.slow_h = a * self.slow_h + b * self.rng.normal() * HEAD_SLOW_DEG
        rot = rot_of(base[3:7])
        p1, p2 = (np.array(base[:3]) + rot @ np.array(x) for x in (ANT1, ANT2))
        d = p2 - p1
        m = p1 + self.slow + self.rng.normal(size=3) * GNSS_WHITE_M
        lon, lat = self.to_geo.transform(m[0], m[1])
        head = math.degrees(math.atan2(d[0], d[1])) + self.slow_h + self.rng.normal() * HEAD_WHITE_DEG
        pitch = math.degrees(math.asin(d[2] / np.linalg.norm(d))) + self.rng.normal() * 2 * HEAD_WHITE_DEG

        def dm(v, n):
            v = abs(v)
            return f"{int(v):0{n}d}{(v - int(v)) * 60:012.9f}"
        gga = (f"GNGGA,000000.00,{dm(lat, 2)},{'N' if lat >= 0 else 'S'},{dm(lon, 3)},{'E' if lon >= 0 else 'W'},"
               f"{4 if fixed else 5},20,0.7,{m[2] + DATUM[2]:.4f},M,-30.000,M,0.8,0001")
        x = 0
        for ch in gga:
            x ^= ord(ch)
        body = (f"UNIHEADINGA,97,GPS,FINE,0,0,0,0,18,12;SOL_COMPUTED,{'NARROW_INT' if fixed else 'NARROW_FLOAT'},"
                f"{np.linalg.norm(d):.4f},{head % 360:.4f},{pitch:.4f},0.0000,0.2000,0.4000,\"0\",20,16,18,12,0,00,0,0")
        return f"${gga}*{x:02X}", f"#{body}*{self.p._unicore_crc32(body.encode('ascii')):08x}"

    def solve(self, gga, uni):
        """The driver's checks and geometry; [x, y, z, yaw] in the map frame, or None."""
        f, h, c = self.p.parse_gga(gga), self.p.parse_uniheadinga(uni), self.c
        checks = {"not RTK fixed": f.quality == 4,
                  "differential age": f.differential_age_sec is not None and f.differential_age_sec <= c["max_differential_age_sec"],
                  "heading type": h.solution_status == "SOL_COMPUTED" and h.position_type == "NARROW_INT",
                  "baseline": abs(h.baseline_m - c["baseline_m"]) <= c["baseline_tolerance_m"],
                  "heading stddev": h.heading_stddev_deg <= c["max_heading_stddev_deg"],
                  "satellites": h.satellites_used >= c["minimum_heading_satellites"]}
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            self.rejected[bad[0]] = self.rejected.get(bad[0], 0) + 1
            return None
        robot = self.p.robot_heading_from_baseline(h.heading_deg, c["antenna_baseline_angle_deg"], c["heading_offset_deg"])
        lat, lon, alt = self.p.midpoint_from_master(f.latitude, f.longitude, f.altitude_m, h.heading_deg,
                                                    h.pitch_deg * c["pitch_multiplier"], c["baseline_m"])
        x, y = self.to_map.transform(lon, lat)
        return [x, y, alt - DATUM[2], self.p.heading_to_enu_yaw(robot)]


def imu_from_truth(t, base, seed):
    """Samples (t, acc, gyr) of the IMU from true base poses at the physics rate.

    Rates and accelerations are differences of the poses, so integrating them returns
    the true motion exactly; noise, a turn-on bias and its random walk are added on top.
    """
    rng = np.random.default_rng(seed)
    dt = float(np.median(np.diff(t)))
    rots = np.stack([rot_of(q) for q in base[:, 3:7]])
    p = base[:, :3] + rots @ np.array(IMU_XYZ)
    v = np.diff(p, axis=0) / dt
    acc_w = np.diff(v, axis=0) / dt + [0, 0, GRAVITY]
    acc = np.einsum("kji,kj->ki", rots[1:-1], acc_w)
    rel = np.einsum("kji,kjl->kil", rots[1:-1], rots[2:])
    gyr = np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]], 1) / (2 * dt)
    n = len(acc)
    for x, dens, walk, b0 in ((acc, "accelerometer_noise_density", "accelerometer_random_walk", IMU_BIAS0[0]),
                              (gyr, "gyroscope_noise_density", "gyroscope_random_walk", IMU_BIAS0[1])):
        bias = rng.normal(size=3) * b0 + np.cumsum(rng.normal(size=(n, 3)) * IMU_NOISE[walk] * math.sqrt(dt), axis=0)
        x += bias + rng.normal(size=(n, 3)) * IMU_NOISE[dens] / math.sqrt(dt)
    return t[1:-1], acc, gyr


def wheel_odometry(t, wheels, track_scale, seed):
    """Dead-reckoned base pose (t, x, y, yaw, v, w) from the four wheels' quaternions.

    Uses the wheels' true spin relative to the body (so tyre slip in the physics shows up
    as error), a fixed radius error per side and per-sample encoder noise. `wheels` is
    (N, 5, 7): body, fl, fr, rl, rr poses. track_scale is what the base firmware assumes.
    """
    rng = np.random.default_rng(seed)
    step = int(round(1 / (WHEEL_HZ * float(np.median(np.diff(t))))))
    spin = []
    for k in range(1, 5):
        r = np.stack([rot_of(a[3:7]).T @ rot_of(b[3:7]) for a, b in zip(wheels[:, 0], wheels[:, k])])
        d = np.einsum("kji,kjl->kil", r[:-1], r[1:])
        spin.append(np.concatenate([[0], np.cumsum(np.arctan2(d[:, 0, 2] - d[:, 2, 0], d[:, 0, 0] + d[:, 2, 2]))]))
    spin = np.array(spin)[:, ::step] * WHEEL_RADIUS
    tt = t[::step]
    scale = 1 + rng.normal(size=2) * WHEEL_SCALE_ERR
    left = np.diff((spin[0] + spin[2]) / 2) * scale[0]
    right = np.diff((spin[1] + spin[3]) / 2) * scale[1]
    left, right = (x * (1 + rng.normal(size=len(x)) * WHEEL_NOISE) for x in (left, right))
    d, w = (left + right) / 2, (right - left) / (TRACK * track_scale)
    yaw = np.concatenate([[0], np.cumsum(w)])
    mid = yaw[:-1] + w / 2
    x, y = (np.concatenate([[0], np.cumsum(d * f(mid))]) for f in (np.cos, np.sin))
    dt = np.diff(tt)
    return np.column_stack([tt, x, y, yaw, np.r_[0, d / dt], np.r_[0, w / dt]])


class LiveImu:
    """imu_from_truth one physics step at a time; a sample comes out one step late."""

    def __init__(self, dt, seed):
        self.dt, self.rng, self.h = dt, np.random.default_rng(seed), []
        self.bias = [self.rng.normal(size=3) * b for b in IMU_BIAS0]

    def step(self, t, base):
        rot = rot_of(base[3:7])
        self.h = self.h[-2:] + [(t, np.array(base[:3]) + rot @ np.array(IMU_XYZ), rot)]
        if len(self.h) < 3:
            return None
        (_, p0, _), (t1, p1, r1), (_, p2, r2) = self.h
        dt, d = self.dt, r1.T @ r2
        out = [r1.T @ ((p2 - 2 * p1 + p0) / dt ** 2 + [0, 0, GRAVITY]),
               np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / (2 * dt)]
        for k, name in enumerate(("accelerometer", "gyroscope")):
            self.bias[k] = self.bias[k] + self.rng.normal(size=3) * IMU_NOISE[f"{name}_random_walk"] * math.sqrt(dt)
            out[k] = out[k] + self.bias[k] + self.rng.normal(size=3) * IMU_NOISE[f"{name}_noise_density"] / math.sqrt(dt)
        return t1, out[0], out[1]


class LiveWheels:
    """wheel_odometry one sample at a time: call step() at every physics step, take
    (t, x, y, yaw) from it when it returns one."""

    def __init__(self, hz, track_scale, seed):
        self.rng, self.every = np.random.default_rng(seed), round(hz / WHEEL_HZ)
        self.scale = 1 + self.rng.normal(size=2) * WHEEL_SCALE_ERR
        self.width, self.last, self.spin, self.n = TRACK * track_scale, None, np.zeros(4), 0
        self.pose = np.zeros(3)

    def step(self, t, bodies):
        now = [rot_of(bodies[0][3:7]).T @ rot_of(b[3:7]) for b in bodies[1:]]
        if self.last is not None:
            for k, (r0, r1) in enumerate(zip(self.last, now)):
                d = r0.T @ r1
                self.spin[k] += math.atan2(d[0, 2] - d[2, 0], d[0, 0] + d[2, 2])
        self.last = now
        self.n += 1
        if (self.n - 1) % self.every:
            return None
        fl, fr, rl, rr = self.spin * WHEEL_RADIUS
        left, right = (x * (1 + self.rng.normal() * WHEEL_NOISE) for x in ((fl + rl) / 2 * self.scale[0], (fr + rr) / 2 * self.scale[1]))
        self.spin = np.zeros(4)
        d, w = (left + right) / 2, (right - left) / self.width
        self.pose += [d * math.cos(self.pose[2] + w / 2), d * math.sin(self.pose[2] + w / 2), w]
        return (t, *map(float, self.pose))


def grey(rgb, rng):
    """mono8 image with about 1 level of read noise plus shot noise."""
    im = np.asarray(rgb, float) @ [0.299, 0.587, 0.114]
    return np.clip(np.rint(im + rng.normal(size=im.shape) * np.sqrt(0.5 + im / 120.0)), 0, 255).astype(np.uint8)
