"""Inputs of the GTSAM fusion bench (tools/gtsam_fusion.py), numpy + rosbags only.

Everything the factor graph consumes, read from the same files the bench already has:
    IMU            /vio/imu of the sensor bag (IMU frame I)
    wheel          /wheel/odom of the sensor bag: planar pose of base_link B in `odom`
                   (Rosario v1 records the twist in odom, so pose differences are used)
    visual         <run>/estimator/relative_motion.npz (MAC-VO: T_Ik-1Ik + covariance) or
                   relative_motion.csv (ORB-SLAM3: T_Ik-1Ik + valid flag, no covariance)
    GNSS           the dataset's ground truth (RTK antenna positions, TUM). On Rosario
                   it is both the GNSS input and the reference, so fusion runs are scored
                   without GNSS or only inside simulated outages (gnss_schedule).
    mounting       platform.yaml (IMU in base_link), dataset.yaml (antenna in base_link)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores
import yaml

from ppb_vio_tools.euroc import DatasetError


def quat_to_rot(q_xyzw):
    x, y, z, w = np.asarray(q_xyzw, dtype=float) / np.linalg.norm(q_xyzw)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of_quat(q_xyzw):
    x, y, z, w = q_xyzw
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


@dataclass
class ImuData:
    t: np.ndarray       # (N,) s
    acc: np.ndarray     # (N, 3) m/s^2, IMU frame
    gyr: np.ndarray     # (N, 3) rad/s, IMU frame


@dataclass
class WheelData:
    t: np.ndarray       # (N,) s
    xy: np.ndarray      # (N, 2) base_link position in odom
    yaw: np.ndarray     # (N,) unwrapped yaw of base_link in odom


def read_sensor_bag(bag, imu_topic='/vio/imu', wheel_topic='/wheel/odom'):
    """(ImuData, WheelData) from a /vio/* bag, stamps from the message headers."""
    ts = get_typestore(Stores.ROS2_HUMBLE)
    imu, wheel = [], []
    with AnyReader([Path(bag)], default_typestore=ts) as reader:
        conns = [c for c in reader.connections if c.topic in (imu_topic, wheel_topic)]
        if {c.topic for c in conns} != {imu_topic, wheel_topic}:
            raise DatasetError(f'{bag}: needs {imu_topic} and {wheel_topic}')
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if conn.topic == imu_topic:
                a, g = msg.linear_acceleration, msg.angular_velocity
                imu.append((t, a.x, a.y, a.z, g.x, g.y, g.z))
            else:
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                wheel.append((t, p.x, p.y, yaw_of_quat((q.x, q.y, q.z, q.w))))
    imu = np.array(sorted(imu))
    wheel = np.array(sorted(wheel))
    return (ImuData(imu[:, 0], imu[:, 1:4], imu[:, 4:7]),
            WheelData(wheel[:, 0], wheel[:, 1:3], np.unwrap(wheel[:, 3])))


def imu_segments(imu, t0, t1):
    """Zero-order-hold pieces covering [t0, t1]: list of (acc, gyr, dt), dt > 0."""
    if t1 <= t0:
        raise ValueError('t1 must be after t0')
    i0 = max(int(np.searchsorted(imu.t, t0, side='right')) - 1, 0)
    out = []
    for i in range(i0, len(imu.t)):
        start = max(imu.t[i], t0)
        if start >= t1:
            break
        end = min(imu.t[i + 1] if i + 1 < len(imu.t) else t1, t1)
        if end > start:
            out.append((imu.acc[i], imu.gyr[i], end - start))
    return out


def wheel_delta(wheel, t0, t1, max_gap_s=0.5):
    """Planar base_link motion from t0 to t1, expressed in base_link at t0:
    (dx, dy, dyaw), or None when wheel data does not bracket both times closely."""
    out = []
    for t in (t0, t1):
        k = int(np.searchsorted(wheel.t, t))
        if k == 0 or k >= len(wheel.t) or wheel.t[k] - wheel.t[k - 1] > max_gap_s:
            return None
        f = (t - wheel.t[k - 1]) / (wheel.t[k] - wheel.t[k - 1])
        xy = (1 - f) * wheel.xy[k - 1] + f * wheel.xy[k]
        yaw = (1 - f) * wheel.yaw[k - 1] + f * wheel.yaw[k]
        out.append((xy, yaw))
    (p0, yaw0), (p1, yaw1) = out
    c, s = np.cos(yaw0), np.sin(yaw0)
    d = np.array([[c, s], [-s, c]]) @ (p1 - p0)
    return float(d[0]), float(d[1]), float(yaw1 - yaw0)


def wheel_speed(wheel, t, window_s=0.5):
    """Forward speed of base_link around t from the wheel poses (m/s), 0 if unknown."""
    idx = np.flatnonzero((wheel.t >= t - window_s) & (wheel.t <= t + window_s))
    if len(idx) < 2:
        return 0.0
    i, j = idx[0], idx[-1]
    c, s = np.cos(wheel.yaw[i]), np.sin(wheel.yaw[i])
    forward = c * (wheel.xy[j, 0] - wheel.xy[i, 0]) + s * (wheel.xy[j, 1] - wheel.xy[i, 1])
    return float(forward / (wheel.t[j] - wheel.t[i]))


def read_tum_positions(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:4]


def read_gnss(dataset_yaml, gt, gt_point_in_base):
    """((stamps, positions, yaw or None), antenna point in base_link, independent flag).
    The dataset's own GNSS track if it names one, else the ground truth (Rosario: the same
    RTK track), which makes scoring where it was fused circular (independent False)."""
    entry = yaml.safe_load(Path(dataset_yaml).read_text()).get('gnss')
    if not entry:
        return (gt[0], gt[1], None), gt_point_in_base, False
    data = np.loadtxt(Path(dataset_yaml).parent / entry['track'])
    yaw = np.unwrap([yaw_of_quat(q) for q in data[:, 4:8]]) if entry.get('has_heading') else None
    return ((data[:, 0], data[:, 1:4], yaw), np.asarray(entry['point_in_base'], dtype=float), True)


def interpolate_positions(t_ref, p_ref, t, max_gap_s=0.5):
    """Positions at times t (linear), NaN where the reference does not bracket closely."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    k = np.searchsorted(t_ref, t)
    out = np.full((len(t), 3), np.nan)
    ok = (k > 0) & (k < len(t_ref))
    kk = k[ok]
    gap = t_ref[kk] - t_ref[kk - 1]
    good = gap <= max_gap_s
    f = ((t[ok] - t_ref[kk - 1]) / gap)[:, None]
    vals = (1 - f) * p_ref[kk - 1] + f * p_ref[kk]
    idx = np.flatnonzero(ok)[good]
    out[idx] = vals[good]
    return out


def gnss_schedule(mode, t_start, t_end, first_on_s=30.0, on_s=30.0, off_s=60.0):
    """(GNSS-available windows, outage windows) as lists of (t0, t1).

    none: no GNSS. always: GNSS throughout. outages: GNSS for first_on_s, then off_s
    without and on_s with, repeating to the end."""
    if mode == 'none':
        return [], [(t_start, t_end)]
    if mode == 'always':
        return [(t_start, t_end)], []
    if mode != 'outages':
        raise ValueError(f'gnss mode {mode!r} (none|always|outages)')
    on, off = [], []
    t = t_start
    seg_on, length = True, first_on_s
    while t < t_end:
        end = min(t + length, t_end)
        (on if seg_on else off).append((t, end))
        t = end
        seg_on = not seg_on
        length = on_s if seg_on else off_s
    return on, off


def in_windows(t, windows):
    t = np.atleast_1d(t)
    m = np.zeros(len(t), dtype=bool)
    for a, b in windows:
        m |= (t >= a) & (t < b)
    return m


def transform(rot, t):
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = t
    return m


def inverse(t_ab):
    rot, t = t_ab[:3, :3], t_ab[:3, 3]
    return transform(rot.T, -rot.T @ t)


def base_from_imu(platform_path):
    """T_B_I: IMU pose in base_link, from the platform file the adapter uses."""
    params = yaml.safe_load(Path(platform_path).read_text())['vio_odom_adapter']['ros__parameters']
    return transform(quat_to_rot(params['imu_in_base_quat_xyzw']), params['imu_in_base_xyz'])


def antenna_in_base(dataset_yaml):
    ds = yaml.safe_load(Path(dataset_yaml).read_text())
    return np.asarray(ds.get('ground_truth_point_in_base', [0.0, 0.0, 0.0]), dtype=float)


def initial_attitude(imu, t0, window_s=0.5):
    """R_WI with world z up from the mean specific force over [t0, t0 + window_s]; yaw is
    whatever the shortest rotation gives (set it separately). Returns (R_WI, |g| seen)."""
    k = (imu.t >= t0) & (imu.t <= t0 + window_s)
    a = imu.acc[k].mean(axis=0)
    g = np.linalg.norm(a)
    u = a / g                      # specific force at rest points up: R_WI u = e_z
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)
    s, c = np.linalg.norm(v), float(u @ z)
    if s < 1e-12:
        return (np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])), g
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rot = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    return rot, g


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def heading_of_base(r_wi, t_bi):
    """Yaw (world) of base_link's x axis for IMU attitude r_wi."""
    x_w = r_wi @ t_bi[:3, :3].T @ np.array([1.0, 0.0, 0.0])
    return float(np.arctan2(x_w[1], x_w[0]))


def course_from_track(t_ref, p_ref, t0, min_distance_m=3.0):
    """Direction of travel (world yaw) of a position track from t0 until it has moved
    min_distance_m, and the time that took; (None, None) if it never does."""
    k0 = int(np.searchsorted(t_ref, t0))
    for k in range(k0 + 1, len(t_ref)):
        d = p_ref[k, :2] - p_ref[k0, :2]
        if np.linalg.norm(d) >= min_distance_m:
            return float(np.arctan2(d[1], d[0])), float(t_ref[k] - t0)
    return None, None


def start_fix(t_ref, p_ref, t0):
    """(position, gap in seconds) at t0: interpolated, or the nearest fix when t0 is
    outside the track (or in a gap of it)."""
    z = interpolate_positions(t_ref, p_ref, t0)[0]
    if np.isfinite(z).all():
        return z, 0.0
    k = int(np.argmin(np.abs(t_ref - t0)))
    return p_ref[k].copy(), float(abs(t_ref[k] - t0))


def load_relative_motion(run):
    """Visual motions of a bench run: from_ns, to_ns, pose (N, 4, 4) T_Ik-1Ik, covariance
    (N, 6, 6) in GTSAM order (zeros if the frontend gives none) and valid (N,)."""
    folder = Path(run) / 'estimator'
    if (folder / 'relative_motion.npz').is_file():
        z = np.load(folder / 'relative_motion.npz')
        rel = {k: z[k] for k in z.files}
        rel.setdefault('valid', np.ones(len(rel['to_ns']), dtype=bool))
    elif (folder / 'relative_motion.csv').is_file():
        path = folder / 'relative_motion.csv'
        # Stamps are read as integers: a double cannot hold a nanosecond epoch stamp.
        ns = np.loadtxt(path, delimiter=',', skiprows=1, usecols=(0, 1, 2), dtype=np.int64, ndmin=2)
        val = np.loadtxt(path, delimiter=',', skiprows=1, usecols=range(3, 10), ndmin=2)
        rel = {'from_ns': ns[:, 0], 'to_ns': ns[:, 1], 'valid': ns[:, 2] != 0,
               'pose': np.stack([transform(quat_to_rot(v[3:]), v[:3]) for v in val]),
               'covariance': np.zeros((len(ns), 6, 6))}
    else:
        raise DatasetError(f'{folder} has no relative_motion.npz (MAC-VO with optimizer '
                           'TwoFrame_PGO_Cov) or relative_motion.csv (ORB-SLAM3)')
    if not np.array_equal(rel['from_ns'][1:], rel['to_ns'][:-1]):
        raise DatasetError(f'{folder}: relative motions do not form a chain')
    return rel
