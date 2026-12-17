#!/usr/bin/env python3
"""GTSAM fusion bench: IMU + visual odometry + wheel odometry (+ GNSS) in one factor graph.

Runs in the fusion venv (GTSAM 4.2, numpy 1.x; scripts/setup_fusion_venv.sh):

    gtsam_fusion.py --profile src/ppb_vio/config/fusion/gtsam_rosario_v1.yaml \
        --visual-run <MAC-VO or ORB-SLAM3 bench run> --sensor-bag <dataset>/ros2_bag \
        --dataset <dataset>/dataset.yaml --platform <dataset>/platform.yaml \
        --calibration-dir <dataset>/openvins --run-dir <run> [--gnss none|outages|always]

Graph (one state per visual keyframe, ~3 Hz: pose X and velocity V of the IMU frame I in
a gravity-aligned world W, z up, and IMU bias B):
    CombinedImuFactor   IMU preintegration between keyframes (noise from the Kalibr IMU
                        file, as every frontend uses)
    BetweenFactorPose3  visual motion T_Ik-1Ik: MAC-VO (relative_motion.npz; its raw
                        covariance is far too confident) or ORB-SLAM3 (relative_motion.csv,
                        no covariance): cov_scale x raw + floors, Huber; no factor where
                        the frontend marked the motion invalid
    BetweenFactorPose3  wheel odometry: planar base_link motion from /wheel/odom pose
                        differences, moved to the IMU frame; noise grows with distance
                        and turn, roll/pitch loose; Huber
    GNSS (custom)       antenna position p = t_WI + R_WI l_I (lever arm from the
                        dataset's antenna-in-base point), at gnss.rate_hz, only inside
                        the schedule's GNSS-available windows; Huber
    GNSS heading        yaw of base_link's x axis from the two antennas, at the same times,
                        only if dataset.yaml names a GNSS track with heading
    priors              first state: roll/pitch from the accelerometer, yaw/position
                        free gauge without GNSS (yaw: course of the first metres of GNSS
                        track with it), velocity from the wheels, zero bias
GNSS comes from dataset.yaml `gnss: {track, point_in_base, has_heading}` when present (the
simulated PPBv2 sets, PPBv2_Simulation/make_dataset.py); otherwise it is the ground-truth
track itself (Rosario), and scoring where GNSS was fused is circular.
Solved incrementally (iSAM2). The pose written for keyframe k is the estimate right after
adding k (what a live robot has then), with its marginal covariance; the final smoothed
trajectory is written alongside.

Writes <run>/estimator/odom (nav_msgs/Odometry of I, the adapter's input, as every bench
frontend), <run>/estimator/fusion_summary.json (factor counts, GNSS schedule, drift inside
each GNSS outage against the reference), <run>/estimate_smoothed_base.tum, and
<run>/estimator_config/fusion.yaml (profile as run).
"""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import gtsam
from gtsam.symbol_shorthand import B, V, X
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'ppb_vio'))
from ppb_vio.lib.transforms import rot_to_quat  # noqa: E402
from ppb_vio_tools import fusion_inputs as fi  # noqa: E402
from ppb_vio_tools.euroc import _read_sensor_yaml, DatasetError  # noqa: E402
from ppb_vio_tools.macvo_io import write_odometry_bag  # noqa: E402


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def noise(cov, huber):
    model = gtsam.noiseModel.Gaussian.Covariance(np.asarray(cov, dtype=float))
    if huber:
        model = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(huber),
                                               model)
    return model


def gnss_error(lever_i, z_w):
    """CustomFactor error for an antenna fix: t + R l - z, d/d[omega, v] = [-R [l]x, R]."""
    def error(this, values, jacobians):
        pose = values.atPose3(this.keys()[0])
        rot = pose.rotation().matrix()
        if jacobians is not None:
            jacobians[0] = np.hstack([-rot @ skew(lever_i), rot])
        return pose.translation() + rot @ lever_i - z_w
    return error


def heading_error(axis_i, yaw):
    """CustomFactor error for a heading: yaw of R_WI axis_i minus the measured yaw.
    d(R a) = -R [a]x omega, and d atan2(y, x) = (x dy - y dx) / (x^2 + y^2)."""
    def error(this, values, jacobians):
        rot = values.atPose3(this.keys()[0]).rotation().matrix()
        d = rot @ axis_i
        if jacobians is not None:
            row = np.array([-d[1], d[0], 0.0]) / (d[0] ** 2 + d[1] ** 2)
            jacobians[0] = np.hstack([-row @ rot @ skew(axis_i), np.zeros(3)]).reshape(1, 6)
        return np.array([(np.arctan2(d[1], d[0]) - yaw + np.pi) % (2 * np.pi) - np.pi])
    return error


def pose_prior_cov(r_wi, rp_sigma, yaw_sigma, pos_sigma):
    """Prior covariance in GTSAM's Pose3 tangent [rot, trans] (body, right perturbation)
    from world-frame sigmas: roll/pitch, yaw about world z, position."""
    rot_w = np.diag([rp_sigma ** 2, rp_sigma ** 2, yaw_sigma ** 2])
    cov = np.zeros((6, 6))
    cov[:3, :3] = r_wi.T @ rot_w @ r_wi
    cov[3:, 3:] = r_wi.T @ (np.eye(3) * pos_sigma ** 2) @ r_wi
    return cov


def imu_params(cfg, imu_noise):
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(cfg['gravity_mps2'])
    i3 = np.eye(3)
    p.setAccelerometerCovariance(i3 * imu_noise['acc_n'] ** 2)
    p.setGyroscopeCovariance(i3 * imu_noise['gyr_n'] ** 2)
    p.setIntegrationCovariance(i3 * cfg['integration_sigma'] ** 2)
    p.setBiasAccCovariance(i3 * imu_noise['acc_w'] ** 2)
    p.setBiasOmegaCovariance(i3 * imu_noise['gyr_w'] ** 2)
    init = np.eye(6) * cfg['bias_integration_sigma'] ** 2
    (p.setBiasAccOmegaInit if hasattr(p, 'setBiasAccOmegaInit') else p.setBiasAccOmegaInt)(init)
    return p


def wheel_factor_cov(cfg, dx, dyaw):
    """Wheel motion covariance in base_link, GTSAM order [rot, trans]."""
    rp = np.radians(cfg['roll_pitch_deg'])
    yaw = np.radians(cfg['yaw_floor_deg']) + cfg['yaw_frac'] * abs(dyaw)
    fwd = cfg['x_floor_m'] + cfg['x_frac'] * abs(dx)
    return np.diag([rp ** 2, rp ** 2, yaw ** 2, fwd ** 2, cfg['lateral_m'] ** 2,
                    cfg['vertical_m'] ** 2])


class FusionGraph:
    """The factor graph, one keyframe at a time (iSAM2). Used by run() on a recording and by
    the live estimator of the simulator (PPBv2_Simulation/estimator.py)."""

    def __init__(self, profile, imu_noise, t_bi, lever_b):
        self.profile = profile
        t_ib = fi.inverse(t_bi)
        self.t_bi, self.lever_i = t_bi, t_ib[:3, :3] @ lever_b + t_ib[:3, 3]
        self.axis_i = t_ib[:3, :3] @ np.array([1.0, 0.0, 0.0])
        self.pose_ib, self.pose_bi = gtsam.Pose3(t_ib), gtsam.Pose3(t_bi)
        self.ad_ib = self.pose_ib.AdjointMap()
        self.heading_sigma = np.radians(profile['gnss'].get('heading_sigma_deg', 0.5))
        self.graph, self.values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(profile['isam2']['relinearize_threshold'])
        params.relinearizeSkip = profile['isam2']['relinearize_skip']
        self.isam = gtsam.ISAM2(params)
        self.pim = gtsam.PreintegratedCombinedMeasurements(
            imu_params(profile['imu'], imu_noise), gtsam.imuBias.ConstantBias())
        self.counts = {'imu': 0, 'visual': 0, 'wheel': 0, 'gnss': 0, 'gnss_heading': 0}
        self.k = 0

    def start(self, r_wi, p0, speed, yaw_sigma, pos_sigma):
        """First state: attitude, IMU position, forward speed of base_link."""
        i_cfg = self.profile['initial']
        self.pose = gtsam.Pose3(gtsam.Rot3(r_wi), p0)
        self.vel = r_wi @ self.t_bi[:3, :3].T @ np.array([speed, 0.0, 0.0])
        self.bias = gtsam.imuBias.ConstantBias()
        self.graph.add(gtsam.PriorFactorPose3(X(0), self.pose, gtsam.noiseModel.Gaussian.Covariance(
            pose_prior_cov(r_wi, np.radians(i_cfg['roll_pitch_sigma_deg']), yaw_sigma, pos_sigma))))
        self.graph.add(gtsam.PriorFactorVector(V(0), self.vel, gtsam.noiseModel.Isotropic.Sigma(
            3, i_cfg['velocity_sigma_mps'])))
        self.graph.add(gtsam.PriorFactorConstantBias(B(0), self.bias, gtsam.noiseModel.Diagonal.Sigmas(
            np.r_[[i_cfg['acc_bias_sigma']] * 3, [i_cfg['gyr_bias_sigma']] * 3])))
        self._insert(0, self.pose, self.vel)

    def _insert(self, k, pose, vel):
        self.values.insert(X(k), pose)
        self.values.insert(V(k), vel)
        self.values.insert(B(k), self.bias)

    def predict(self, segments):
        """(pose, velocity) after the (acc, gyr, dt) pieces, from the newest keyframe."""
        self.pim.resetIntegrationAndSetBias(self.bias)
        for acc, gyr, dt in segments:
            self.pim.integrateMeasurement(acc, gyr, dt)
        state = self.pim.predict(gtsam.NavState(self.pose, self.vel), self.bias)
        return state.pose(), state.velocity()

    def add_motion(self, segments, visual=None, wheel=None):
        """Next keyframe: IMU pieces since the last one; visual (T_Ik-1Ik, covariance) and
        wheel (dx, dy, dyaw) motions, or None."""
        v_cfg, w_cfg = self.profile['visual'], self.profile['wheel']
        self.k += 1
        k = self.k
        pose, vel = self.predict(segments)
        self.graph.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), self.pim))
        self.counts['imu'] += 1
        if visual is not None:
            cov = v_cfg['cov_scale'] * np.asarray(visual[1], dtype=float)
            cov += np.diag([np.radians(v_cfg['rot_floor_deg']) ** 2] * 3
                           + [v_cfg['trans_floor_m'] ** 2] * 3)
            self.graph.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), gtsam.Pose3(visual[0]),
                                                    noise(cov, v_cfg['huber'])))
            self.counts['visual'] += 1
        if wheel is not None:
            dx, dy, dyaw = wheel
            rel_b = gtsam.Pose3(gtsam.Rot3.Rz(dyaw), np.array([dx, dy, 0.0]))
            cov_i = self.ad_ib @ wheel_factor_cov(w_cfg, dx, dyaw) @ self.ad_ib.T
            self.graph.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), self.pose_ib * rel_b * self.pose_bi,
                                                    noise(cov_i, w_cfg['huber'])))
            self.counts['wheel'] += 1
        self._insert(k, pose, vel)

    def add_gnss(self, z, yaw=None):
        """Antenna position (and heading of base_link) at the newest keyframe."""
        g_cfg = self.profile['gnss']
        model = noise(np.diag([g_cfg['sigma_h_m'] ** 2] * 2 + [g_cfg['sigma_v_m'] ** 2]), g_cfg['huber'])
        self.graph.add(gtsam.CustomFactor(model, [X(self.k)], gnss_error(self.lever_i, z)))
        self.counts['gnss'] += 1
        if yaw is not None:
            self.graph.add(gtsam.CustomFactor(noise([[self.heading_sigma ** 2]], g_cfg['huber']),
                                              [X(self.k)], heading_error(self.axis_i, yaw)))
            self.counts['gnss_heading'] += 1

    def solve(self):
        self.isam.update(self.graph, self.values)
        self.graph, self.values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        est = self.isam.calculateEstimate()
        k = self.k
        self.pose, self.vel, self.bias = est.atPose3(X(k)), est.atVector(V(k)), est.atConstantBias(B(k))


def run(profile, rel, imu, wheel, gnss, t_bi, lever_b, imu_noise, gnss_mode):
    """gnss: (stamps, antenna positions, yaw of base_link or None); lever_b: that antenna
    point in base_link."""
    fusion = FusionGraph(profile, imu_noise, t_bi, lever_b)
    lever_i, heading_sigma = fusion.lever_i, fusion.heading_sigma

    kf_ns = np.concatenate([rel['from_ns'][:1], rel['to_ns']]).astype(np.int64)
    kf_t = kf_ns * 1e-9
    keep = (kf_t >= imu.t[0]) & (kf_t <= imu.t[-1])
    first = int(np.argmax(keep))
    if not keep.all():
        # Keyframes outside the IMU span cannot have IMU factors: drop them at the ends.
        last = len(keep) - int(np.argmax(keep[::-1]))
        kf_ns, kf_t = kf_ns[first:last], kf_t[first:last]
        rel = {k: (v[first:last - 1] if k in ('from_ns', 'to_ns', 'pose', 'covariance', 'valid') else v)
               for k, v in rel.items()}
    n = len(kf_t)

    g_cfg, v_cfg, w_cfg, i_cfg = profile['gnss'], profile['visual'], profile['wheel'], profile['initial']
    on_windows, outages = fi.gnss_schedule(gnss_mode, kf_t[0], kf_t[-1] + 1e-6,
                                           g_cfg['first_on_s'], g_cfg['on_s'], g_cfg['off_s'])
    gn_t, gn_p, gn_yaw = gnss
    gn_t = gn_t - g_cfg.get('delay_s', 0.0)     # fixes stamped on arrival: known receiver delay

    # Initial state.
    r_wi, g_seen = fi.initial_attitude(imu, kf_t[0], i_cfg['attitude_window_s'])
    yaw_sigma, pos_sigma = 1e-3, 1e-3        # gauge freedoms without GNSS
    heading0, heading_delay = 0.0, 0.0
    p0 = np.zeros(3)
    if gnss_mode != 'none' and gn_yaw is not None:
        heading0 = float(gn_yaw[int(np.argmin(np.abs(gn_t - kf_t[0])))])
        yaw_sigma, pos_sigma = 2 * heading_sigma, g_cfg['sigma_h_m']
    elif gnss_mode != 'none':
        heading0, heading_delay = fi.course_from_track(gn_t, gn_p, kf_t[0],
                                                       g_cfg['heading_init_distance_m'])
        if heading0 is None:
            raise DatasetError('GNSS track never moves far enough to give a heading')
        yaw_sigma, pos_sigma = np.radians(i_cfg['gnss_heading_sigma_deg']), g_cfg['sigma_h_m']
    r_wi = fi.rot_z(heading0 - fi.heading_of_base(r_wi, t_bi)) @ r_wi
    if gnss_mode != 'none':
        # The first fix may come after the first keyframe: start at the nearest fix, with
        # the distance the robot can have driven in between added to the sigma.
        z0, gap_s = fi.start_fix(gn_t, gn_p, kf_t[0])
        if gap_s > g_cfg['start_gap_max_s']:
            raise DatasetError(f'no GNSS fix within {g_cfg["start_gap_max_s"]} s of the first keyframe')
        pos_sigma += abs(fi.wheel_speed(wheel, kf_t[0])) * gap_s
        p0 = z0 - r_wi @ lever_i
    fusion.start(r_wi, p0, fi.wheel_speed(wheel, kf_t[0]), yaw_sigma, pos_sigma)

    causal = []
    last_gnss = -np.inf
    t_start = time.perf_counter()
    for k in range(n):
        if k:
            visual = (rel['pose'][k - 1], rel['covariance'][k - 1])
            fusion.add_motion(fi.imu_segments(imu, kf_t[k - 1], kf_t[k]),
                              visual if v_cfg['use'] and rel['valid'][k - 1] else None,
                              fi.wheel_delta(wheel, kf_t[k - 1], kf_t[k]) if w_cfg['use'] else None)
        if (fi.in_windows(kf_t[k], on_windows)[0]
                and kf_t[k] - last_gnss >= 1.0 / g_cfg['rate_hz'] - 1e-6):
            z = fi.interpolate_positions(gn_t, gn_p, kf_t[k])[0]
            if np.isfinite(z).all():
                fusion.add_gnss(z, None if gn_yaw is None else float(np.interp(kf_t[k], gn_t, gn_yaw)))
                last_gnss = kf_t[k]
        fusion.solve()
        causal.append((fusion.pose.matrix(), np.array(fusion.vel), fusion.bias.gyroscope().copy(),
                       fusion.isam.marginalCovariance(X(k))))
    solve_s = time.perf_counter() - t_start
    final = fusion.isam.calculateEstimate()
    smoothed = np.stack([final.atPose3(X(k)).matrix() for k in range(n)])
    info = {'keyframes': n, 'factors': fusion.counts, 'gnss_mode': gnss_mode,
            'gnss_windows_s': [[a - kf_t[0], b - kf_t[0]] for a, b in on_windows],
            'outage_windows_s': [[a - kf_t[0], b - kf_t[0]] for a, b in outages],
            'initial_heading_from_gnss_after_s': heading_delay,
            'accelerometer_norm_at_start_mps2': round(float(g_seen), 4),
            'final_gyro_bias_radps': causal[-1][2].round(6).tolist(),
            'final_acc_bias_mps2': final.atConstantBias(B(n - 1)).accelerometer().round(5).tolist(),
            'solve_seconds': round(solve_s, 2), 'ms_per_keyframe': round(1e3 * solve_s / n, 2)}
    return kf_ns, causal, smoothed, lever_i, on_windows, outages, info


def outage_drift(kf_t, poses, lever_gt_i, gt, outages):
    """Position error at the ground-truth point (no alignment: W is the GNSS frame) inside
    each outage."""
    gt_t, gt_p = gt
    est = np.stack([p[:3, 3] + p[:3, :3] @ lever_gt_i for p in poses])
    ref = fi.interpolate_positions(gt_t, gt_p, kf_t)
    rows = []
    for a, b in outages:
        m = (kf_t >= a) & (kf_t < b) & np.isfinite(ref).all(axis=1)
        if m.sum() < 2:
            continue
        err = np.linalg.norm(est[m] - ref[m], axis=1)
        herr = np.linalg.norm(est[m, :2] - ref[m, :2], axis=1)
        dist = float(np.sum(np.linalg.norm(np.diff(ref[m], axis=0), axis=1)))
        rows.append({'start_s': round(a - kf_t[0], 1), 'length_s': round(b - a, 1),
                     'distance_m': round(dist, 1), 'end_error_m': round(float(err[-1]), 3),
                     'end_horizontal_m': round(float(herr[-1]), 3),
                     'max_error_m': round(float(err.max()), 3),
                     'end_error_per_100m': round(float(err[-1]) / max(dist, 1e-6) * 100, 3)})
    if not rows:
        return {'outages': []}
    return {'outages': rows,
            'mean_end_error_m': round(float(np.mean([r['end_error_m'] for r in rows])), 3),
            'max_error_m': round(float(np.max([r['max_error_m'] for r in rows])), 3),
            'mean_end_error_per_100m': round(float(np.mean([r['end_error_per_100m']
                                                            for r in rows])), 3)}


def absolute_error(kf_t, poses, t_bi, lever_gt_i, gt, gt_yaw, windows):
    """Unaligned error against an independent reference, over keyframes inside windows."""
    ref = fi.interpolate_positions(*gt, kf_t)
    m = fi.in_windows(kf_t, windows) & np.isfinite(ref).all(axis=1)
    if not m.any():
        return None
    d = np.stack([p[:3, 3] + p[:3, :3] @ lever_gt_i for p in poses])[m] - ref[m]
    yaw = np.array([fi.heading_of_base(p[:3, :3], t_bi) for p in poses])[m]
    e_yaw = (yaw - np.interp(kf_t[m], gt[0], gt_yaw) + np.pi) % (2 * np.pi) - np.pi
    h = np.linalg.norm(d[:, :2], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    return {'keyframes': int(m.sum()), 'horizontal_rms_m': round(float(np.sqrt(np.mean(h ** 2))), 3),
            'horizontal_max_m': round(float(h.max()), 3),
            'lateral_rms_m': round(float(np.sqrt(np.mean((-s * d[:, 0] + c * d[:, 1]) ** 2))), 3),
            'lateral_max_m': round(float(np.abs(-s * d[:, 0] + c * d[:, 1]).max()), 3),
            'vertical_rms_m': round(float(np.sqrt(np.mean(d[:, 2] ** 2))), 3),
            'heading_rms_deg': round(float(np.degrees(np.sqrt(np.mean(e_yaw ** 2)))), 3)}


def write_outputs(run_dir, profile, kf_ns, causal, smoothed, t_bi, imu):
    out = run_dir / 'estimator'
    out.mkdir(parents=True, exist_ok=True)
    poses = np.stack([c[0] for c in causal])
    rots = poses[:, :3, :3]
    lin, ang, cov = [], [], []
    for (pose, vel, bias_g, marg), t in zip(causal, kf_ns * 1e-9):
        rot = pose[:3, :3]
        lin.append(rot.T @ vel)
        i = min(int(np.searchsorted(imu.t, t)), len(imu.t) - 1)
        ang.append(imu.gyr[i] - bias_g)
        # GTSAM marginal [rot, trans] (body, right) -> [position in W, orientation in I].
        j = np.zeros((6, 6))
        j[:3, 3:] = rot
        j[3:, :3] = np.eye(3)
        c = j @ marg @ j.T
        cov.append(0.5 * (c + c.T))
    traj = SimpleNamespace(
        stamps_ns=kf_ns, position=poses[:, :3, 3], linear_velocity=np.array(lin),
        orientation_xyzw=np.stack([rot_to_quat(r) for r in rots]), angular_velocity=np.array(ang),
        pose_covariance=np.array(cov),
        twist_covariance=np.diag([profile['output']['linear_velocity_sigma_mps'] ** 2] * 3
                                 + [profile['output']['angular_velocity_sigma_radps'] ** 2] * 3))
    write_odometry_bag(out / 'odom', profile['output']['odom_topic'], traj,
                       world_frame='fusion_world', child_frame='imu')
    t_ib = fi.inverse(t_bi)
    with open(run_dir / 'estimate_smoothed_base.tum', 'w') as f:
        for stamp, p in zip(kf_ns, smoothed):
            base = p @ t_ib
            q = rot_to_quat(base[:3, :3])
            f.write(f'{stamp * 1e-9:.9f} ' + ' '.join(f'{v:.6f}' for v in base[:3, 3])
                    + ' ' + ' '.join(f'{v:.9f}' for v in q) + '\n')
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--visual-run', required=True,
                        help='bench run with estimator/relative_motion.npz or .csv')
    parser.add_argument('--sensor-bag', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--platform', required=True)
    parser.add_argument('--calibration-dir', required=True, help='has kalibr_imu_chain.yaml')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--gnss', choices=('none', 'outages', 'always'),
                        help='override the profile gnss.mode')
    args = parser.parse_args()
    try:
        profile = yaml.safe_load(Path(args.profile).read_text())
        if profile.get('fusion') != 'gtsam':
            raise DatasetError(f'{args.profile} is not a gtsam fusion profile')
        gnss_mode = args.gnss or profile['gnss']['mode']
        profile['gnss']['mode'] = gnss_mode
        run_dir = Path(args.run_dir).resolve()
        (run_dir / 'estimator_config').mkdir(parents=True, exist_ok=True)
        (run_dir / 'estimator_config' / 'fusion.yaml').write_text(
            yaml.safe_dump(profile, sort_keys=False))
        kal = _read_sensor_yaml(Path(args.calibration_dir) / 'kalibr_imu_chain.yaml')['imu0']
        imu_noise = {'acc_n': float(kal['accelerometer_noise_density']),
                     'gyr_n': float(kal['gyroscope_noise_density']),
                     'acc_w': float(kal['accelerometer_random_walk']),
                     'gyr_w': float(kal['gyroscope_random_walk'])}
        imu_noise.update(profile['imu'].get('noise_override') or {})
        imu, wheel = fi.read_sensor_bag(args.sensor_bag)
        ds = yaml.safe_load(Path(args.dataset).read_text())
        gt = fi.read_tum_positions(Path(args.dataset).parent / ds['ground_truth'])
        t_bi = fi.base_from_imu(args.platform)
        lever_gt = fi.antenna_in_base(args.dataset)
        gnss, lever_b, independent = fi.read_gnss(args.dataset, gt, lever_gt)
        rel = fi.load_relative_motion(args.visual_run)
        kf_ns, causal, smoothed, _, on_windows, outages, info = run(
            profile, rel, imu, wheel, gnss, t_bi, lever_b, imu_noise, gnss_mode)
        t_ib = fi.inverse(t_bi)
        lever_gt_i = t_ib[:3, :3] @ lever_gt + t_ib[:3, 3]
        poses = write_outputs(run_dir, profile, kf_ns, causal, smoothed, t_bi, imu)
        kf_t = kf_ns * 1e-9
        info['imu_noise'] = imu_noise
        info['output_period_s_median'] = round(float(np.median(np.diff(kf_t))), 4)
        if gnss_mode == 'outages':
            info['causal_outage_drift'] = outage_drift(kf_t, poses, lever_gt_i, gt, outages)
            info['smoothed_outage_drift'] = outage_drift(kf_t, smoothed, lever_gt_i, gt, outages)
        info['gnss_independent_of_ground_truth'] = independent
        if independent and gnss_mode != 'none' and ds.get('ground_truth_has_orientation'):
            q = np.loadtxt(Path(args.dataset).parent / ds['ground_truth'])[:, 4:8]
            gt_yaw = np.unwrap([fi.yaw_of_quat(v) for v in q])
            for name, traj in (('causal', poses), ('smoothed', smoothed)):
                info[f'{name}_absolute_error'] = {
                    k: absolute_error(kf_t, traj, t_bi, lever_gt_i, gt, gt_yaw, w)
                    for k, w in (('gnss_on', on_windows), ('gnss_off', outages))}
        info['visual_motions_invalid'] = int(np.sum(~rel['valid']))
        info['odometry_written'] = len(kf_ns)
        info['initialized'] = True
        (run_dir / 'estimator' / 'fusion_summary.json').write_text(json.dumps(info, indent=2))
    except (DatasetError, KeyError, ValueError, OSError) as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    drift = info.get('causal_outage_drift', {})
    print(f'gtsam_fusion: {info["keyframes"]} keyframes, factors {info["factors"]}, '
          f'{info["ms_per_keyframe"]} ms per keyframe'
          + (f'; outages: mean end error {drift.get("mean_end_error_m")} m, '
             f'max {drift.get("max_error_m")} m' if drift else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
