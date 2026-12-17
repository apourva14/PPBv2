"""MAC-VO stereo visual odometry -> estimator IMU odometry (numpy only, no ROS, no torch).

MAC-VO (https://github.com/MAC-VO/MAC-VO) is stereo *visual* odometry: no IMU, no
gravity, no pose covariance. It reports the pose of the rectified left camera in the
frame of its first image, with "NED" camera axes N: x = optical axis (forward),
y = right, z = down. This module turns that into what vio_odom_adapter expects from
any estimator (see odom_conversion): the pose of the IMU frame I in a world W.

Frames
    C   raw left camera (cam0), optical axes: x right, y down, z forward
    Cr  rectified left camera; p_Cr = R_rect p_C (cv2.stereoRectify R1), same origin
    N   MAC-VO camera axes; p_N = roll(p_Cr, 1), i.e. p_Cr = R_OPTICAL_FROM_NED p_N
    I   IMU, B base_link (mounting from the platform file)
    W   base_link at the first image

    T_I_N  = [R_IC R_rect^T R_OPTICAL_FROM_NED | t_IC]
    T_W_Ik = T_B_I  T_I_N  (T_N0^-1 T_Nk)  T_I_N^-1

so the first base_link pose is the identity. W is gravity-aligned (the /vio/odom
contract) only as far as the robot stands level at the first image; a VO cannot know
gravity. The factor-graph stage estimates it from the IMU instead.

Covariance. MAC-VO's two-frame optimizer, extended in tools/macvo_ext.py
(TwoFrame_PGO_Cov), exports the 6x6 information H of each solved camera pose with the
previous frame held fixed, in pypose's convention: T_N0Nk_true = Exp(delta) T_N0Nk,
delta = [translation, rotation]. Its inverse is the uncertainty of the frame-to-frame
motion. With twists ordered [translation, rotation] and right perturbations,
    xi_N = Ad(T_N0Nk^-1) delta,   xi_I = Ad(T_I_N) xi_N
gives the covariance of the IMU motion T_Ik-1Ik (relative_pose_covariance): the noise of
a factor-graph between-factor (GTSAM orders it [rotation, translation]: gtsam_order).
Chained (accumulate_pose_covariance) it is the pose covariance on /vio/odom, in the
adapter's convention [position error in W, orientation error in I].
PlaceholderCovariance (distance-proportional, NOT a noise model) remains for runs
without the exported information.

Twist is not a MAC-VO output: finite differences of consecutive poses, expressed in I,
with a placeholder covariance.
"""

from dataclasses import dataclass

import numpy as np

from ppb_vio.lib.transforms import quat_to_rot, rot_to_quat, skew, so3_log

# p_optical = R_OPTICAL_FROM_NED @ p_ned  (optical: right, down, forward).
R_OPTICAL_FROM_NED = np.array([[0.0, 1.0, 0.0],
                               [0.0, 0.0, 1.0],
                               [1.0, 0.0, 0.0]])


def transform(rot, t):
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = t
    return m


def inverse(t_ab):
    rot, t = t_ab[:3, :3], t_ab[:3, 3]
    return transform(rot.T, -rot.T @ t)


def stereo_extrinsic(t_imu_cam0, t_imu_cam1):
    """(R, t) with p_cam1 = R p_cam0 + t, the convention of cv2.stereoRectify."""
    t_c1_c0 = inverse(np.asarray(t_imu_cam1, dtype=float)) @ np.asarray(t_imu_cam0, dtype=float)
    return t_c1_c0[:3, :3], t_c1_c0[:3, 3]


def imu_from_ned(t_imu_cam0, r_rect):
    """T_I_N: pose of MAC-VO's camera frame in the IMU frame.

    `t_imu_cam0`: 4x4 pose of the raw left camera in the IMU frame (OpenVINS T_imu_cam);
    `r_rect`: 3x3 rectifying rotation of the left camera (cv2.stereoRectify R1).
    """
    t_imu_cam0 = np.asarray(t_imu_cam0, dtype=float)
    rot = t_imu_cam0[:3, :3] @ np.asarray(r_rect, dtype=float).T @ R_OPTICAL_FROM_NED
    return transform(rot, t_imu_cam0[:3, 3])


def pose_matrices(poses_xyz_quat):
    """(N, 7) rows [x, y, z, qx, qy, qz, qw] (pypose SE3) -> (N, 4, 4)."""
    poses = np.asarray(poses_xyz_quat, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f'expected (N, 7) poses, got {poses.shape}')
    out = np.empty((len(poses), 4, 4))
    for k, row in enumerate(poses):
        norm = np.linalg.norm(row[3:])
        if not np.isfinite(row).all() or abs(norm - 1.0) > 1e-3:
            raise ValueError(f'pose {k} is not a finite unit-quaternion pose')
        out[k] = transform(quat_to_rot(row[3:] / norm), row[:3])
    return out


def imu_poses_in_world(t_n0_nk, t_imu_ned, t_base_imu):
    """MAC-VO camera poses (N, 4, 4) -> IMU poses T_W_I (N, 4, 4), W = first base_link."""
    t_n0_nk = np.asarray(t_n0_nk, dtype=float)
    first_inv = inverse(t_n0_nk[0])
    left = np.asarray(t_base_imu, dtype=float) @ np.asarray(t_imu_ned, dtype=float)
    right = inverse(np.asarray(t_imu_ned, dtype=float))
    return np.stack([left @ first_inv @ t @ right for t in t_n0_nk])


def finite_difference_twist(stamps_s, t_w_i):
    """Twist of the IMU frame expressed in I from consecutive poses: (v (N, 3), w (N, 3)).

    Backward differences; the first sample repeats the second. A single pose gives zeros.
    """
    stamps_s = np.asarray(stamps_s, dtype=float)
    n = len(stamps_s)
    v, w = np.zeros((n, 3)), np.zeros((n, 3))
    for k in range(1, n):
        dt = stamps_s[k] - stamps_s[k - 1]
        if dt <= 0.0:
            raise ValueError(f'stamps must increase (index {k})')
        rot_prev, rot = t_w_i[k - 1][:3, :3], t_w_i[k][:3, :3]
        v[k] = rot.T @ (t_w_i[k][:3, 3] - t_w_i[k - 1][:3, 3]) / dt
        w[k] = so3_log(rot_prev.T @ rot) / dt
    if n > 1:
        v[0], w[0] = v[1], w[1]
    return v, w


@dataclass(frozen=True)
class PlaceholderCovariance:
    """Uncertainty that grows with the distance driven. NOT estimated by MAC-VO."""

    position_sigma_floor_m: float = 0.05
    position_sigma_per_m: float = 0.02
    orientation_sigma_floor_deg: float = 0.5
    orientation_sigma_deg_per_m: float = 0.02
    linear_velocity_sigma_mps: float = 0.2
    angular_velocity_sigma_radps: float = 0.05

    def pose(self, distance_m):
        """6x6 [position in W, orientation error in I], the adapter's input convention."""
        sp = self.position_sigma_floor_m + self.position_sigma_per_m * distance_m
        so = np.radians(self.orientation_sigma_floor_deg
                        + self.orientation_sigma_deg_per_m * distance_m)
        return np.diag([sp ** 2] * 3 + [so ** 2] * 3)

    def twist(self):
        return np.diag([self.linear_velocity_sigma_mps ** 2] * 3
                       + [self.angular_velocity_sigma_radps ** 2] * 3)


def adjoint(t_ab):
    """6x6 adjoint of a 4x4 pose, twists ordered [translation, rotation]:
    T Exp(xi) T^-1 = Exp(Ad(T) xi)."""
    t_ab = np.asarray(t_ab, dtype=float)
    rot = t_ab[:3, :3]
    ad = np.zeros((6, 6))
    ad[:3, :3] = rot
    ad[:3, 3:] = skew(t_ab[:3, 3]) @ rot
    ad[3:, 3:] = rot
    return ad


def _symmetric(cov):
    return 0.5 * (cov + cov.T)


def relative_pose_covariance(information, t_n0_nk, t_imu_ned, scale=1.0):
    """MAC-VO two-frame information (N, 6, 6) -> covariance of each IMU motion T_Ik-1Ik.

    `information[k]`: H of camera pose k (pypose left perturbation in MAC-VO's world,
    [translation, rotation]), previous pose fixed; `t_n0_nk`: the raw MAC-VO poses it was
    computed at; `scale` multiplies the covariance. Returns (N, 6, 6), [translation,
    rotation], right perturbation in I_k: T_true = T Exp(xi). Row 0 (no motion yet) and
    rows whose information is missing or not positive definite are NaN.
    """
    information = np.asarray(information, dtype=float)
    t_n0_nk = np.asarray(t_n0_nk, dtype=float)
    if information.shape != (len(t_n0_nk), 6, 6):
        raise ValueError(f'information {information.shape} for {len(t_n0_nk)} poses')
    out = np.full((len(t_n0_nk), 6, 6), np.nan)
    ad_i_n = adjoint(t_imu_ned)
    for k in range(1, len(t_n0_nk)):
        info = _symmetric(information[k])
        if not np.isfinite(info).all() or np.linalg.eigvalsh(info)[0] <= 0.0:
            continue
        m = ad_i_n @ adjoint(inverse(t_n0_nk[k]))
        out[k] = scale * _symmetric(m @ np.linalg.inv(info) @ m.T)
    return out


def fill_missing_covariance(relative_cov, inflate=4.0):
    """Replace NaN rows after the first by `inflate` x the element-wise median of the valid
    ones (a conservative stand-in). Returns (filled copy, number replaced)."""
    rel = np.array(relative_cov, dtype=float)
    missing = [k for k in range(1, len(rel)) if not np.isfinite(rel[k]).all()]
    valid = [k for k in range(1, len(rel)) if k not in set(missing)]
    if missing and not valid:
        raise ValueError('no frame-to-frame covariance is valid')
    if missing:
        stand_in = inflate * np.median(rel[valid], axis=0)
        rel[missing] = _symmetric(stand_in)
    return rel, len(missing)


def accumulate_pose_covariance(relative_cov, t_w_i, initial_sigma=1e-3):
    """Chain frame-to-frame covariances into the pose covariance of every T_W_Ik.

    Right perturbation: Sigma_k = Ad(T_rel^-1) Sigma_k-1 Ad(T_rel^-1)^T + Sigma_rel,k.
    Returns (N, 6, 6) in the adapter convention [position error in W, orientation error
    in I]. The first pose gets `initial_sigma` (m, rad) on every axis.
    """
    t_w_i = np.asarray(t_w_i, dtype=float)
    sigma = np.eye(6) * initial_sigma ** 2
    out = np.empty((len(t_w_i), 6, 6))
    for k in range(len(t_w_i)):
        if k:
            a = adjoint(inverse(inverse(t_w_i[k - 1]) @ t_w_i[k]))
            sigma = _symmetric(a @ sigma @ a.T + relative_cov[k])
        j = np.eye(6)
        j[:3, :3] = t_w_i[k][:3, :3]
        out[k] = _symmetric(j @ sigma @ j.T)
    return out


def gtsam_order(cov):
    """[translation, rotation] -> GTSAM Pose3 tangent order [rotation, translation]."""
    idx = [3, 4, 5, 0, 1, 2]
    cov = np.asarray(cov, dtype=float)
    return cov[..., idx, :][..., :, idx]


@dataclass
class ImuTrajectory:
    stamps_ns: np.ndarray           # (N,) int64
    position: np.ndarray            # (N, 3) p_WI
    orientation_xyzw: np.ndarray    # (N, 4) R_WI
    linear_velocity: np.ndarray     # (N, 3) in I ("child")
    angular_velocity: np.ndarray    # (N, 3) in I
    pose_covariance: np.ndarray     # (N, 6, 6)
    twist_covariance: np.ndarray    # (6, 6)
    distance_m: np.ndarray          # (N,) path length of the camera
    poses: np.ndarray               # (N, 4, 4) T_W_I
    # (N, 6, 6) covariance of T_Ik-1Ik ([translation, rotation], right perturbation in
    # I_k; row 0 unused), or None with the placeholder.
    relative_covariance: np.ndarray | None = None


def macvo_to_imu_trajectory(stamps_ns, poses_xyz_quat, t_imu_cam0, r_rect, t_base_imu,
                            covariance=PlaceholderCovariance(), information=None,
                            information_scale=1.0, chain_information=True):
    """Everything above in one call: MAC-VO output -> the samples of the estimator
    odometry topic (IMU frame, twist in the child frame).

    With `information` (N, 6, 6) from TwoFrame_PGO_Cov, `relative_covariance` is filled
    and, if `chain_information`, the pose covariance is MAC-VO's (chained); otherwise
    `covariance` (placeholder) supplies it. Twist covariance is always the placeholder's."""
    stamps_ns = np.asarray(stamps_ns, dtype=np.int64)
    t_n0_nk = pose_matrices(poses_xyz_quat)
    if len(stamps_ns) != len(t_n0_nk):
        raise ValueError(f'{len(stamps_ns)} stamps for {len(t_n0_nk)} poses')
    if len(stamps_ns) > 1 and np.any(np.diff(stamps_ns) <= 0):
        raise ValueError('stamps must be strictly increasing')
    t_imu_ned = imu_from_ned(t_imu_cam0, r_rect)
    t_w_i = imu_poses_in_world(t_n0_nk, t_imu_ned, t_base_imu)
    v, w = finite_difference_twist(stamps_ns * 1e-9, t_w_i)
    steps = np.linalg.norm(np.diff(t_n0_nk[:, :3, 3], axis=0), axis=1)
    distance = np.concatenate([[0.0], np.cumsum(steps)])
    relative = None
    if information is not None:
        relative = relative_pose_covariance(information, t_n0_nk, t_imu_ned, information_scale)
        relative, _ = fill_missing_covariance(relative)
    if relative is not None and chain_information:
        pose_cov = accumulate_pose_covariance(relative, t_w_i)
    else:
        pose_cov = np.stack([covariance.pose(d) for d in distance])
    return ImuTrajectory(
        stamps_ns=stamps_ns,
        position=t_w_i[:, :3, 3].copy(),
        orientation_xyzw=np.stack([rot_to_quat(t[:3, :3]) for t in t_w_i]),
        linear_velocity=v, angular_velocity=w,
        pose_covariance=pose_cov,
        twist_covariance=covariance.twist(),
        distance_m=distance, poses=t_w_i, relative_covariance=relative)


def apply_overrides(config, overrides):
    """Set dotted keys in a nested dict (MAC-VO's Odometry config); every key must
    already exist, so a renamed upstream option fails loudly instead of being ignored."""
    for dotted, value in overrides.items():
        node = config
        parts = dotted.split('.')
        for i, part in enumerate(parts[:-1]):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f'override {dotted!r}: {".".join(parts[:i + 1])!r} not in '
                               'the upstream config')
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f'override {dotted!r}: not in the upstream config')
        node[parts[-1]] = value
    return config
