import numpy as np
import pytest

from ppb_vio.lib.macvo_frames import (
    apply_overrides, finite_difference_twist, imu_from_ned, imu_poses_in_world, inverse,
    macvo_to_imu_trajectory, PlaceholderCovariance, pose_matrices, R_OPTICAL_FROM_NED,
    stereo_extrinsic, transform)
from ppb_vio.lib.odom_conversion import Extrinsic, ImuOdometry, imu_to_base
from ppb_vio.lib.transforms import quat_to_rot, rot_to_quat, so3_exp

RNG = np.random.default_rng(11)
# Rosario v1: camera pose in the IMU frame and the IMU mounting in base_link.
T_IMU_CAM0 = np.array([
    [0.00947144178097481, -0.9939081748565043, 0.10980360533244117, -0.0309500561305836],
    [0.9984567420628089, 0.0033909183804302634, -0.05543136207833295, -0.07713643370442838],
    [0.05472134884952663, 0.11015916496574472, 0.9924064350628417, 0.026512487799308242],
    [0.0, 0.0, 0.0, 1.0]])
T_BASE_IMU = transform(quat_to_rot(np.array([0.81281825, -0.00799763, 0.58239402, 0.00892938])),
                       [1.96, -0.017, 1.02])


def pose_row(t):
    return np.concatenate([t[:3, 3], rot_to_quat(t[:3, :3])])


def test_ned_axes_match_macvo_roll():
    # MAC-VO: p_ned = roll(p_optical, 1) = (forward, right, down).
    p_optical = np.array([1.0, 2.0, 3.0])            # right, down, forward
    p_ned = np.roll(p_optical, 1)
    assert np.allclose(p_ned, [3.0, 1.0, 2.0])
    assert np.allclose(R_OPTICAL_FROM_NED @ p_ned, p_optical)
    assert np.isclose(np.linalg.det(R_OPTICAL_FROM_NED), 1.0)


def test_stereo_extrinsic_is_cam0_in_cam1():
    t_imu_cam1 = T_IMU_CAM0 @ transform(np.eye(3), [0.12, 0.0, 0.0])   # cam1 0.12 m to the right
    rot, t = stereo_extrinsic(T_IMU_CAM0, t_imu_cam1)
    assert np.allclose(rot, np.eye(3), atol=1e-12)
    assert np.allclose(t, [-0.12, 0.0, 0.0], atol=1e-12)               # cv2: baseline = -t[0]


def test_first_base_pose_is_identity_and_forward_is_base_x():
    # A camera looking along base x, mounted on the base origin, drives 2 m forward.
    t_base_cam = transform(np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
                           [0.0, 0.0, 0.0])
    t_imu_cam0 = np.eye(4)                                              # IMU == camera
    t_i_n = imu_from_ned(t_imu_cam0, np.eye(3))
    forward = [transform(np.eye(3), [d, 0.0, 0.0]) for d in (0.0, 1.0, 2.0)]   # NED x = forward
    t_w_i = imu_poses_in_world(np.stack(forward), t_i_n, t_base_cam)
    base = [t @ inverse(t_base_cam) for t in t_w_i]
    assert np.allclose(base[0], np.eye(4), atol=1e-12)
    assert np.allclose(base[2][:3, 3], [2.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(base[2][:3, :3], np.eye(3), atol=1e-12)


def test_trajectory_recovers_a_known_base_motion_through_the_adapter():
    # Ground truth: base_link turns left about z while driving; build what MAC-VO would
    # report for the rectified left camera and check the adapter returns the base motion.
    r_rect = so3_exp([0.004, -0.003, 0.002])
    t_i_n = imu_from_ned(T_IMU_CAM0, r_rect)
    t_b_n = T_BASE_IMU @ t_i_n
    stamps = (np.arange(40) * 66_666_667 + 1_500_000_000_000_000_000).astype(np.int64)
    base, pose = [], np.eye(4)
    for _ in stamps:
        base.append(pose.copy())
        pose = pose @ transform(so3_exp([0.0, 0.0, 0.01]), [0.07, 0.0, 0.0])
    start = transform(so3_exp(RNG.normal(size=3)), RNG.normal(size=3))  # arbitrary MAC-VO origin
    macvo = np.stack([pose_row(start @ inverse(t_b_n) @ b @ t_b_n) for b in base])

    traj = macvo_to_imu_trajectory(stamps, macvo, T_IMU_CAM0, r_rect, T_BASE_IMU)
    extrinsic = Extrinsic(T_BASE_IMU[:3, :3], T_BASE_IMU[:3, 3])
    for k in (0, 1, 17, 39):
        out = imu_to_base(ImuOdometry(
            position=traj.position[k], orientation_xyzw=traj.orientation_xyzw[k],
            linear_velocity=traj.linear_velocity[k], angular_velocity=traj.angular_velocity[k],
            pose_covariance=traj.pose_covariance[k], twist_covariance=traj.twist_covariance),
            extrinsic, 'child')
        # 1e-6: the published Rosario extrinsics are orthonormal to ~1e-9 only.
        assert np.allclose(out.position, base[k][:3, 3], atol=1e-6)
        assert np.allclose(quat_to_rot(out.orientation_xyzw), base[k][:3, :3], atol=1e-6)
        assert np.allclose(out.angular_velocity, [0.0, 0.0, 0.01 / 0.066666667], atol=1e-6)
        # Backward difference of a constant-curvature arc: chord speed, mostly along base x.
        # (the lever arm to the IMU, 2 m away, turns the chord into a 0.1 % difference)
        assert out.linear_velocity[0] == pytest.approx(0.07 / 0.066666667, rel=5e-3)
        assert abs(out.linear_velocity[2]) < 1e-6
    assert traj.distance_m[-1] > 0.0


def test_finite_difference_twist_is_in_the_child_frame():
    yaw90 = so3_exp([0.0, 0.0, np.pi / 2])
    poses = np.stack([transform(yaw90, [0.0, 0.0, 0.0]), transform(yaw90, [0.0, 1.0, 0.0])])
    v, w = finite_difference_twist([0.0, 0.5], poses)
    assert np.allclose(v[1], [2.0, 0.0, 0.0], atol=1e-12)      # world +y is the body's +x
    assert np.allclose(v[0], v[1]) and np.allclose(w, 0.0)
    with pytest.raises(ValueError):
        finite_difference_twist([0.0, 0.0], poses)


def test_placeholder_covariance_grows_with_distance():
    cov = PlaceholderCovariance()
    near, far = cov.pose(0.0), cov.pose(100.0)
    assert np.isclose(np.sqrt(near[0, 0]), 0.05) and np.isclose(np.sqrt(far[0, 0]), 2.05)
    assert np.all(np.diag(far) > np.diag(near)) and np.allclose(far, far.T)
    assert np.all(np.linalg.eigvalsh(cov.twist()) > 0.0)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        pose_matrices(np.zeros((3, 6)))
    with pytest.raises(ValueError):
        pose_matrices(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]]))
    ok = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (2, 1))
    with pytest.raises(ValueError):
        macvo_to_imu_trajectory([5, 5], ok, T_IMU_CAM0, np.eye(3), T_BASE_IMU)
    with pytest.raises(ValueError):
        macvo_to_imu_trajectory([5], ok, T_IMU_CAM0, np.eye(3), T_BASE_IMU)


def test_apply_overrides_needs_existing_keys():
    cfg = {'args': {'mapping': True}, 'frontend': {'args': {'weight': './Model/x.pth'}}}
    apply_overrides(cfg, {'args.mapping': False, 'frontend.args.weight': '/data/x.pth'})
    assert cfg['args']['mapping'] is False and cfg['frontend']['args']['weight'] == '/data/x.pth'
    with pytest.raises(KeyError):
        apply_overrides(cfg, {'frontend.args.wieght': '/data/x.pth'})
    with pytest.raises(KeyError):
        apply_overrides(cfg, {'optimizer.args.device': 'cpu'})
