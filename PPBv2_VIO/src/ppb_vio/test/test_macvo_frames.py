import numpy as np
import pytest

from ppb_vio.lib.macvo_frames import (
    accumulate_pose_covariance, adjoint, apply_overrides, fill_missing_covariance,
    finite_difference_twist, gtsam_order, imu_from_ned, imu_poses_in_world, inverse,
    macvo_to_imu_trajectory, PlaceholderCovariance, pose_matrices, R_OPTICAL_FROM_NED,
    relative_pose_covariance, stereo_extrinsic, transform)
from ppb_vio.lib.odom_conversion import Extrinsic, ImuOdometry, imu_to_base
from ppb_vio.lib.transforms import quat_to_rot, rot_to_quat, so3_exp, so3_log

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


# --- MAC-VO covariance (TwoFrame_PGO_Cov information -> IMU covariances) ---------------

def se3_exp_first_order(xi):
    """Exp of a small twist [translation, rotation] (exact rotation, first-order translation)."""
    return transform(so3_exp(xi[3:]), xi[:3])


def right_error(t_nom, t_pert):
    """xi with t_pert ~= t_nom Exp(xi), to first order."""
    d = inverse(t_nom) @ t_pert
    return np.concatenate([d[:3, 3], so3_log(d[:3, :3])])


def random_pose(scale=1.0):
    return transform(so3_exp(RNG.normal(size=3)), scale * RNG.normal(size=3))


def random_spd(scale=1.0):
    a = RNG.normal(size=(6, 6))
    return scale * (a @ a.T + 6 * np.eye(6))


def test_adjoint_moves_a_twist_through_a_pose():
    t = random_pose(3.0)
    xi = 1e-7 * RNG.normal(size=6)
    lhs = t @ se3_exp_first_order(xi) @ inverse(t)
    rhs = se3_exp_first_order(adjoint(t) @ xi)
    assert np.allclose(lhs, rhs, atol=1e-12)


def test_relative_covariance_matches_the_pose_conversion_chain():
    # Perturb MAC-VO pose k the way pypose does (left, in MAC-VO's world), push it through
    # the real conversion, read the error of the IMU motion T_Ik-1Ik as a right
    # perturbation: the numeric Jacobian must reproduce relative_pose_covariance.
    r_rect = so3_exp([0.004, -0.003, 0.002])
    t_i_n = imu_from_ned(T_IMU_CAM0, r_rect)
    t_n = np.stack([random_pose(2.0) for _ in range(3)])
    info_w = np.stack([np.full((6, 6), np.nan)] + [random_spd() for _ in range(2)])
    rel = relative_pose_covariance(info_w, t_n, t_i_n, scale=2.0)
    assert np.isnan(rel[0]).all()
    nominal = imu_poses_in_world(t_n, t_i_n, T_BASE_IMU)
    eps = 1e-6
    for k in (1, 2):
        jac = np.zeros((6, 6))
        for j in range(6):
            delta = np.zeros(6)
            delta[j] = eps
            pert = t_n.copy()
            pert[k] = se3_exp_first_order(delta) @ t_n[k]
            t_w_i = imu_poses_in_world(pert, t_i_n, T_BASE_IMU)
            jac[:, j] = right_error(inverse(nominal[k - 1]) @ nominal[k],
                                    inverse(t_w_i[k - 1]) @ t_w_i[k]) / eps
        expected = 2.0 * jac @ np.linalg.inv(info_w[k]) @ jac.T
        assert np.allclose(rel[k], expected, rtol=1e-4, atol=1e-9)


def test_relative_covariance_skips_unusable_information():
    t_n = np.stack([np.eye(4)] * 3)
    info = np.stack([np.eye(6), -np.eye(6), np.full((6, 6), np.nan)])
    rel = relative_pose_covariance(info, t_n, np.eye(4))
    assert np.isnan(rel).all()
    with pytest.raises(ValueError):
        fill_missing_covariance(rel)
    good = np.stack([np.full((6, 6), np.nan), np.eye(6), np.full((6, 6), np.nan)])
    filled, n = fill_missing_covariance(good, inflate=4.0)
    assert n == 1 and np.allclose(filled[2], 4.0 * np.eye(6)) and np.isnan(filled[0]).all()


def test_accumulated_covariance_matches_a_perturbed_chain():
    # Chain of IMU poses T_k = T_k-1 D_k; perturb each D_k on the right and read the last
    # pose's error as [position in W, orientation in I], the adapter convention.
    steps = [transform(so3_exp(0.2 * RNG.normal(size=3)), RNG.normal(size=3)) for _ in range(3)]
    t_w_i = [random_pose(5.0)]
    for d in steps:
        t_w_i.append(t_w_i[-1] @ d)
    t_w_i = np.stack(t_w_i)
    rel = np.stack([np.full((6, 6), np.nan)] + [random_spd(1e-3) for _ in steps])
    sigma0 = 1e-3
    out = accumulate_pose_covariance(rel, t_w_i, initial_sigma=sigma0)

    def last_pose(perturbations):
        t = t_w_i[0] @ se3_exp_first_order(perturbations[0])
        for d, xi in zip(steps, perturbations[1:]):
            t = t @ d @ se3_exp_first_order(xi)
        return t

    eps = 1e-6
    expected = np.zeros((6, 6))
    nominal = t_w_i[-1]
    for k in range(len(t_w_i)):
        jac = np.zeros((6, 6))
        for j in range(6):
            pert = [np.zeros(6) for _ in t_w_i]
            pert[k][j] = eps
            t = last_pose(pert)
            jac[:3, j] = (t[:3, 3] - nominal[:3, 3]) / eps
            jac[3:, j] = so3_log(nominal[:3, :3].T @ t[:3, :3]) / eps
        cov_k = np.eye(6) * sigma0 ** 2 if k == 0 else rel[k]
        expected += jac @ cov_k @ jac.T
    assert np.allclose(out[-1], expected, rtol=1e-4, atol=1e-10)
    assert np.allclose(out[0], np.eye(6) * sigma0 ** 2)


def test_gtsam_order_puts_rotation_first():
    cov = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cov[0, 3] = cov[3, 0] = 0.5
    g = gtsam_order(cov)
    assert np.allclose(np.diag(g), [4.0, 5.0, 6.0, 1.0, 2.0, 3.0])
    assert g[3, 0] == 0.5 and g[0, 3] == 0.5


def test_trajectory_uses_macvo_information_when_given():
    stamps = (np.arange(5) * 66_666_667).astype(np.int64)
    poses = np.stack([pose_row(transform(np.eye(3), [k * 0.1, 0.0, 0.0])) for k in range(5)])
    info = np.stack([np.full((6, 6), np.nan)] + [np.eye(6) * 1e4] * 4)
    traj = macvo_to_imu_trajectory(stamps, poses, T_IMU_CAM0, np.eye(3), T_BASE_IMU,
                                   information=info)
    assert traj.relative_covariance.shape == (5, 6, 6)
    # Chained: position variance grows frame by frame.
    tr = [np.trace(c[:3, :3]) for c in traj.pose_covariance]
    assert all(b > a for a, b in zip(tr, tr[1:]))
    plain = macvo_to_imu_trajectory(stamps, poses, T_IMU_CAM0, np.eye(3), T_BASE_IMU)
    assert plain.relative_covariance is None
    # Exported but not chained: /vio/odom keeps the placeholder.
    kept = macvo_to_imu_trajectory(stamps, poses, T_IMU_CAM0, np.eye(3), T_BASE_IMU,
                                   information=info, chain_information=False)
    assert np.allclose(kept.relative_covariance[1:], traj.relative_covariance[1:])
    assert np.allclose(kept.pose_covariance, plain.pose_covariance)
