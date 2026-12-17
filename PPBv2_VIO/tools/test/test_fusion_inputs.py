"""Tests for the GTSAM fusion bench (inputs; the GNSS factor only where gtsam is installed)."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppb_vio_tools import fusion_inputs as fi  # noqa: E402
from ppb_vio_tools.euroc import DatasetError  # noqa: E402

HEADER = 'from_ns,to_ns,valid,tx,ty,tz,qx,qy,qz,qw\n'
T = [1514556846186000128, 1514556846511000001, 1514556846836000003]


def write(tmp_path, rows):
    (tmp_path / 'estimator').mkdir()
    (tmp_path / 'estimator' / 'relative_motion.csv').write_text(HEADER + rows)
    return tmp_path


def test_orbslam3_relative_motion_keeps_exact_stamps_and_valid_flags(tmp_path):
    h = np.sqrt(0.5)
    rel = fi.load_relative_motion(write(
        tmp_path, f'{T[0]},{T[1]},0,0,0,0,0,0,0,1\n{T[1]},{T[2]},1,0.4,0.1,0,0,0,{h},{h}\n'))
    assert rel['from_ns'].tolist() == T[:2] and rel['to_ns'].tolist() == T[1:]
    assert rel['valid'].tolist() == [False, True]
    assert np.allclose(rel['pose'][1][:3, 3], [0.4, 0.1, 0.0])
    assert np.allclose(rel['pose'][1][:3, 0], [0.0, 1.0, 0.0])   # 90 deg about z
    assert not rel['covariance'].any()


def test_broken_chain_and_missing_motion_are_errors(tmp_path):
    with pytest.raises(DatasetError):
        fi.load_relative_motion(tmp_path)
    with pytest.raises(DatasetError):
        fi.load_relative_motion(write(
            tmp_path, f'{T[0]},{T[1]},1,0,0,0,0,0,0,1\n{T[0]},{T[2]},1,0,0,0,0,0,0,1\n'))


def test_start_fix_outside_the_track_is_the_nearest_fix_not_nan():
    t, p = np.array([10.0, 10.2, 10.4]), np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    z, gap = fi.start_fix(t, p, 10.1)
    assert np.allclose(z, [0.5, 0, 0]) and gap == 0.0
    z, gap = fi.start_fix(t, p, 9.7)
    assert np.allclose(z, p[0]) and gap == pytest.approx(0.3)


def test_gnss_factor_jacobian_matches_gtsam_retract():
    gtsam = pytest.importorskip('gtsam')
    import gtsam_fusion
    lever, z = np.array([0.4, -0.2, 1.1]), np.array([1.0, 2.0, 3.0])
    pose = gtsam.Pose3(gtsam.Rot3.Ypr(0.7, -0.2, 0.1), np.array([1.5, 1.0, 2.0]))
    error = gtsam_fusion.gnss_error(lever, z)
    factor = gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(3), [1], error)

    def at(p):
        values = gtsam.Values()
        values.insert(1, p)
        return error(factor, values, None)
    values, jac = gtsam.Values(), [None]
    values.insert(1, pose)
    error(factor, values, jac)
    eps = 1e-6
    numeric = np.stack([(at(pose.retract(d)) - at(pose.retract(-d))) / (2 * eps)
                        for d in np.eye(6) * eps], axis=1)
    assert np.allclose(jac[0], numeric, atol=1e-6)


def test_gnss_is_the_ground_truth_unless_the_dataset_names_its_own_track(tmp_path):
    gt = (np.array([0.0, 1.0]), np.zeros((2, 3)))
    (tmp_path / 'dataset.yaml').write_text('ground_truth: gt.tum\n')
    (t, p, yaw), lever, independent = fi.read_gnss(tmp_path / 'dataset.yaml', gt, np.ones(3))
    assert t is gt[0] and p is gt[1] and yaw is None and not independent and lever[0] == 1.0
    h = np.sqrt(0.5)
    (tmp_path / 'gnss.tum').write_text(f'5.0 1 2 3 0 0 0 1\n6.0 2 2 3 0 0 {h} {h}\n')
    (tmp_path / 'dataset.yaml').write_text(
        'gnss: {track: gnss.tum, point_in_base: [0, 0, 1.7], has_heading: true}\n')
    (t, p, yaw), lever, independent = fi.read_gnss(tmp_path / 'dataset.yaml', gt, np.ones(3))
    assert independent and t.tolist() == [5.0, 6.0] and lever.tolist() == [0.0, 0.0, 1.7]
    assert np.allclose(yaw, [0.0, np.pi / 2])


def test_heading_factor_jacobian_matches_gtsam_retract():
    gtsam = pytest.importorskip('gtsam')
    import gtsam_fusion
    axis = np.array([0.8, 0.1, np.sqrt(1 - 0.65)])
    pose = gtsam.Pose3(gtsam.Rot3.Ypr(3.1, -0.2, 0.1), np.array([1.5, 1.0, 2.0]))
    factor = gtsam.CustomFactor(gtsam.noiseModel.Unit.Create(1), [1],
                                gtsam_fusion.heading_error(axis, -3.1))

    def at(p):
        values = gtsam.Values()
        values.insert(1, p)
        return factor.unwhitenedError(values)
    values = gtsam.Values()
    values.insert(1, pose)
    jac = factor.linearize(values).jacobian()[0]
    num = np.column_stack([(at(pose.retract(d)) - at(pose.retract(-d))) / 2e-6
                           for d in np.eye(6) * 1e-6])
    assert np.allclose(jac, num, atol=1e-6)
    assert abs(at(pose)[0]) < np.pi
