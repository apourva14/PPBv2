"""Tests for the ORB-SLAM3 settings generator (tools/orbslam3_config.py)."""

from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import orbslam3_config  # noqa: E402
from ppb_vio_tools.euroc import DatasetError  # noqa: E402
from ppb_vio_tools.macvo_io import StereoRig  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROFILE = REPO / 'src' / 'ppb_vio' / 'config' / 'estimators' / 'orbslam3_rosario_v1.yaml'
T0 = np.array([[0.0, -1.0, 0.0, -0.03], [1.0, 0.0, 0.0, -0.08], [0.0, 0.0, 1.0, 0.03],
               [0.0, 0.0, 0.0, 1.0]])
T1 = T0.copy()
T1[:3, 3] = [-0.03, 0.04, 0.03]   # 0.12 m along the IMU y axis = camera x axis
RIG = StereoRig(672, 376,
                (np.array([[348.5, 0, 344.5], [0, 348.4, 188.8], [0, 0, 1.0]]),
                 np.array([[349.6, 0, 340.8], [0, 349.4, 206.1], [0, 0, 1.0]])),
                (np.array([-0.17, 0.027, -0.0004, 0.0005]),
                 np.array([-0.18, 0.028, -0.0001, -0.0001])),
                (T0, T1))
IMU = {'accelerometer_noise_density': 0.1, 'gyroscope_noise_density': 0.01,
       'accelerometer_random_walk': 0.001, 'gyroscope_random_walk': 0.0001,
       'update_rate': 142.0}
TOPICS = {'imu': '/vio/imu', 'cam0': '/vio/cam0/image_raw', 'cam1': '/vio/cam1/image_raw'}


def parse_opencv_yaml(text):
    """Read OpenCV-style YAML in plain PyYAML (header and matrix tag removed)."""
    text = text.replace('%YAML:1.0', '').replace('!!opencv-matrix', '')
    return yaml.safe_load(text)


def load_profile():
    return yaml.safe_load(PROFILE.read_text())


def render(profile=None):
    return orbslam3_config.render(profile or load_profile(), RIG, IMU, TOPICS, 15)


def test_rosario_profile_renders_stereo_inertial_settings_with_loop_closing_off():
    cfg = parse_opencv_yaml(render())
    assert cfg['File.version'] == '1.0' and cfg['Camera.type'] == 'PinHole'
    assert cfg['loopClosing'] == 0
    assert (cfg['Camera.width'], cfg['Camera.height'], cfg['Camera.fps']) == (672, 376, 15)
    assert cfg['Camera1.fx'] == 348.5 and cfg['Camera2.cy'] == 206.1
    assert cfg['Camera1.k1'] == -0.17 and cfg['Camera2.p2'] == -0.0001
    assert cfg['IMU.NoiseGyro'] == 0.01 and cfg['IMU.AccWalk'] == 0.001
    assert cfg['IMU.Frequency'] == 142.0
    assert cfg['ORBextractor.nFeatures'] == 1200
    # Required by the parser even with the viewer off.
    assert 'Viewer.ViewpointF' in cfg
    assert cfg['ppb_odom_topic'] == '/orbslam3/odomimu'
    assert cfg['ppb_cam1_topic'] == '/vio/cam1/image_raw'
    assert cfg['ppb_pacing'] == 'local_mapping_idle'
    assert cfg['ppb_output_from'] == 'inertial_init'
    assert cfg['ppb_cov_position_sigma_per_m'] == 0.02


def test_extrinsics_are_right_camera_in_left_and_left_camera_in_imu():
    cfg = parse_opencv_yaml(render())
    t_b_c1 = np.reshape(cfg['IMU.T_b_c1']['data'], (4, 4))
    t_c1_c2 = np.reshape(cfg['Stereo.T_c1_c2']['data'], (4, 4))
    assert cfg['IMU.T_b_c1']['dt'] == 'f'
    assert np.allclose(t_b_c1, T0)
    assert np.allclose(T0 @ t_c1_c2, T1)
    # Right camera 0.12 m along the left camera's +x (the baseline ORB-SLAM3 reports).
    assert np.allclose(t_c1_c2[:3, 3], [0.12, 0.0, 0.0])


def test_integer_settings_are_written_as_integers():
    profile = load_profile()
    profile['settings']['ORBextractor.nFeatures'] = 1500.0
    text = render(profile)
    assert 'ORBextractor.nFeatures: 1500\n' in text
    profile['settings']['ORBextractor.nLevels'] = 7.5
    with pytest.raises(DatasetError):
        render(profile)


def test_profile_cannot_change_what_the_runner_or_rig_sets():
    for key in ('Camera.type', 'File.version', 'Camera.width'):
        profile = load_profile()
        profile['settings'][key] = 1
        with pytest.raises(DatasetError):
            render(profile)
    profile = load_profile()
    profile['runner']['pacing'] = 'fast'
    with pytest.raises(DatasetError):
        render(profile)
    profile = load_profile()
    profile['runner']['output_from'] = 'start'
    with pytest.raises(DatasetError):
        render(profile)
    profile = load_profile()
    profile['covariance']['sigma'] = 1.0
    with pytest.raises(DatasetError):
        render(profile)


def test_stereo_profile_needs_the_imu_mounting_and_differs_only_in_mode():
    stereo = yaml.safe_load(PROFILE.with_name('orbslam3_stereo_rosario_v1.yaml').read_text())
    with pytest.raises(DatasetError):
        render(stereo)
    mount = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    cfg = parse_opencv_yaml(orbslam3_config.render(stereo, RIG, IMU, TOPICS, 15, mount))
    assert cfg['ppb_mode'] == 'stereo' and cfg['ppb_relative_stride'] == 5
    assert np.allclose(np.reshape(cfg['ppb_R_base_imu']['data'], (3, 3)), mount)
    inertial = parse_opencv_yaml(render())
    assert inertial['ppb_mode'] == 'stereo_inertial'
    assert {k for k in inertial if cfg.get(k) != inertial[k]} == {'ppb_mode'}
