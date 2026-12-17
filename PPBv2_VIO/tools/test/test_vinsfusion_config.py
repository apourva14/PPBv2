"""Tests for the VINS-Fusion config generator (tools/vinsfusion_config.py)."""

from pathlib import Path
import re
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vinsfusion_config  # noqa: E402
from ppb_vio_tools.euroc import DatasetError  # noqa: E402
from ppb_vio_tools.macvo_io import StereoRig  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROFILE = REPO / 'src' / 'ppb_vio' / 'config' / 'estimators' / 'vinsfusion_rosario_v1.yaml'
T0 = np.array([[0.0, -1.0, 0.0, -0.03], [1.0, 0.0, 0.0, -0.08], [0.0, 0.0, 1.0, 0.03],
               [0.0, 0.0, 0.0, 1.0]])
T1 = T0.copy()
T1[:3, 3] = [-0.03, 0.04, 0.03]
RIG = StereoRig(672, 376,
                (np.array([[348.5, 0, 344.5], [0, 348.4, 188.8], [0, 0, 1.0]]),
                 np.array([[349.6, 0, 340.8], [0, 349.4, 206.1], [0, 0, 1.0]])),
                (np.array([-0.17, 0.027, -0.0004, 0.0005]),
                 np.array([-0.18, 0.028, -0.0001, -0.0001])),
                (T0, T1))
IMU = {'accelerometer_noise_density': 0.1, 'gyroscope_noise_density': 0.01,
       'accelerometer_random_walk': 0.001, 'gyroscope_random_walk': 0.0001}
TOPICS = {'imu': '/vio/imu', 'cam0': '/vio/cam0/image_raw', 'cam1': '/vio/cam1/image_raw'}


def parse_opencv_yaml(text):
    """Read OpenCV-style YAML in plain PyYAML (header and matrix tag removed)."""
    text = text.replace('%YAML:1.0', '').replace('!!opencv-matrix', '')
    return yaml.safe_load(text)


def render(profile=None):
    profile = profile or yaml.safe_load(PROFILE.read_text())
    return vinsfusion_config.render(profile, RIG, IMU, TOPICS, Path('/run/estimator'))


def test_rosario_profile_renders_a_complete_stereo_imu_config():
    files = render()
    assert set(files) == {'vins.yaml', 'cam0.yaml', 'cam1.yaml'}
    cfg = parse_opencv_yaml(files['vins.yaml'])
    assert cfg['imu'] == 1 and cfg['num_of_cam'] == 2 and cfg['multiple_thread'] == 0
    assert cfg['imu_topic'] == '/vio/imu' and cfg['image1_topic'] == '/vio/cam1/image_raw'
    assert (cfg['image_width'], cfg['image_height']) == (672, 376)
    assert cfg['acc_n'] == 0.1 and cfg['gyr_w'] == 0.0001
    assert cfg['estimate_extrinsic'] == 0 and cfg['estimate_td'] == 1
    assert cfg['output_path'] == '/run/estimator'
    assert cfg['ppb_odom_topic'] == '/vins/odomimu'
    assert cfg['ppb_cov_position_sigma_per_m'] == 0.02
    for name, t in (('body_T_cam0', T0), ('body_T_cam1', T1)):
        m = cfg[name]
        assert (m['rows'], m['cols'], m['dt']) == (4, 4, 'd')
        assert np.allclose(np.reshape(m['data'], (4, 4)), t)


def test_camera_files_are_camodocal_pinhole():
    cam1 = parse_opencv_yaml(render()['cam1.yaml'])
    assert cam1['model_type'] == 'PINHOLE' and cam1['image_width'] == 672
    assert cam1['projection_parameters'] == {'fx': 349.6, 'fy': 349.4, 'cx': 340.8, 'cy': 206.1}
    assert cam1['distortion_parameters']['k1'] == -0.18
    assert cam1['distortion_parameters']['p2'] == -0.0001


def test_profile_cannot_change_what_the_runner_needs():
    profile = yaml.safe_load(PROFILE.read_text())
    profile['settings']['multiple_thread'] = 1
    with pytest.raises(DatasetError):
        render(profile)
    profile = yaml.safe_load(PROFILE.read_text())
    profile['covariance']['sigma'] = 1.0
    with pytest.raises(DatasetError):
        render(profile)


def test_keys_are_unique():
    keys = re.findall(r'^(\w+):', render()['vins.yaml'], flags=re.M)
    assert len(keys) == len(set(keys))
