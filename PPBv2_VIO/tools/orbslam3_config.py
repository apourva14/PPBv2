#!/opt/vio-tools/bin/python
"""Write the ORB-SLAM3 (stereo-inertial or stereo) settings for one bench run (no ROS, no OpenCV).

    orbslam3_config.py --profile <run>/profile.yaml \
        --calibration-dir /data/rosario_v1/sequence02/openvins \
        --platform /data/rosario_v1/sequence02/platform.yaml --run-dir <run>

ORB-SLAM3 reads one OpenCV-YAML settings file (format "1.0"). It is generated from the
same Kalibr-format rig the other frontends use (the dataset's openvins/ folder:
kalibr_imucam_chain.yaml with the chained stereo extrinsic, kalibr_imu_chain.yaml with
the IMU noise and rate), with the profile's `settings:` on top. Both cameras are given
unrectified (PinHole + radtan) with Stereo.T_c1_c2, so ORB-SLAM3 rectifies them itself.
Writes <run>/estimator_config/orbslam3.yaml and prints its path, the entry config for
orbslam3_serial.

Keys only the runner reads are prefixed ppb_ (ORB-SLAM3 ignores keys it does not read).
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppb_vio_tools.euroc import _read_sensor_yaml, DatasetError  # noqa: E402
from ppb_vio_tools.fusion_inputs import base_from_imu  # noqa: E402
from ppb_vio_tools.macvo_io import read_rig  # noqa: E402

IMU_FILE = 'kalibr_imu_chain.yaml'
PLACEHOLDER_KEYS = ('position_sigma_floor_m', 'position_sigma_per_m',
                    'orientation_sigma_floor_deg', 'orientation_sigma_deg_per_m')
PACING = ('local_mapping_idle', 'realtime')
MODES = ('stereo_inertial', 'stereo')
OUTPUT_FROM = ('inertial_init', 'inertial_ba2')
# Settings the runner depends on; a profile must not change them.
FIXED = {'File.version': '1.0', 'Camera.type': 'PinHole'}
# Upstream EuRoC stereo-inertial values for what the rig does not determine. The viewer
# keys are required by the parser even with the viewer off.
DEFAULTS = {
    'loopClosing': 0,
    'Camera.RGB': 0,
    'Stereo.ThDepth': 60.0,
    'ORBextractor.nFeatures': 1200, 'ORBextractor.scaleFactor': 1.2,
    'ORBextractor.nLevels': 8, 'ORBextractor.iniThFAST': 20, 'ORBextractor.minThFAST': 7,
    'Viewer.KeyFrameSize': 0.05, 'Viewer.KeyFrameLineWidth': 1.0,
    'Viewer.GraphLineWidth': 0.9, 'Viewer.PointSize': 2.0, 'Viewer.CameraSize': 0.08,
    'Viewer.CameraLineWidth': 3.0, 'Viewer.ViewpointX': 0.0, 'Viewer.ViewpointY': -0.7,
    'Viewer.ViewpointZ': -1.8, 'Viewer.ViewpointF': 500.0, 'Viewer.imageViewScale': 1.0,
}
INT_KEYS = {'loopClosing', 'Camera.RGB', 'Camera.fps', 'Camera.width', 'Camera.height',
            'ORBextractor.nFeatures', 'ORBextractor.nLevels', 'ORBextractor.iniThFAST',
            'ORBextractor.minThFAST', 'IMU.InsertKFsWhenLost', 'IMU.fastInit',
            'ppb_relative_stride'}


def _scalar(key, value):
    if isinstance(value, str):
        return f'"{value}"'
    if key in INT_KEYS or isinstance(value, bool):
        if float(value) != int(value):
            raise DatasetError(f'{key} must be an integer, got {value}')
        return str(int(value))
    return repr(float(value))


def _matrix(name, mat):
    mat = np.asarray(mat, dtype=float)
    data = ', '.join(repr(float(v)) for v in mat.reshape(-1))
    return (f'{name}: !!opencv-matrix\n  rows: {mat.shape[0]}\n  cols: {mat.shape[1]}\n'
            f'  dt: f\n  data: [{data}]\n')


def render(profile, rig, imu, topics, fps, r_base_imu=None):
    """Text of orbslam3.yaml; r_base_imu (the IMU mounting) is needed in stereo mode."""
    settings = dict(profile.get('settings') or {})
    bad = sorted(set(settings) & (set(FIXED) | {'Camera.width', 'Camera.height'}))
    if bad:
        raise DatasetError(f'profile settings may not change {bad} (set by the rig/runner)')
    runner = dict(profile.get('runner') or {})
    unknown = sorted(set(runner) - {'pacing', 'playback_rate', 'output_from', 'mode', 'relative_stride'})
    if unknown:
        raise DatasetError(f'runner: unknown keys {unknown}')
    pacing = runner.get('pacing', 'local_mapping_idle')
    if pacing not in PACING:
        raise DatasetError(f'runner.pacing must be one of {PACING}, got {pacing!r}')
    output_from = runner.get('output_from', 'inertial_init')
    if output_from not in OUTPUT_FROM:
        raise DatasetError(f'runner.output_from must be one of {OUTPUT_FROM}, got {output_from!r}')
    mode = runner.get('mode', 'stereo_inertial')
    if mode not in MODES:
        raise DatasetError(f'runner.mode must be one of {MODES}, got {mode!r}')
    if mode == 'stereo' and r_base_imu is None:
        raise DatasetError('runner.mode stereo needs the IMU mounting (--platform)')
    stride = runner.get('relative_stride', 5)
    if int(stride) != stride or stride < 1:
        raise DatasetError(f'runner.relative_stride must be a positive integer, got {stride}')
    values = dict(FIXED)
    for i, name in ((0, 'Camera1'), (1, 'Camera2')):
        k, d = rig.k[i], rig.d[i]
        values.update({f'{name}.fx': k[0][0], f'{name}.fy': k[1][1],
                       f'{name}.cx': k[0][2], f'{name}.cy': k[1][2],
                       f'{name}.k1': d[0], f'{name}.k2': d[1],
                       f'{name}.p1': d[2], f'{name}.p2': d[3]})
    values.update({
        'Camera.width': rig.width, 'Camera.height': rig.height, 'Camera.fps': fps,
        # Kalibr densities are continuous-time, the convention ORB-SLAM3 uses too.
        'IMU.NoiseGyro': float(imu['gyroscope_noise_density']),
        'IMU.NoiseAcc': float(imu['accelerometer_noise_density']),
        'IMU.GyroWalk': float(imu['gyroscope_random_walk']),
        'IMU.AccWalk': float(imu['accelerometer_random_walk']),
        'IMU.Frequency': float(imu['update_rate']),
    })
    values.update(DEFAULTS)
    values.update(settings)
    cov = profile.get('covariance') or {}
    unknown = sorted(set(cov) - set(PLACEHOLDER_KEYS))
    if unknown:
        raise DatasetError(f'covariance: unknown keys {unknown}')
    ppb = {'ppb_odom_topic': profile['output']['odom_topic'], 'ppb_imu_topic': topics['imu'],
           'ppb_cam0_topic': topics['cam0'], 'ppb_cam1_topic': topics['cam1'],
           'ppb_pacing': pacing, 'ppb_playback_rate': float(runner.get('playback_rate', 1.0)),
           'ppb_output_from': output_from, 'ppb_mode': mode,
           'ppb_relative_stride': int(stride)}
    for key in PLACEHOLDER_KEYS:
        if key in cov:
            ppb[f'ppb_cov_{key}'] = float(cov[key])
    text = '%YAML:1.0\n# Generated by tools/orbslam3_config.py; do not edit.\n'
    text += ''.join(f'{k}: {_scalar(k, v)}\n' for k, v in values.items())
    text += ''.join(f'{k}: {_scalar(k, v)}\n' for k, v in ppb.items())
    # Camera 2 pose in camera 1 (left), and camera 1 pose in the IMU ("body") frame.
    t_c1_c2 = np.linalg.inv(rig.t_imu_cam[0]) @ rig.t_imu_cam[1]
    text += _matrix('Stereo.T_c1_c2', t_c1_c2) + _matrix('IMU.T_b_c1', rig.t_imu_cam[0])
    if r_base_imu is not None:
        text += _matrix('ppb_R_base_imu', r_base_imu)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--platform', help='platform.yaml (IMU mounting; stereo mode)')
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    try:
        profile = yaml.safe_load(Path(args.profile).read_text())
        if profile.get('estimator') != 'orbslam3':
            raise DatasetError(f'{args.profile} is not an orbslam3 profile')
        if 'fps' not in (profile.get('input') or {}):
            raise DatasetError(f'{args.profile}: input.fps (camera rate) is required')
        cal = Path(args.calibration_dir)
        rig = read_rig(cal)
        chain = _read_sensor_yaml(cal / 'kalibr_imucam_chain.yaml')
        imu = _read_sensor_yaml(cal / IMU_FILE)['imu0']
        topics = {'imu': imu['rostopic'], 'cam0': chain['cam0']['rostopic'],
                  'cam1': chain['cam1']['rostopic']}
        text = render(profile, rig, imu, topics, int(profile['input']['fps']),
                      base_from_imu(args.platform)[:3, :3] if args.platform else None)
        run_dir = Path(args.run_dir).resolve()
        out = run_dir / 'estimator_config'
        out.mkdir(parents=True, exist_ok=True)
        (run_dir / 'estimator').mkdir(parents=True, exist_ok=True)
        (out / 'orbslam3.yaml').write_text(text)
    except (DatasetError, KeyError, OSError) as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    print(out / 'orbslam3.yaml')
    return 0


if __name__ == '__main__':
    sys.exit(main())
