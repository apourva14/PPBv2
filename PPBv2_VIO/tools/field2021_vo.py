#!/usr/bin/env python3
"""Run stereo ORB-SLAM3 on the 2021-10-19 vineyard recording (folder of ZED B image pairs).

    field2021_vo.py --images raw/zedB --fb F_TIMES_B --fx FX --run-dir RUN [--profile P] [--start S --end E]

The recording has no raw IMU, so this is stereo only (ppb_mode stereo); the runner gets
gravity-only IMU records because it releases a pair once an IMU sample newer than it has
arrived, and does not use them. No calibration came with the recording: --fb (focal length
in pixels times baseline in metres, at the stored image size) is measured from the ZED's own
depth maps, --fx and the image centre are the assumptions. Writes <run>/relative_motion.csv
(left camera motion between consecutive pairs, optical frame) and <run>/states.csv.
"""
import argparse
import os
import pathlib
import struct
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ppb_vio_tools.euroc import CameraCalibration  # noqa: E402
from ppb_vio_tools.rig import RigCalibration, write_rig_outputs  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--images', required=True); ap.add_argument('--fb', type=float, required=True)
ap.add_argument('--fx', type=float, required=True); ap.add_argument('--run-dir', required=True)
ap.add_argument('--cx', type=float); ap.add_argument('--cy', type=float)
ap.add_argument('--dy', type=float, default=0.0, help='rows to shift the right image up')
ap.add_argument('--profile', default=str(pathlib.Path(__file__).resolve().parents[1]
                                         / 'src/ppb_vio/config/estimators/orbslam3_stereo_field2021.yaml'))
ap.add_argument('--start', type=float, default=0); ap.add_argument('--end', type=float, default=1e9)
a = ap.parse_args()
vio = pathlib.Path(__file__).resolve().parents[1]
run = pathlib.Path(a.run_dir); run.mkdir(parents=True, exist_ok=True)


def stamps(d):
    return {int(p.stem): p for p in sorted((pathlib.Path(a.images) / d).glob('*.png'))}


left, right = stamps('RGB_imgL'), stamps('RGB_imgR')
# The file names are save times: left and right of one pair differ by 40 ms typically and 340 ms
# at most, yet pairs match by order (checked on row alignment). The earlier time is used.
assert len(left) == len(right)
t0 = min(left)
pairs = [(min(k, r), left[k], right[r]) for k, r in zip(sorted(left), sorted(right))
         if a.start <= (k - t0) * 1e-9 <= a.end]
h, w = cv2.imread(str(pairs[0][1]), 0).shape
cx = (w - 1) / 2 if a.cx is None else a.cx
cy = (h - 1) / 2 if a.cy is None else a.cy
cam = CameraCalibration(w, h, a.fx, a.fx, cx, cy, 'radial-tangential', (0.0, 0.0, 0.0, 0.0), 1.5)
t1 = np.eye(4); t1[0, 3] = -a.fb / a.fx          # left-camera point in the right camera
noise = {'accelerometer_noise_density': 0.02, 'gyroscope_noise_density': 1e-3,
         'accelerometer_random_walk': 1e-3, 'gyroscope_random_walk': 5e-5}
write_rig_outputs(RigCalibration((cam, cam), (np.eye(4), t1), noise, 100.0, 1.5, (0.0, 0.0, 0.0),
                                 (0.0, 0.0, 0.0, 1.0)), run, 'Vineyard recording 2021-10-19, ZED B.')
cfg = subprocess.run([os.environ['VIO_TOOLS_PYTHON'], '-I', str(vio / 'tools/orbslam3_config.py'), '--profile', a.profile,
                      '--calibration-dir', str(run / 'openvins'), '--platform', str(run / 'platform.yaml'),
                      '--run-dir', str(run)], check=True, capture_output=True, text=True).stdout.strip()
ws = os.environ['ORBSLAM3_WS']
orb = subprocess.Popen(['bash', '-c', f'set +u; source {vio}/scripts/vio_env.sh orbslam3; exec {ws}/install/ppb_vio_orbslam3/lib/'
                        f'ppb_vio_orbslam3/orbslam3_serial {cfg} {ws}/src/ORB_SLAM3/Vocabulary/ORBvoc.txt - {run}/estimator'],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(run / 'orb.err', 'wb'))


def line():
    s = orb.stdout.readline().decode()
    if not s:
        sys.exit(f'ORB-SLAM3 stopped (exit {orb.wait()}); see {run}/orb.err')
    return s


while line() != 'READY\n':
    pass
rel, states = ['t0_ns,t1_ns,valid,x,y,z,qx,qy,qz,qw'], ['t_ns,state']
imu = lambda ns: b'I' + struct.pack('<q6d', ns, 0, -9.81, 0, 0, 0, 0)  # noqa: E731
shift = np.float32([[1, 0, 0], [0, 1, -a.dy]])
for n, (k, pl, pr) in enumerate(pairs):
    gl, gr = cv2.imread(str(pl), 0), cv2.imread(str(pr), 0)
    if a.dy:
        gr = cv2.warpAffine(gr, shift, (w, h))
    orb.stdin.write(imu(k - 1000) + b'S' + struct.pack('<qii', k, w, h) + gl.tobytes() + gr.tobytes() + imu(k + 1000))
    orb.stdin.flush()
    while True:
        s = line().split()
        if s[0] == 'REL':
            rel.append(s[1])
        elif s[0] == 'PAIR':
            states.append(f'{s[1]},{s[2]}')
            break
orb.stdin.close(); orb.stdout.read(); orb.wait()
(run / 'relative_motion.csv').write_text('\n'.join(rel) + '\n')
(run / 'states.csv').write_text('\n'.join(states) + '\n')
ok = sum(r.split(',')[2] == '1' for r in rel[1:])
print(f'{len(pairs)} pairs, {ok}/{len(rel) - 1} motions valid')
