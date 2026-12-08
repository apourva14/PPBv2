"""I/O around the MAC-VO runner that needs no GPU: stereo pairs from a /vio/* bag,
stereo rectification from the rig calibration, and the estimator odometry bag.

MAC-VO wants what a learned matcher was trained on: a rectified pinhole pair with one
intrinsic matrix and a baseline. The /vio/* contract carries raw (distorted) mono8
images plus the Kalibr-derived rig calibration, so rectification happens here, from the
same `kalibr_imucam_chain.yaml` the OpenVINS profile uses (including the chained stereo
extrinsic, see tools/README.md "Stereo calibration fix").
"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import get_typestore, Stores

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src' / 'ppb_vio'))
from ppb_vio.lib.macvo_frames import stereo_extrinsic  # noqa: E402
from ppb_vio_tools.euroc import _read_sensor_yaml, DatasetError  # noqa: E402

HUMBLE_BAG_VERSION = 8
PAIR_TIMEOUT_NS = 1_000_000_000
RIG_FILE = 'kalibr_imucam_chain.yaml'


@dataclass(frozen=True)
class StereoRig:
    width: int
    height: int
    k: tuple                # two 3x3 intrinsic matrices
    d: tuple                # two radtan distortion vectors (k1, k2, p1, p2)
    t_imu_cam: tuple        # two 4x4 camera poses in the IMU frame


def read_rig(calibration_dir):
    """Stereo rig from <calibration_dir>/kalibr_imucam_chain.yaml (OpenVINS layout)."""
    path = Path(calibration_dir) / RIG_FILE
    if not path.is_file():
        raise DatasetError(f'{path} not found (run the dataset loader / kalibr_to_openvins.py)')
    data = _read_sensor_yaml(path)
    ks, ds, ts, sizes = [], [], [], set()
    for name in ('cam0', 'cam1'):
        cam = data[name]
        if cam.get('camera_model') != 'pinhole' or cam.get('distortion_model') != 'radtan':
            raise DatasetError(f'{path}: {name} is {cam.get("camera_model")}/'
                               f'{cam.get("distortion_model")}; only pinhole/radtan is rectified')
        fx, fy, cx, cy = (float(v) for v in cam['intrinsics'])
        ks.append(np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]))
        ds.append(np.array(cam['distortion_coeffs'], dtype=float))
        ts.append(np.array(cam['T_imu_cam'], dtype=float))
        sizes.add(tuple(int(v) for v in cam['resolution']))
    if len(sizes) != 1:
        raise DatasetError(f'{path}: cameras have different resolutions {sizes}')
    width, height = sizes.pop()
    return StereoRig(width, height, tuple(ks), tuple(ds), tuple(ts))


@dataclass(frozen=True)
class Rectification:
    k: np.ndarray           # 3x3, shared by both rectified cameras
    baseline_m: float
    r_rect_left: np.ndarray   # p_rectified = r_rect_left @ p_cam0
    maps: tuple             # ((map_x, map_y) left, (map_x, map_y) right) for cv2.remap
    width: int
    height: int

    def apply(self, left, right):
        import cv2
        return (cv2.remap(left, *self.maps[0], cv2.INTER_LINEAR),
                cv2.remap(right, *self.maps[1], cv2.INTER_LINEAR))

    def report(self):
        return {'fx': float(self.k[0, 0]), 'fy': float(self.k[1, 1]), 'cx': float(self.k[0, 2]),
                'cy': float(self.k[1, 2]), 'baseline_m': self.baseline_m,
                'width': self.width, 'height': self.height,
                'r_rect_left': self.r_rect_left.tolist()}


def rectify(rig, alpha=0.0):
    """Rectification of the pair (cv2.stereoRectify, zero disparity at infinity).

    alpha = 0 keeps only pixels valid in both views (no black borders for the matcher).
    """
    import cv2
    size = (rig.width, rig.height)
    rot, t = stereo_extrinsic(rig.t_imu_cam[0], rig.t_imu_cam[1])
    r1, r2, p1, p2, *_ = cv2.stereoRectify(rig.k[0], rig.d[0], rig.k[1], rig.d[1], size, rot, t,
                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    if abs(p2[1, 3]) > 1e-9:
        raise DatasetError('vertical stereo rigs are not supported')
    baseline = -p2[0, 3] / p2[0, 0]
    if not 0.01 < baseline < 2.0:
        raise DatasetError(f'implausible stereo baseline {baseline:.4f} m '
                           '(is cam0 the left camera?)')
    maps = (cv2.initUndistortRectifyMap(rig.k[0], rig.d[0], r1, p1, size, cv2.CV_32FC1),
            cv2.initUndistortRectifyMap(rig.k[1], rig.d[1], r2, p2, size, cv2.CV_32FC1))
    return Rectification(p1[:3, :3].copy(), float(baseline), r1, maps, rig.width, rig.height)


def image_rgb(msg):
    """sensor_msgs/Image -> (H, W, 3) uint8 RGB. mono8 is replicated on three channels."""
    channels = {'mono8': 1, 'rgb8': 3, 'bgr8': 3}.get(msg.encoding)
    if channels is None:
        raise DatasetError(f'unsupported image encoding {msg.encoding!r}')
    rows = np.asarray(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    pixels = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if channels == 1:
        return np.repeat(pixels, 3, axis=2)
    return pixels[:, :, ::-1].copy() if msg.encoding == 'bgr8' else pixels.copy()


def stereo_pairs(bag, left_topic, right_topic, stats):
    """Yield (stamp_ns, left RGB, right RGB) for frames with identical header stamps
    (the /vio/* contract: hardware-triggered pairs). Counts go into `stats`."""
    topics = (left_topic, right_topic)
    stats.update({'left': 0, 'right': 0, 'pairs': 0, 'unpaired': 0})
    with AnyReader([Path(bag)]) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        if {c.topic for c in conns} != set(topics):
            raise DatasetError(f'{bag}: needs {topics}')
        pending = {}
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            side = topics.index(conn.topic)
            stats['left' if side == 0 else 'right'] += 1
            other = pending.pop(stamp, None)
            if other is None or other[0] == side:
                pending[stamp] = (side, image_rgb(msg))
            else:
                images = (image_rgb(msg), other[1]) if side == 0 else (other[1], image_rgb(msg))
                stats['pairs'] += 1
                yield stamp, images[0], images[1]
            for old in [s for s in pending if stamp - s > PAIR_TIMEOUT_NS]:
                del pending[old]
                stats['unpaired'] += 1
        stats['unpaired'] += len(pending)


def write_odometry_bag(path, topic, traj, world_frame='macvo_world', child_frame='imu'):
    """Write an ImuTrajectory (ppb_vio.lib.macvo_frames) as nav_msgs/Odometry, the same
    layout openvins_serial writes for tools/offline_adapter.py."""
    ts = get_typestore(Stores.ROS2_HUMBLE)
    t = ts.types
    twist_cov = np.asarray(traj.twist_covariance, dtype=float).reshape(-1)
    with Writer(Path(path), version=HUMBLE_BAG_VERSION,
                storage_plugin=StoragePlugin.MCAP) as writer:
        conn = writer.add_connection(topic, 'nav_msgs/msg/Odometry', typestore=ts)
        for k, stamp in enumerate(int(s) for s in traj.stamps_ns):
            header = t['std_msgs/msg/Header'](
                stamp=t['builtin_interfaces/msg/Time'](sec=stamp // 10**9, nanosec=stamp % 10**9),
                frame_id=world_frame)
            msg = t['nav_msgs/msg/Odometry'](
                header=header, child_frame_id=child_frame,
                pose=t['geometry_msgs/msg/PoseWithCovariance'](
                    pose=t['geometry_msgs/msg/Pose'](
                        position=t['geometry_msgs/msg/Point'](*traj.position[k].tolist()),
                        orientation=t['geometry_msgs/msg/Quaternion'](
                            *traj.orientation_xyzw[k].tolist())),
                    covariance=np.asarray(traj.pose_covariance[k], dtype=float).reshape(-1)),
                twist=t['geometry_msgs/msg/TwistWithCovariance'](
                    twist=t['geometry_msgs/msg/Twist'](
                        linear=t['geometry_msgs/msg/Vector3'](*traj.linear_velocity[k].tolist()),
                        angular=t['geometry_msgs/msg/Vector3'](*traj.angular_velocity[k].tolist())),
                    covariance=twist_cov))
            writer.write(conn, stamp, ts.serialize_cdr(msg, 'nav_msgs/msg/Odometry'))
    return len(traj.stamps_ns)
