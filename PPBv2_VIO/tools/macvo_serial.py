#!/opt/macvo-venv/bin/python
"""Offline (serial) MAC-VO run on a /vio/* bag: the counterpart of openvins_serial.

MAC-VO (CMU AirLab, https://github.com/MAC-VO/MAC-VO, MIT) is learned stereo visual
odometry with a metrics-aware covariance on every match. It needs a CUDA GPU, so this
runs in the GPU image (docker/Dockerfile.gpu), not on the laptop.

    macvo_serial.py --profile <run>/profile.yaml --bag <bag> \
        --calibration-dir /data/rosario_v1/sequence02/openvins \
        --platform /data/rosario_v1/sequence02/platform.yaml --run-dir <run>

Reads stereo pairs straight from the bag (nothing can be dropped), rectifies them from
the rig calibration, feeds every pair to MAC-VO and writes, under <run>/estimator/:

    odom/                 nav_msgs/Odometry of the IMU frame (profile: output.odom_topic),
                          the input of tools/offline_adapter.py, as openvins_serial writes
    timing.csv            stamp_s,process_s per frame (GPU-synchronized wall time)
    macvo_poses.npy       raw MAC-VO output [stamp_ns, x, y, z, qx, qy, qz, qw] per frame
                          (first-camera frame, NED camera axes)
    macvo_pose_info.npy   (N, 2, 6, 6) [robust, plain] information of each solved pose from
                          TwoFrame_PGO_Cov (tools/macvo_ext.py); NaN where none
    relative_motion.npz   the frame-to-frame IMU motions with MAC-VO's covariance: the
                          visual between-factors of the factor graph (see below)
    serial_summary.json   counts, rectified intrinsics, lost frames, peak VRAM
and <run>/estimator_config/macvo.yaml, the exact MAC-VO configuration used.

    --from-poses <macvo_poses.npy>   skip MAC-VO and redo only the frame conversion
                                     (no GPU needed)

relative_motion.npz (k = 1..N-1, IMU frame I):
    from_ns, to_ns        stamps of frames k-1 and k
    pose                  (N-1, 4, 4) T_Ik-1Ik
    covariance            (N-1, 6, 6) GTSAM Pose3 order [rotation, translation], right
                          perturbation: T_true = T Exp(xi), as a gtsam BetweenFactorPose3

relative_motion.npz is written whenever the optimizer is TwoFrame_PGO_Cov. Pose covariance
in odom/ is MAC-VO's, chained, only when the profile says `covariance.source: macvo`;
otherwise (and always for twist) a placeholder. See ppb_vio.lib.macvo_frames.
Exit: 0 ok, 1 error, 3 fewer than two poses (never tracked).
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'ppb_vio'))
from ppb_vio.lib.macvo_frames import (  # noqa: E402
    apply_overrides, gtsam_order, inverse, macvo_to_imu_trajectory, PlaceholderCovariance,
    transform)
from ppb_vio.lib.transforms import quat_to_rot  # noqa: E402
from ppb_vio_tools.euroc import DatasetError  # noqa: E402
from ppb_vio_tools.macvo_io import (  # noqa: E402
    read_rig, rectify, stereo_pairs, write_odometry_bag)

DEFAULT_MACVO_ROOT = '/opt/vio/macvo'
INFO_KINDS = ('robust', 'plain')     # order of macvo_pose_info.npy's second axis


def covariance_settings(profile):
    """Profile `covariance:` -> (placeholder, source, information kind, scale)."""
    cfg = dict(profile.get('covariance') or {})
    source = cfg.pop('source', 'placeholder')
    kind = cfg.pop('macvo_information', 'robust')
    scale = float(cfg.pop('macvo_scale', 1.0))
    if source not in ('macvo', 'placeholder') or kind not in INFO_KINDS or not scale > 0:
        raise ValueError(f'covariance: source {source!r}, macvo_information {kind!r}, '
                         f'macvo_scale {scale} (macvo|placeholder, robust|plain, > 0)')
    return PlaceholderCovariance(**cfg), source, kind, scale


def base_from_imu(platform_path):
    params = yaml.safe_load(Path(platform_path).read_text())['vio_odom_adapter']['ros__parameters']
    quat = np.asarray(params['imu_in_base_quat_xyzw'], dtype=float)
    return transform(quat_to_rot(quat / np.linalg.norm(quat)), params['imu_in_base_xyz'])


def run_macvo(profile, rect, bag, run_dir, macvo_root, max_frames):
    """Feed the bag to MAC-VO.

    Returns (stamps_ns, poses (N, 7), timing rows, info, pose information (N, 2, 6, 6) or
    None when the optimizer does not export it)."""
    macvo_root = Path(macvo_root).resolve()
    if not (macvo_root / 'Odometry' / 'MACVO.py').is_file():
        raise DatasetError(f'MAC-VO not found at {macvo_root} (docker/Dockerfile.gpu)')
    # MAC-VO resolves its modules, `!include`d configs and ./Model weights from its root.
    os.chdir(macvo_root)
    sys.path.insert(0, str(macvo_root))
    import pypose as pp
    import torch
    from DataLoader import SmartResizeFrame, StereoData, StereoFrame
    from Odometry.MACVO import MACVO
    import macvo_ext  # noqa: F401  registers SpreadCovSelector_NoDepth, TwoFrame_PGO_Cov
    from Utility.Config import asNamespace, load_config
    from Utility.Timer import Timer

    _, upstream = load_config(macvo_root / profile['upstream']['config'])
    odometry = apply_overrides(upstream['Odometry'], profile.get('overrides') or {})
    cfg_dir = Path(run_dir) / 'estimator_config'
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / 'macvo.yaml').write_text(yaml.safe_dump(
        {'upstream_config': profile['upstream']['config'], 'Odometry': odometry,
         'rectification': rect.report(), 'input': profile['input']}, sort_keys=False))

    Timer.setup(active=False)
    system = MACVO[StereoFrame].from_config(asNamespace({'Odometry': odometry}))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    resize = profile['input'].get('resize')
    resize_fn = SmartResizeFrame({'height': int(resize['height']), 'width': int(resize['width']),
                                  'interp': 'bilinear'}) if resize else None
    stride = int(profile['input'].get('frame_stride', 1))
    k = torch.tensor(rect.k, dtype=torch.float).unsqueeze(0)
    baseline = torch.tensor([rect.baseline_m], dtype=torch.float)

    def tensor(image):
        return torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0) / 255.

    stamps, timing, stats = [], [], {}
    for index, (stamp, left, right) in enumerate(stereo_pairs(
            bag, profile['input']['left_topic'], profile['input']['right_topic'], stats)):
        if index % stride:
            continue
        if max_frames and len(stamps) >= max_frames:
            break
        left, right = rect.apply(left, right)
        frame = StereoFrame(idx=[len(stamps)], time_ns=[stamp], stereo=StereoData(
            T_BS=pp.identity_SE3(1, dtype=torch.float64), K=k.clone(), baseline=baseline.clone(),
            time_ns=[stamp], height=left.shape[0], width=left.shape[1],
            imageL=tensor(left), imageR=tensor(right)))
        if resize_fn is not None:
            frame = resize_fn(frame)
        t0 = time.perf_counter()
        system.run(frame)
        if cuda:
            torch.cuda.synchronize()
        timing.append((stamp * 1e-9, time.perf_counter() - t0))
        stamps.append(stamp)
        if len(stamps) % 100 == 0:
            print(f'  {len(stamps)} frames, last {timing[-1][1] * 1e3:.0f} ms', flush=True)
    system.terminate()

    frames = system.get_map().frames
    poses = frames.data['pose'].tensor.detach().cpu().numpy().astype(float)
    lost = int(frames.data['need_interp'].tensor.sum().item())
    if len(poses) != len(stamps):
        raise DatasetError(f'MAC-VO returned {len(poses)} poses for {len(stamps)} frames')
    pose_info = None
    if hasattr(system.Optimizer, 'pose_information'):
        pose_info = np.full((len(stamps), len(INFO_KINDS), 6, 6), np.nan)
        for k, pair in system.Optimizer.pose_information.items():
            if 0 <= k < len(stamps):
                pose_info[k] = np.stack(pair)
    info = {'input': stats, 'frames_processed': len(stamps), 'frames_interpolated': lost,
            'device': 'cuda' if cuda else 'cpu',
            'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else None}
    return np.asarray(stamps, dtype=np.int64), poses, timing, info, pose_info


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', required=True, help='macvo estimator profile YAML')
    parser.add_argument('--bag', help='input bag with the /vio/* camera topics')
    parser.add_argument('--calibration-dir', required=True, help='has kalibr_imucam_chain.yaml')
    parser.add_argument('--platform', required=True, help='platform YAML (base_link -> imu)')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--macvo-root', default=os.environ.get('MACVO_ROOT', DEFAULT_MACVO_ROOT))
    parser.add_argument('--max-frames', type=int, default=0, help='stop early (smoke test)')
    parser.add_argument('--from-poses', help='existing macvo_poses.npy; skips MAC-VO')
    args = parser.parse_args()

    profile = yaml.safe_load(Path(args.profile).read_text())
    if profile.get('estimator') != 'macvo':
        print(f'ERROR: {args.profile} is not a macvo profile', file=sys.stderr)
        return 1
    out = Path(args.run_dir).resolve() / 'estimator'
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    try:
        rig = read_rig(Path(args.calibration_dir).resolve())
        rect = rectify(rig, float(profile['input'].get('rectify_alpha', 0.0)))
        t_base_imu = base_from_imu(Path(args.platform).resolve())
        placeholder, cov_source, info_kind, info_scale = covariance_settings(profile)
        if args.from_poses:
            raw = np.load(Path(args.from_poses).resolve())
            stamps, poses, timing = raw[:, 0].astype(np.int64), raw[:, 1:8], []
            info = {'from_poses': str(args.from_poses)}
            saved_info = Path(args.from_poses).resolve().parent / 'macvo_pose_info.npy'
            pose_info = np.load(saved_info) if saved_info.is_file() else None
        else:
            if not args.bag:
                parser.error('--bag is required unless --from-poses is given')
            stamps, poses, timing, info, pose_info = run_macvo(
                profile, rect, Path(args.bag).resolve(), Path(args.run_dir).resolve(),
                args.macvo_root, args.max_frames)
            np.save(out / 'macvo_poses.npy',
                    np.concatenate([stamps[:, None].astype(np.float64), poses], axis=1))
            # float64 holds ns stamps only to ~256 ns; keep the exact integers alongside.
            np.save(out / 'macvo_stamps_ns.npy', stamps)
            if pose_info is not None:
                np.save(out / 'macvo_pose_info.npy', pose_info)
            with open(out / 'timing.csv', 'w') as f:
                f.write('stamp_s,process_s\n')
                f.writelines(f'{s:.9f},{p:.6f}\n' for s, p in timing)
        exact = out / 'macvo_stamps_ns.npy'
        if args.from_poses and (Path(args.from_poses).resolve().parent / exact.name).is_file():
            stamps = np.load(Path(args.from_poses).resolve().parent / exact.name)

        if cov_source == 'macvo' and pose_info is None:
            raise DatasetError('covariance.source is macvo but there is no MAC-VO pose '
                               'information (optimizer type TwoFrame_PGO_Cov?)')
        # Exported whenever the optimizer provides it; chained into odom/ only for source macvo.
        information = (pose_info[:, INFO_KINDS.index(info_kind)]
                       if pose_info is not None else None)
        summary = {'estimator': 'macvo', 'odometry_written': 0, 'initialized': len(stamps) >= 2,
                   'rectification': rect.report(),
                   'covariance': (f'MAC-VO two-frame information ({info_kind}) x {info_scale}, '
                                  'chained' if cov_source == 'macvo'
                                  else 'placeholder (not from MAC-VO)'),
                   'wall_seconds': None, **info}
        if len(stamps) >= 2:
            traj = macvo_to_imu_trajectory(stamps, poses, rig.t_imu_cam[0], rect.r_rect_left,
                                           t_base_imu, placeholder, information, info_scale,
                                           chain_information=cov_source == 'macvo')
            summary['odometry_written'] = write_odometry_bag(
                out / 'odom', profile['output']['odom_topic'], traj)
            summary['data_seconds'] = round(float(stamps[-1] - stamps[0]) * 1e-9, 3)
            summary['camera_path_m'] = round(float(traj.distance_m[-1]), 3)
            if traj.relative_covariance is not None:
                rel = traj.relative_covariance[1:]
                # covariance: raw MAC-VO x macvo_scale, NOT yet calibrated (see profile).
                np.savez(out / 'relative_motion.npz', from_ns=stamps[:-1], to_ns=stamps[1:],
                         pose=np.stack([inverse(a) @ b for a, b in
                                        zip(traj.poses[:-1], traj.poses[1:])]),
                         covariance=gtsam_order(rel))
                valid = pose_info[1:, INFO_KINDS.index(info_kind)]
                summary['relative_covariance'] = {
                    'pairs': len(rel),
                    'pairs_without_information': int(sum(
                        not np.isfinite(v).all() for v in valid)),
                    'translation_sigma_m_median': round(float(np.median(
                        np.sqrt(np.trace(rel[:, :3, :3], axis1=1, axis2=2)))), 5),
                    'rotation_sigma_deg_median': round(float(np.degrees(np.median(
                        np.sqrt(np.trace(rel[:, 3:, 3:], axis1=1, axis2=2))))), 4)}
            # Spacing of the frames MAC-VO was fed (input.frame_stride widens it); the bench
            # sizes the ground-truth interpolation window from it.
            summary['output_period_s_median'] = round(float(np.median(np.diff(stamps))) * 1e-9, 4)
        if timing:
            process = np.array([p for _, p in timing])
            summary['process_ms_median'] = round(float(np.median(process)) * 1e3, 2)
            summary['process_ms_p95'] = round(float(np.percentile(process, 95)) * 1e3, 2)
        summary['wall_seconds'] = round(time.time() - t_start, 1)
        (out / 'serial_summary.json').write_text(json.dumps(summary, indent=2))
    except (DatasetError, KeyError, ValueError) as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    print(f'macvo_serial: {summary["odometry_written"]} odometry messages'
          + (f', {summary["process_ms_median"]} ms median per frame' if timing else ''))
    return 0 if summary['initialized'] else 3


if __name__ == '__main__':
    sys.exit(main())
