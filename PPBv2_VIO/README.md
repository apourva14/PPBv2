# PPBv2 VIO

Stereo visual-inertial odometry for the **PPBv2 Amiga**, running **OpenVINS on the Jetson AGX
Orin** (ROS 2 Humble). It is the first layer of the localization stack in
`PPBv2_Perception_Design.pdf` (repository root): VIO is one sensor behind a fixed
`/vio/odom` (+ covariance) and `/vio/status` contract, later fused with wheel odometry and
RTK by `robot_localization`, so the robot keeps localizing under canopy where RTK fails.

This folder is Stage 1 of that design (CPU only; GPU work comes after Stage 1 is proven on
the robot). Everything runs in Docker (arm64, the Orin's distro). Nothing here modifies
`PPBv2_Navigation/` or `PPBv2_Imaging/`, and nothing publishes `/robot/odom` or `/cmd_vel*`.

## Status (2026-10-26)

| Step toward the robot | State |
|---|---|
| OpenVINS (pinned `69488123`) in the arm64 Humble image; Orin overlay `docker/compose.robot.yaml` | done (Orin build not yet run) |
| `/vio/odom` adapter: IMU → `base_link`, covariance scaling, divergence health gate on `/vio/status` | done |
| PPBv2 OpenVINS profile (`openvins_ppbv2`) with ground-vehicle settings learned on field data | done |
| Calibration path: Kalibr + Allan variance → OpenVINS config + platform file (`kalibr_to_openvins.py`) | done, needs the robot's calibration |
| Live entry point on the Orin (`run_robot_vio.sh`) | done, dry-run with a replayed bag |
| Robot recording → scored dataset (`prepare_ppbv2.py`, RTK as ground truth) | done, needs robot recordings |
| Offline bench, stress suite, evaluation harness (EuRoC, Rosario v1 field data) | done |
| **Hardware**: navigation camera + IMU on the Amiga, its ROS 2 driver, calibration, recordings | not started (spec Tasks 5–7) |
| Measure OpenVINS compute on the Orin (`run_bench.sh` there) | not started (needs the Orin) |
| Fusion with wheel odometry + RTK (spec Tasks 3–4), live integration (Task 8) | not started |

## On the robot

### 1. Navigation camera driver: the `/vio/*` contract

The driver (chosen with the hardware) must publish:

| Topic | Type | Requirement |
|---|---|---|
| `/vio/cam0/image_raw`, `/vio/cam1/image_raw` | `sensor_msgs/Image` | mono8, stamp = exposure time, **identical stamps for a stereo pair** (hardware trigger) |
| `/vio/cam0/camera_info`, `/vio/cam1/camera_info` | `sensor_msgs/CameraInfo` | same resolution as the calibration |
| `/vio/imu` | `sensor_msgs/Imu` | raw gyro (rad/s) + accel (m/s²), `frame_id: imu_link`, `orientation_covariance[0] = -1`, ≥ ±16 g range, hardware-synchronized stamps |

### 2. Calibrate (spec Task 5)

Kalibr (stereo + camera–IMU) and Allan variance (IMU noise), then, with the IMU mounting
measured on the Amiga relative to `base_link` (the point `/robot/odom` reports: the
dual-antenna midpoint, `PPBv2_Navigation/HANDOFF.md`):

```bash
tools/kalibr_to_openvins.py --camchain camchain-imucam.yaml --imu imu.yaml \
    --imu-in-base-xyz X Y Z --imu-in-base-rpy-deg R P Y --camera-hz 30 \
    --out /data/calibration/ppbv2_<date>
```

Writes OpenVINS calibration files, `platform.yaml` (mounting, Amiga health limits: 2.5 m/s
horizontal, 0.5 m/s vertical, 4 m/s²; the navigation stack caps commands at 2.0 m/s), and
a report. It checks that the stereo pair is hardware-synchronized and that Kalibr's
camera–IMU extrinsics agree with its stereo extrinsic. A 0.29° disagreement in the
Rosario dataset's calibration made stereo VIO 11 % short; the tool flags and corrects it.

### 3. Run live on the Orin

```bash
cd PPBv2_VIO
docker compose -f docker/compose.yaml -f docker/compose.robot.yaml build      # BUILD_JOBS=6
docker compose -f docker/compose.yaml -f docker/compose.robot.yaml run --rm vio bash
/ppbv2_vio/scripts/build_ppb_vio.sh
/ppbv2_vio/scripts/run_robot_vio.sh --calibration /data/calibration/ppbv2_<date>
```

It refuses to start without a complete calibration, waits for the camera driver, and
records `/vio/odom` + `/vio/status` to `/data/robot_runs/`. DDS is localhost-only on domain 42
(imaging uses 77, navigation the default): nothing reaches the Pi 5 or the motors until
live integration (spec Task 8).

### 4. Record and evaluate (spec Task 7)

Record the camera, IMU and RTK pose together (clocks of the Orin and the Pi 5 synchronized
with chrony/PTP): `/vio/cam{0,1}/image_raw`, `/vio/cam{0,1}/camera_info`, `/vio/imu`,
`/robot/odom`, `/gps/fix`, `/gps/rtk_status_flag` (and `/wheel/odom` once it exists). Then:

```bash
tools/prepare_ppbv2.py /data/recordings/<bag> /data/calibration/ppbv2_<date> /data/ppbv2/<name>
scripts/run_bench.sh openvins ppbv2 <name>              # score against RTK
scripts/run_stress_suite.sh openvins ppbv2 <name>       # frame drop, jitter, blackout, ...
```

Run the bench on the Orin itself to get its real compute budget (per-update processing
time vs the camera period, reported by `evaluate_run.py`).

## Evidence before the hardware (datasets)

OpenVINS, offline bench (same code path as on the robot). ATE: position + yaw aligned, at
the point the ground truth tracks.

| Data | Result |
|---|---|
| EuRoC V1_01_easy (58 m, sanity) | 4.3 cm (live replay 3.9 cm: the bench is faithful) |
| Rosario v1 seq02 (320 m soybean field), wheel odometry alone | 4.42 m |
| Rosario v1 seq02, OpenVINS with the PPBv2 settings | **3.03 m** (healthy rows: 1.48 m over 139 m) |
| Stress (10 % frame drop, 5 ms jitter, 2 s blackout, 2 % IMU drop, mid-row start) | all initialize in 2.4 s, ~100 % coverage, ATE 1.9–3.1 m |
| Compute on this laptop (1 thread, 672×376) | 6.3 ms median / 8.9 ms p95 per update vs 65 ms frame period |

Lessons carried into the PPBv2 profile and tools:

1. **Hold the camera calibration fixed on a ground vehicle.** Online extrinsic calibration
   drifted the stereo baseline 0.120 → 0.170 m (scale ×1.43); planar motion cannot
   constrain it. (Conflicts with the spec's "seed online refinement", Requirement 6.)
2. **Check the stereo calibration's consistency** (see step 2 above).
3. **Initialization under motion** is supported (dynamic init, 5° threshold) for restarts
   while driving; Rosario's robot never stood still and VIO started in 2.4 s.
4. **Headland U-turns are where VIO fails** (slow, 180° turns): it loses height there in
   every run. The health gate flags it 2–3 s after onset, so fusion can drop VIO and coast
   on wheel odometry (Requirement 4).
5. **OpenVINS is overconfident on field data** (position NEES 44 vs 3 on Rosario). The
   adapter's `covariance_scale` must be calibrated from robot recordings before fusion
   (Requirement 5; `evaluate_run.py` reports a suggested value).
6. **Monocular is not an option**: at constant speed the scale is unobservable
   (Requirement 3). Stereo is required.
7. **Live replays on a loaded laptop drop IMU messages** and diverge the filter; the
   harness marks such runs INVALID. Scoring uses the offline bench.

Figures: `data/plots/` (`tools/plot_trajectories.py`). Tables: `data/bench/`
(`tools/bench_summary.py`).

## MAC-VO frontend (learned stereo VO, GPU): set up, not yet run

Crop rows are repetitive, and OpenVINS trusts every corner match equally. [MAC-VO](https://github.com/MAC-VO/MAC-VO)
(CMU AirLab, MIT, pinned `8683b532`) predicts a covariance for every match and uses it to
pick keypoints and to weight the pose solve, so ambiguous matches are dropped or
down-weighted instead of trusted. It is a second frontend behind the same bench, scored on
the same data as OpenVINS. Its weights are from TartanAir (synthetic); whether they hold
on a field is exactly what the first run measures.

It is stereo **visual** odometry: no IMU, no gravity, no loop closure, frame-to-frame only,
and it outputs no pose covariance. It is meant as the relative-motion sensor of the
IMU + VO + wheel + GPS factor graph (GTSAM, next stage), not as a replacement for fusion.

On the GPU machine (x86_64, NVIDIA, >= 6 GB VRAM, NVIDIA Container Toolkit):

```bash
cd PPBv2_VIO
scripts/fetch_macvo_models.sh                                  # 77 MB -> data/models/macvo
docker compose -f docker/compose.gpu.yaml build
docker compose -f docker/compose.gpu.yaml run --rm bench bash
MACVO_MAX_FRAMES=50 /ppbv2_vio/scripts/run_bench.sh macvo rosario_v1 sequence02_color --tag smoke
/ppbv2_vio/scripts/run_bench.sh macvo rosario_v1 sequence02_color  # wheel odometry alone: 4.4 m ATE
```

MAC-VO runs on the **colour** copy of a sequence (the network was trained on colour; the
`/vio/*` contract is mono8, so it is a separate folder), built from the same download:
`tools/prepare_rosario_v1.py 2 <download dir> data/rosario_v1/sequence02_color --color`.

Without Docker access on the GPU machine (our account on the lab workstation is not in the
`docker` group), install on the host instead. Same pinned versions, same bench script:

```bash
# copy to the GPU machine under ~/ppbv2: this repo (PPBv2-1/), MAC-VO at 8683b532 with
# submodules (macvo/), data/models/macvo, data/rosario_v1/sequence02_color
~/ppbv2/PPBv2-1/PPBv2_VIO/scripts/gpu_host_setup.sh            # PyPI + Hugging Face
source ~/ppbv2/PPBv2-1/PPBv2_VIO/scripts/gpu_host_env.sh
"$VIO_REPO/scripts/run_bench.sh" macvo rosario_v1 sequence02_color  # -> ~/ppbv2/data/runs
```

With no network on that machine, build a wheelhouse on the laptop
(`scripts/build_gpu_wheelhouse.sh <dir>`, ~5 GB, needs Docker), copy it over and pass
`--wheelhouse <dir>` to `gpu_host_setup.sh`.

The dataset folder (`data/rosario_v1/sequence02`: bag, `openvins/` calibration,
`platform.yaml`, ground truth) is copied from the laptop or rebuilt with the loader.
`tools/macvo_serial.py` reads stereo pairs from the bag, rectifies them from the rig
calibration, runs MAC-VO, and writes the same `estimator/odom` + `timing.csv` that
`openvins_serial` writes, so the adapter, health gate and scoring are shared. It also keeps
MAC-VO's raw poses (`estimator/macvo_poses.npy`); `--from-poses` redoes the frame conversion
from them without a GPU.

| Checked on the laptop (no GPU) | Result |
|---|---|
| Rectification on real Rosario pairs | row offset 15.8 px -> 0.00 px, baseline 0.1187 m |
| Frame conversion + bag + adapter + scoring, fed a stand-in trajectory | SE(3)-aligned ATE identical to its source (2.751 m) |
| Unit tests | `test_macvo_frames.py` |
| **Not checked** | the GPU image build (the host install is what ran, below) |

Measured on the GPU workstation (RTX 3050 8 GB, host install), Rosario v1 sequence02,
320 m. ATE is position+yaw aligned; RTE per 10 m. Run-to-run spread ~3%.

| Input | ATE | horizontal | RTE | note |
|---|---|---|---|---|
| grey, every frame | 13.4 m | 7.4 m | 2.35 m | heading drifts ~38 deg |
| grey, every 5th | 3.9 m | 3.4 m | 0.73 m | |
| colour, every 3rd | 5.8 m | 3.0 m | 0.94 m | |
| **colour, every 5th (default)** | **3.8 m** | **2.4 m** | **0.63 m** | |
| colour, every 5th, depth-aware selector | 10.2 m | 8.2 m | 1.56 m | paper's CovAwareSelector |
| colour, every 5th, covariance export | 3.7 m | 2.4 m | 0.62 m | same trajectory as default |
| colour, every 5th, spread selector (4x8) | 3.6 m | 2.6 m | 0.60 m | vertical -14%, horizontal +12% |
| wheel odometry alone | 4.4 m | | | |

Scale is right (path 322.9 m vs 320.2 m); the error is orientation drift, which grows with
the number of frame-to-frame steps, so fewer, wider-spaced pairs drift less: every frame
drifts ~38 deg in heading, every 5th stays within ~2 deg for most of the run and the rest
is pitch (-3 m to +7 m vertical). Keeping only near points with confident depth (the
depth-aware selector) removes the far points that hold rotation in crop rows. About 480 ms
per pair on the 3050, 1.1 GB VRAM peak. In the factor graph the IMU (gravity: pitch, roll)
and the dual-antenna RTK heading bound the remaining orientation drift.

Our MAC-VO additions live in `tools/macvo_ext.py` and are selected by name from the
profile; the pinned MAC-VO clone is not modified:

- `TwoFrame_PGO_Cov` (default): upstream's two-frame solve plus the information
  `sum w_i J_i^T W_i J_i` of each solved pose, from MAC-VO's per-match covariances and the
  solver's robust weights. `macvo_serial.py` turns it into the covariance of each IMU
  motion and writes `estimator/relative_motion.npz` (GTSAM order) for the factor graph.
  Raw, it is far too confident (~3 mm, 0.026 deg per pair; position NEES ~66000); the
  scale is calibrated in the factor-graph stage, so `/vio/odom` keeps the placeholder.
- `SpreadCovSelector_NoDepth` (optional): upstream's keypoint candidates picked evenly over
  a grid instead of at random. No clear gain on sequence02 (table), so not the default.

Known limits of this stage:

1. `/vio/odom` covariance and twist are **not** MAC-VO outputs: twist is a finite difference,
   covariance a distance-proportional placeholder (profile `covariance:`). Do not fuse with
   it. MAC-VO's own per-pair covariance is in `estimator/relative_motion.npz`, raw
   (uncalibrated, far too confident).
2. The world frame is `base_link` at the first image, gravity-aligned only if the robot
   starts level (0.2 m of ATE on sequence02 in the stand-in check). The factor graph takes
   gravity from the IMU.
3. Offline only: no live ROS node and no Orin build yet. Upstream reports 12.5 fps at
   480x640 on an RTX 6000 Ada; the Orin will be several times slower (`input.frame_stride`).
4. Colour comes from a separate `<sequence>_color` dataset folder; a mono8 bag still runs
   (replicated to three channels) but scores worse (table above).

## VINS-Fusion (comparison frontend)

VINS-Fusion (HKUST, GPL-3.0; ROS 2 port zinuok/VINS-Fusion-ROS2, pinned) is sparse corners +
IMU like OpenVINS, solved as a sliding-window optimization instead of a filter. It runs on
the same offline bench: `src/ppb_vio_vinsfusion/` (serial runner; compiles the port's
estimator sources, so the binary is GPL-3.0), `tools/vinsfusion_config.py` (VINS config
from the dataset's Kalibr rig), profile `vinsfusion_rosario_v1.yaml`. CPU only.

```bash
source PPBv2_VIO/scripts/gpu_host_env.sh            # sets VINSFUSION_WS
"$VIO_REPO/scripts/build_vinsfusion.sh"              # Ceres 2.1 + MCAP plugin + runner, ~2 min
"$VIO_REPO/scripts/run_bench.sh" vinsfusion rosario_v1 sequence02
```

Rosario v1 sequence02, 320 m, same scoring as above:

| Frontend | ATE | horizontal | RTE per 10 m | diverges | time per frame |
|---|---|---|---|---|---|
| OpenVINS (stereo + IMU) | 3.0 m | 1.8 m | 2.08 m | yes, 117 s | 8 ms, CPU |
| MAC-VO (stereo, colour, every 5th) | 3.7 m | 2.4 m | 0.62 m | no | 484 ms, RTX 3050 |
| VINS-Fusion (stereo + IMU, best of 6 settings) | 14.8 m | 14.2 m | 2.25 m | no | 45 ms, CPU |

VINS-Fusion keeps scale and never resets, but its heading drifts ~45 deg along the rows.

## ORB-SLAM3 stereo-inertial, loop closure off (comparison frontend)

ORB-SLAM3 (Univ. Zaragoza, GPL-3.0; UZ-SLAMLab/ORB_SLAM3, pinned) matches ORB features
against a local map with keyframe visual-inertial bundle adjustment. With `loopClosing: 0` it
does no place recognition, loop correction or map merging, so it is VIO with a local map.
Offline bench: `src/ppb_vio_orbslam3/` (serial runner, links libORB_SLAM3, so the binary is
GPL-3.0), `tools/orbslam3_config.py` (settings from the dataset's Kalibr rig; ORB-SLAM3
rectifies the pair itself), profile `orbslam3_rosario_v1.yaml`. CPU only. Two build patches
in `docker/orbslam3/` (read-only accessors; C++17, needed on GCC 11, see
`scripts/build_orbslam3.sh`) leave the algorithm unchanged.

```bash
source PPBv2_VIO/scripts/gpu_host_env.sh            # sets ORBSLAM3_WS
"$VIO_REPO/scripts/build_orbslam3.sh"                # Pangolin 0.6 + ORB-SLAM3 + MCAP plugin + runner
"$VIO_REPO/scripts/run_bench.sh" orbslam3 rosario_v1 sequence02
```

The runner waits for local mapping after every frame (`runner.pacing: local_mapping_idle`),
so mapping never lags tracking. Runs still vary by a few tenths of a metre (mapping threads).
ORB-SLAM3 re-solves its whole map 5 s and 15 s after inertial initialization (full
inertial BA with a free gauge). On sequence02 that moved its world by 4 m and 7 m. Two
ways to score around that:
- `runner.output_from: inertial_ba2` starts the causal output after the second BA (15 s
  later; the first 18 m are not scored);
- the runner also writes upstream's final trajectory (`SaveTrajectoryEuRoC`: every frame
  relative to its finally optimized keyframe; not causal) as `estimator/odom_final`, the
  number ORB-SLAM3 is usually reported with.

Rosario v1 sequence02, 320 m, same scoring as above:

| Frontend | ATE | horizontal | RTE per 10 m | diverges | time per frame |
|---|---|---|---|---|---|
| OpenVINS (stereo + IMU) | 3.0 m | 1.8 m | 2.08 m | yes, 117 s | 8 ms, CPU |
| MAC-VO (stereo, colour, every 5th) | 3.7 m | 2.4 m | 0.62 m | no | 484 ms, RTX 3050 |
| VINS-Fusion (stereo + IMU, best of 6 settings) | 14.8 m | 14.2 m | 2.25 m | no | 45 ms, CPU |
| ORB-SLAM3 stereo-inertial, causal from init | 3.1 / 3.4 m (2 runs) | 2.6 / 2.7 m | 1.64 / 1.90 m | no | 14 ms, CPU |
| ORB-SLAM3 stereo-inertial, causal after 2nd BA | 2.8 m | 1.9 m | 0.50 m | no | 14 ms, CPU |
| ORB-SLAM3 stereo-inertial, final trajectory | 2.7 / 2.7 m (2 runs) | 1.8 / 1.9 m | 0.49 m | no | (offline) |

Times are median tracking time per frame; local mapping runs in its own thread. One map,
no tracking loss, inertial initialization 2.5 s into the data. Heading stays within ~1 deg
for most of the run. The error is vertical (-4.2 to +2.6 m): body-velocity pitch is about
+1.6 deg going out and -2.2 deg coming back, so ORB-SLAM3's world is tilted ~2 deg (MAC-VO
has the same failure mode).

## GTSAM fusion (visual odometry + IMU + wheels, + GNSS)

`tools/gtsam_fusion.py` (iSAM2, GTSAM 4.2) adds one state per visual keyframe (every 5th
frame) and fuses the frontend's frame-to-frame motion, IMU preintegration, wheel odometry
and, when available, GNSS antenna positions. The visual input is any MAC-VO or ORB-SLAM3
bench run. Offline bench only, not a ROS node.

```bash
source PPBv2_VIO/scripts/gpu_host_env.sh
"$VIO_REPO/scripts/setup_fusion_venv.sh"             # once
"$VIO_REPO/scripts/run_bench.sh" orbslam3 rosario_v1 sequence02
"$VIO_REPO/scripts/run_gtsam_fusion.sh" rosario_v1 sequence02 --visual-run <that run> [--gnss outages]
```

Rosario v1 sequence02, causal output. Left: no GNSS, scored as above. Right: GNSS fused at
1 Hz except in three 60 s outages (~70 m each), position error at the end of the outage.
ORB-SLAM3 rows are two independent frontend runs.

| Visual input | ATE | horizontal | RTE per 10 m | outage end error, mean | worst |
|---|---|---|---|---|---|
| **ORB-SLAM3 stereo-inertial** | **1.70 / 1.87 m** | 1.39 / 1.40 m | 0.30 / 0.29 m | 1.75 / 1.84 m | 2.12 / 2.29 m |
| ORB-SLAM3 stereo (no IMU) | 2.91 / 2.91 m | 2.01 / 2.26 m | 0.45 / 0.47 m | 2.16 / 2.36 m | 3.00 / 3.45 m |
| MAC-VO | 2.59 m | 2.46 m | 0.46 m | 1.76 m | 2.69 m |
| none (IMU + wheels) | 11.5 m | 11.4 m | 2.42 m | 8.88 m | 12.02 m |

- Stereo-inertial ORB-SLAM3 has already used the IMU, so its fusion profile loosens the
  graph's IMU factor 10x. At full weight the result is nearly the same.
- Stereo-only ORB-SLAM3 is less reliable: in one of four runs it lost tracking and started
  a new map (27 m ATE alone). The graph bridged the 10 missing motions.
- ORB-SLAM3's motions are differences of its poses as tracked. Re-reading both frames from
  the corrected map drops local BA's corrections and makes the fusion worse than ORB-SLAM3
  alone (see `orbslam3_serial.cpp`).
- Limits: noise settings were swept on this same sequence, which is the only one tried;
  the pose covariance is too small to trust; Rosario has one antenna, so there is no GNSS
  heading factor yet (the robot's dual antenna gives one).

## Layout

```text
PPBv2_VIO/
├── docker/   Dockerfile (Humble + OpenVINS + tools), compose.yaml (laptop), compose.robot.yaml (Orin)
│             Dockerfile.gpu + compose.gpu.yaml (MAC-VO bench, x86_64 + NVIDIA)
├── scripts/
│   ├── run_robot_vio.sh      OpenVINS live on the robot from a calibration folder
│   ├── run_bench.sh          offline (serial) run on a dataset or robot recording -> scored folder
│   ├── run_stress_suite.sh   stressed copies of a recording through the bench
│   ├── run_replay.sh         live ROS replay (end-to-end check of the nodes)
│   ├── run_pre_gpu.sh        whole pre-GPU check in one command
│   ├── build_ppb_vio.sh, vio_env.sh, fetch_rosario_v1.sh
├── src/
│   ├── ppb_vio/              adapter (+ health gate, covariance scale), stream monitor, launch,
│   │                         profiles (config/estimators/openvins_ppbv2.yaml), pure libs (lib/)
│   ├── ppb_vio_openvins/     openvins_serial: offline OpenVINS runner for the bench
│   ├── ppb_vio_vinsfusion/   vinsfusion_serial: offline VINS-Fusion runner for the bench
│   └── ppb_vio_orbslam3/     orbslam3_serial: offline ORB-SLAM3 stereo-inertial runner
└── tools/                    kalibr_to_openvins, prepare_ppbv2, dataset loaders, evaluation, macvo_serial,
                              offline adapter, stress bags, plots (see tools/README.md)
```

## Safety boundary

| | |
|---|---|
| Publishes | `/vio/odom`, `/vio/status` (+ `/tf` only with `publish_tf:=true`, replays only) |
| Never publishes | `/robot/odom`, any `/cmd_vel*` (refused in `vio_odom_adapter`) |
| DDS | localhost-only (laptop and robot) until live integration is designed (Task 8) |

`/vio/odom`: `vio_world` → `base_link`, pose covariance [position in world, orientation in
base], twist in `base_link`. `vio_world` is the estimator's own gravity-aligned start frame,
not the GNSS `map` frame. `/vio/status`: `ppb_vio: odometry` (liveness), `ppb_vio: vio health`
(divergence gate; latches ERROR until restart), input stream checks.

## Development on a laptop

```bash
cd PPBv2_VIO
docker compose -f docker/compose.yaml build && docker compose -f docker/compose.yaml run --rm vio bash
/ppbv2_vio/scripts/build_ppb_vio.sh                    # build + all unit tests
/ppbv2_vio/scripts/run_bench.sh openvins rosario_v1 sequence02
```

Or `scripts/run_pre_gpu.sh` from the host. Datasets and loaders: [tools/README.md](tools/README.md).
Pinned everything (base image digest, OpenVINS commit, Python lock file); upstream OpenVINS
configs are read from the pinned install and only documented overrides are applied per run.

## Next (toward the robot)

1. Choose and mount the navigation camera + IMU; ROS 2 driver publishing the `/vio/*` contract.
2. Calibrate (Kalibr, Allan variance) → `kalibr_to_openvins.py`.
3. Build the image on the Orin; run the bench there for the real compute budget.
4. Hand-pushed, then driven recordings in open sky and under canopy → `prepare_ppbv2.py` → bench.
5. Calibrate `covariance_scale` from those recordings; then fusion (spec Tasks 3–4) and live
   integration (Task 8).
