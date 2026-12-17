# PPBv2: Driving Through GNSS Dropouts

Results as of Dec 16, 2026. Branch `vo-gtsam`.

## Problem

PPBv2 navigates on dual-antenna RTK GNSS and is programmed to stop when it loses the RTK fix, so every dropout stops the robot until the fix returns. In a 2021 vineyard recording the robot stood still during 27 of the 28 GNSS gaps.

The goal is graceful degradation: when GNSS drops out, the robot keeps driving on a position estimate from its other sensors and corrects itself when GNSS returns.

## Approach

A factor graph in GTSAM (iSAM2) fuses the robot's four sensors:

- **Dual-antenna RTK GNSS**: position and heading, when available.
- **IMU**: preintegrated between graph nodes.
- **Wheel odometry**: forward speed; heading from the wheels is down-weighted because the base is skid-steer.
- **Stereo camera visual odometry**: ORB-SLAM3 (stereo only) in simulation; on the real 2021 images, a simple frame-to-frame matcher (SIFT features + PnP).

The path follower is PPBv2's own `pid_line` controller, unchanged and not retuned.

## Simulation with real dropout timing

The robot drives a 147 m route through a simulated vineyard in NVIDIA Isaac Sim, with GNSS dropouts timed from the 2021 field recording. Left: GNSS only, as on the robot today. Right: GTSAM fusion with cameras.

<img src="assets/ppbv2_gnss_dropouts.gif" width="100%" />

Full video: [ppbv2_gnss_dropouts.mp4](PPBv2_Simulation/media/ppbv2_gnss_dropouts.mp4)

<img src="PPBv2_VIO/results/2026-12-16_gnss_loss/simulated_field_dropouts.png" width="100%" />

| Pose source | Time for the route | Stops for GNSS loss | Contact with vines | Max position error in dropouts |
|---|---|---|---|---|
| GNSS only (today) | 199 s | at every dropout | none | – |
| GTSAM: IMU + wheels + GNSS | 178.5 s | none | none | ≈ 8.5 cm |
| GTSAM: + stereo cameras | 179.4 s | none | none | ≈ 7.7 cm |

These dropouts last a few seconds each, so IMU and wheels alone are enough to bridge them. Cameras matter for longer losses.

### Longer losses: two 60 s outages per route

With GNSS only, the robot waits out each outage (orchard: 273 s for the route).

| Pose source | Orchard (110 m) | Vineyard (147 m) |
|---|---|---|
| GTSAM: IMU + wheels + GNSS | hit a tree | drifted 1.4 m, touched vines |
| GTSAM: + stereo cameras | finishes, no contact; max error in outage 14 cm | finishes, no contact; max error in outage 31 cm |

The cameras are what keep the robot in the row over a 60 s loss. In offline runs on the same simulated data, the mean drift at the end of an outage was 0.21 m (orchard) and 0.33 m (vineyard) with stereo ORB-SLAM3, against 0.72 m and 1.00 m without cameras.

## Real vineyard data (2021 recording)

To check the camera part on real images, we used a 2021 vineyard recording from PPBv2's forward ZED stereo camera (about 1.5 image pairs per second) with RTK GNSS as ground truth. We switched GNSS off in software for 3–60 s at 318–339 starting points along three rows and measured the position error when GNSS came back. The estimator uses only past data, as it would on the robot.

<img src="PPBv2_VIO/results/2026-12-16_gnss_loss/real_vineyard_error_vs_loss.png" width="100%" />

| GNSS loss | Distance driven | Median error, simple matcher | 90th pct. | Median error, ORB-SLAM3 |
|---|---|---|---|---|
| 3 s | 1.6 m | 4 cm | 9 cm | 12 cm |
| 10 s | 4.8 m | 6 cm | 12 cm | 40 cm |
| 30 s | 13.2 m | 12 cm | 22 cm | 1.5 m |
| 60 s | 26.0 m | 22 cm | 43 cm | 3.9 m |

Raw numbers: [real_vineyard_error_vs_loss.csv](PPBv2_VIO/results/2026-12-16_gnss_loss/real_vineyard_error_vs_loss.csv)

The simple matcher returned a motion for every one of the 1862 image pairs, and its distance scale agrees with RTK to within 1 %. ORB-SLAM3 lost track often (74 % of motions valid) because consecutive images are about 0.3 m apart; it was built for video rates.

<img src="PPBv2_VIO/results/2026-12-16_gnss_loss/real_vineyard_60s_losses.png" width="100%" />

Over ten consecutive 60 s losses, the error stays below 0.71 m, with the worst case in a row-end turn. When GNSS returns, the estimate jumps by up to 0.54 m, which the controller would feel as a sudden lateral offset.

## Limitations

- **Simulation:** the robot model is approximate and the sensor noise values are assumed, not measured on PPBv2. The controller was not retuned, and the ROS 2 navigation node and its watchdog were not part of the simulated loop.
- **Real data:** the 2021 recording has no raw IMU or wheel data, so only cameras + GNSS were tested. The robot did not drive on these estimates. GNSS loss was simulated by switching GNSS off in software. The stereo calibration was recovered from the camera's own depth maps, assuming a 0.12 m baseline. Heading comes from the direction of motion, because the recorded GNSS heading differed from the driving direction by 0.4–6.2°.

## Next steps

1. Blend the correction in over a few seconds when GNSS returns, so the 0.5 m jump does not reach the controller, and slow the robot as position uncertainty grows.
2. Drive GNSS availability in simulation from sky visibility through the tree canopy, instead of fixed time windows.
3. Replace the assumed noise values with measured ones, using a new PPBv2 recording with IMU, wheel odometry and stereo images at 10–15 frames per second.

## Code

- Simulation: [`PPBv2_Simulation/`](PPBv2_Simulation/)
- Fusion and visual odometry: [`PPBv2_VIO/`](PPBv2_VIO/) (`tools/gtsam_fusion.py`, `tools/field2021_fusion.py`, `tools/sift_stereo_vo.py`)
