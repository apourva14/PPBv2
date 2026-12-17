// Offline ("serial") ORB-SLAM3 runner for the PPBv2 VIO bench (stereo-inertial or stereo).
//
// Reads a ROS 2 bag on the /vio/* contract in stamp order and drives ORB-SLAM3
// (pinned UZ-SLAMLab release, unmodified algorithm; docker/orbslam3/*.patch only adds
// read-only accessors) with the viewer off, in IMU_STEREO mode (ppb_mode: stereo_inertial)
// or STEREO mode (ppb_mode: stereo; the IMU is then not used at all). Loop closing (place
// recognition, loop correction and map merging) is switched by the settings key
// loopClosing, which tools/orbslam3_config.py writes as the profile sets it (0 = off).
//
// ORB-SLAM3 tracks in the caller's thread but maps in its own threads (local mapping,
// loop closing). Pacing (ppb_pacing):
//   local_mapping_idle  after every frame, wait until local mapping has drained its
//                       keyframe queue (default): local mapping never lags tracking,
//                       as if it ran infinitely fast; repeatable up to thread timing.
//   realtime            feed frames at the bag's rate (ppb_playback_rate x), as the
//                       upstream examples do; local mapping may lag on a slow machine.
// A stereo pair is handed over once IMU samples newer than its stamp have been read
// (bag order is receive order), with every IMU sample since the previous pair.
//
// Output (odom/): after every frame that ORB-SLAM3 tracked (OK, or RECENTLY_LOST =
// IMU-only prediction) in a map whose inertial initialization is done
// (ppb_output_from: inertial_init) or whose second inertial BA is done (inertial_ba2),
// nav_msgs/Odometry in the convention vio_odom_adapter expects (same as openvins_serial
// / vinsfusion_serial):
//   pose        T_WB of the IMU ("body") frame in the active map's gravity-aligned world
//   twist       linear: IMU velocity in the IMU frame; angular: gyro - bias_g
//   covariance  PLACEHOLDER (ORB-SLAM3 publishes none): sigma = floor + per_m * distance,
//               [position in W, orientation in I]; do not fuse with it.
// ORB-SLAM3 re-solves the whole map twice after initialization (inertial BA 1 and 2, 5 s
// and 15 s of keyframe time later: full inertial BA with no fixed gauge, then
// re-levelling), which can shift its world by metres; both are logged. A new map (after
// tracking is lost longer than the IMU can bridge) restarts the world; it is counted.
// At the end, upstream's per-frame trajectory (SaveTrajectoryEuRoC: each frame relative to
// its reference keyframe as finally optimized, largest map only; not causal) is written
// as trajectory_final_euroc.txt (first-keyframe IMU frame, as upstream) and as
// odom_final/ (same message convention, in that map's gravity-aligned world; velocities
// by finite differences): the trajectory ORB-SLAM3 results are usually reported on.
//
// relative_motion.csv holds the visual between-factors for tools/gtsam_fusion.py: every
// ppb_relative_stride-th frame, T_Ba_Bb from the previous such frame a to this one b, read
// right after b was processed (causal). It is the difference of the two poses as tracked at
// a and at b, so it includes what local BA corrected in the map in between: re-reading a
// from the corrected map instead loses those corrections, and the chained motions drift
// (sequence02, stereo: 5.2 m ATE chained against 2.9 m for the trajectory itself). Only
// when an inertial initialization or BA moved the whole world between a and b are both read
// from the map as it is now. valid = 0 where either frame was not tracked visually (OK) or
// the two are not in the same map.
//
// In stereo mode there is no gravity: the world is base_link's axes at the first frame
// (ppb_R_base_imu, the IMU mounting), assuming the robot starts level.
//
// Usage:
//   orbslam3_serial <orbslam3.yaml> <ORBvoc.txt> <input_bag> <output_dir>
// <input_bag> "-" reads live data from stdin instead (the simulator's closed loop,
// PPBv2_Simulation/estimator.py), as records of one type byte and little-endian fields:
//   'I' int64 ns, 6 doubles (acc xyz m/s^2, gyro xyz rad/s)
//   'S' int64 ns, int32 width, int32 height, left then right mono8 pixels
// and prints one line per processed pair: "PAIR <ns> <state>", preceded on every stride
// frame by "REL " and the relative_motion.csv row.
// The settings file is written by tools/orbslam3_config.py, which adds ppb_* keys
// (ORB-SLAM3 ignores keys it does not read).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/core/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <rosbag2_storage/storage_options.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "Atlas.h"
#include "ImuTypes.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "Map.h"
#include "Settings.h"
#include "System.h"
#include "Tracking.h"

namespace {

struct Options {
  std::string odom_topic = "/orbslam3/odomimu";
  std::string imu_topic, cam0_topic, cam1_topic;
  std::string pacing = "local_mapping_idle";
  std::string output_from = "inertial_init";
  std::string mode = "stereo_inertial";
  int relative_stride = 5;
  double playback_rate = 1.0;
  double pos_floor_m = 0.05, pos_per_m = 0.02, rot_floor_deg = 0.5, rot_deg_per_m = 0.02;
  double lin_vel_sigma = 0.2, ang_vel_sigma = 0.05;
};

struct StereoPair {
  int64_t ns;
  double t;
  cv::Mat left, right;
};

cv::Mat to_mono(const sensor_msgs::msg::Image::SharedPtr &img) {
  return cv_bridge::toCvCopy(img, sensor_msgs::image_encodings::MONO8)->image.clone();
}

double stamp_s(const builtin_interfaces::msg::Time &t) { return t.sec + t.nanosec * 1e-9; }

void set_stamp(builtin_interfaces::msg::Time &stamp, double t) {
  const long long ns = std::llround(t * 1e9);
  stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
  stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
}

bool read_string(cv::FileStorage &fs, const char *key, std::string &out) {
  if (fs[key].empty()) return false;
  fs[key] >> out;
  return true;
}

void read_double(cv::FileStorage &fs, const char *key, double &out) {
  if (!fs[key].empty()) out = static_cast<double>(fs[key]);
}

// A tracked frame: its pose, and as upstream stores it relative to its reference keyframe.
struct FrameRef {
  bool ok = false;
  int64_t ns = 0;
  long map_id = -1;
  Sophus::SE3d T_cw;  // as tracked, or from the map once the world has moved
  Sophus::SE3f T_c_ref;
  ORB_SLAM3::KeyFrame *ref = nullptr;
};

// T_cw of a stored frame in the map as it is now (same walk as SaveTrajectoryEuRoC);
// false if the frame's keyframe is no longer in `map`.
bool current_pose(const FrameRef &f, ORB_SLAM3::Map *map, Sophus::SE3d &T_cw) {
  Sophus::SE3f T = f.T_c_ref;
  ORB_SLAM3::KeyFrame *kf = f.ref;
  while (kf && kf->isBad()) {
    T = T * kf->mTcp;
    kf = kf->GetParent();
  }
  if (!kf || kf->GetMap() != map) return false;
  T_cw = T.cast<double>() * kf->GetPose().cast<double>();
  return true;
}

nav_msgs::msg::Odometry to_odometry(double t, const Sophus::SE3d &T_WB, const Eigen::Vector3d &v_W,
                                    const Eigen::Vector3d &w_B, double distance_m, const Options &opt) {
  const Eigen::Matrix3d R_WB = T_WB.rotationMatrix();
  const Eigen::Vector3d p = T_WB.translation();
  const Eigen::Quaterniond q(R_WB);
  nav_msgs::msg::Odometry odom;
  set_stamp(odom.header.stamp, t);
  odom.header.frame_id = "orbslam3_world";
  odom.child_frame_id = "imu";
  odom.pose.pose.position.x = p(0);
  odom.pose.pose.position.y = p(1);
  odom.pose.pose.position.z = p(2);
  odom.pose.pose.orientation.x = q.x();
  odom.pose.pose.orientation.y = q.y();
  odom.pose.pose.orientation.z = q.z();
  odom.pose.pose.orientation.w = q.w();
  const double sp = opt.pos_floor_m + opt.pos_per_m * distance_m;
  const double so = (opt.rot_floor_deg + opt.rot_deg_per_m * distance_m) * M_PI / 180.0;
  for (int i = 0; i < 3; i++) {
    odom.pose.covariance[7 * i] = sp * sp;
    odom.pose.covariance[7 * (i + 3)] = so * so;
    odom.twist.covariance[7 * i] = opt.lin_vel_sigma * opt.lin_vel_sigma;
    odom.twist.covariance[7 * (i + 3)] = opt.ang_vel_sigma * opt.ang_vel_sigma;
  }
  const Eigen::Vector3d v_B = R_WB.transpose() * v_W;
  odom.twist.twist.linear.x = v_B(0);
  odom.twist.twist.linear.y = v_B(1);
  odom.twist.twist.linear.z = v_B(2);
  odom.twist.twist.angular.x = w_B(0);
  odom.twist.twist.angular.y = w_B(1);
  odom.twist.twist.angular.z = w_B(2);
  return odom;
}

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

// Upstream's final trajectory (written by SaveTrajectoryEuRoC relative to the first
// keyframe of the largest map) re-expressed in the output world and written as odometry;
// returns the number of poses. Stereo mode: the file holds camera poses and the first
// keyframe is at T_W_C0; stereo-inertial: IMU poses, world = the map's own.
long write_final_trajectory(ORB_SLAM3::Atlas *atlas, const std::string &out_dir, const Options &opt,
                            bool inertial, const Sophus::SE3d &T_W_C0, const Sophus::SE3d &T_B_C) {
  ORB_SLAM3::Map *biggest = nullptr;
  size_t most = 0;
  for (ORB_SLAM3::Map *m : atlas->GetAllMaps()) {
    const size_t n = m->GetAllKeyFrames().size();
    if (n > most) most = n, biggest = m;
  }
  if (!biggest) return 0;
  std::vector<ORB_SLAM3::KeyFrame *> kfs = biggest->GetAllKeyFrames();
  std::sort(kfs.begin(), kfs.end(), ORB_SLAM3::KeyFrame::lId);
  const Sophus::SE3d T_W_0 = inertial ? kfs.front()->GetImuPose().cast<double>() : T_W_C0;
  const Sophus::SE3d T_S_B = inertial ? Sophus::SE3d() : T_B_C.inverse();

  std::vector<double> t;
  std::vector<Sophus::SE3d> T;
  std::ifstream in(out_dir + "/trajectory_final_euroc.txt");
  double ns, x, y, z, qx, qy, qz, qw;
  while (in >> ns >> x >> y >> z >> qx >> qy >> qz >> qw) {
    t.push_back(ns * 1e-9);
    T.push_back(T_W_0 * Sophus::SE3d(Eigen::Quaterniond(qw, qx, qy, qz).normalized(),
                                     Eigen::Vector3d(x, y, z)) * T_S_B);
  }
  if (T.size() < 2) return 0;
  rosbag2_cpp::Writer writer;
  rosbag2_storage::StorageOptions out_opts;
  out_opts.uri = out_dir + "/odom_final";
  out_opts.storage_id = "mcap";
  writer.open(out_opts, {"cdr", "cdr"});
  writer.create_topic({opt.odom_topic, "nav_msgs/msg/Odometry", "cdr", ""});
  double distance = 0.0;
  for (size_t i = 0; i < T.size(); i++) {
    if (i > 0) distance += (T[i].translation() - T[i - 1].translation()).norm();
    const size_t a = i > 0 ? i - 1 : i, b = i + 1 < T.size() ? i + 1 : i;
    const size_t c = i + 1 < T.size() ? i : i - 1;  // forward difference for rotation
    const Eigen::Vector3d v_W = (T[b].translation() - T[a].translation()) / (t[b] - t[a]);
    const Eigen::Vector3d w_B = (T[c].so3().inverse() * T[c + 1].so3()).log() / (t[c + 1] - t[c]);
    auto odom = to_odometry(t[i], T[i], v_W, w_B, distance, opt);
    writer.write(odom, opt.odom_topic, rclcpp::Time(odom.header.stamp));
  }
  return static_cast<long>(T.size());
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s <orbslam3.yaml> <ORBvoc.txt> <input_bag> <output_dir>\n", argv[0]);
    return 2;
  }
  const std::string config_path = argv[1], vocabulary = argv[2], in_bag = argv[3], out_dir = argv[4];

  Options opt;
  Eigen::Matrix3d R_base_imu = Eigen::Matrix3d::Identity();
  bool have_mounting = false;
  {
    cv::FileStorage fs(config_path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
      std::fprintf(stderr, "orbslam3_serial: cannot read %s\n", config_path.c_str());
      return 2;
    }
    read_string(fs, "ppb_odom_topic", opt.odom_topic);
    if (!read_string(fs, "ppb_imu_topic", opt.imu_topic) || !read_string(fs, "ppb_cam0_topic", opt.cam0_topic) ||
        !read_string(fs, "ppb_cam1_topic", opt.cam1_topic)) {
      std::fprintf(stderr, "orbslam3_serial: %s lacks ppb_imu_topic/ppb_cam0_topic/ppb_cam1_topic\n",
                   config_path.c_str());
      return 2;
    }
    read_string(fs, "ppb_pacing", opt.pacing);
    read_string(fs, "ppb_output_from", opt.output_from);
    read_string(fs, "ppb_mode", opt.mode);
    if (!fs["ppb_relative_stride"].empty()) opt.relative_stride = static_cast<int>(fs["ppb_relative_stride"]);
    if (!fs["ppb_R_base_imu"].empty()) {
      cv::Mat m;
      fs["ppb_R_base_imu"] >> m;
      m.convertTo(m, CV_64F);
      for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) R_base_imu(r, c) = m.at<double>(r, c);
      have_mounting = true;
    }
    read_double(fs, "ppb_playback_rate", opt.playback_rate);
    read_double(fs, "ppb_cov_position_sigma_floor_m", opt.pos_floor_m);
    read_double(fs, "ppb_cov_position_sigma_per_m", opt.pos_per_m);
    read_double(fs, "ppb_cov_orientation_sigma_floor_deg", opt.rot_floor_deg);
    read_double(fs, "ppb_cov_orientation_sigma_deg_per_m", opt.rot_deg_per_m);
  }
  const bool idle_pacing = opt.pacing == "local_mapping_idle";
  if (!idle_pacing && (opt.pacing != "realtime" || opt.playback_rate <= 0)) {
    std::fprintf(stderr, "orbslam3_serial: ppb_pacing must be local_mapping_idle or realtime "
                         "(with ppb_playback_rate > 0)\n");
    return 2;
  }
  if (opt.output_from != "inertial_init" && opt.output_from != "inertial_ba2") {
    std::fprintf(stderr, "orbslam3_serial: ppb_output_from must be inertial_init or inertial_ba2\n");
    return 2;
  }
  const bool after_ba2 = opt.output_from == "inertial_ba2";
  const bool inertial = opt.mode == "stereo_inertial";
  if ((!inertial && (opt.mode != "stereo" || !have_mounting)) || opt.relative_stride < 1) {
    std::fprintf(stderr, "orbslam3_serial: ppb_mode must be stereo_inertial, or stereo with "
                         "ppb_R_base_imu; ppb_relative_stride >= 1\n");
    return 2;
  }

  rclcpp::init(1, argv);
  // Left camera in the IMU frame AFTER ORB-SLAM3's own rectification, from its own parser
  // (which rotates T_b_c1 only for IMU_STEREO, so ask for that in either mode).
  const Sophus::SE3d T_B_C = [&]() {
    ORB_SLAM3::Settings settings(config_path, ORB_SLAM3::System::IMU_STEREO);
    return settings.Tbc().cast<double>();
  }();
  // Stereo mode: output world = base_link's axes at the first frame, origin at its IMU.
  const Sophus::SE3d T_W_C0 =
      Sophus::SE3d(Eigen::Quaterniond(R_base_imu).normalized(), Eigen::Vector3d::Zero()) * T_B_C;
  ORB_SLAM3::System slam(vocabulary, config_path,
                         inertial ? ORB_SLAM3::System::IMU_STEREO : ORB_SLAM3::System::STEREO, false);
  ORB_SLAM3::Tracking *tracker = slam.GetTracker();
  ORB_SLAM3::LocalMapping *mapper = slam.GetLocalMapper();
  ORB_SLAM3::Atlas *atlas = slam.GetAtlas();

  const bool live = in_bag == "-";
  rosbag2_cpp::Reader reader;
  if (!live) {
    reader.open(in_bag);
    rosbag2_storage::StorageFilter filter;
    filter.topics = {opt.imu_topic, opt.cam0_topic, opt.cam1_topic};
    reader.set_filter(filter);
  }

  auto writer = std::make_unique<rosbag2_cpp::Writer>();
  rosbag2_storage::StorageOptions out_opts;
  out_opts.uri = out_dir + "/odom";
  out_opts.storage_id = "mcap";
  writer->open(out_opts, {"cdr", "cdr"});
  writer->create_topic({opt.odom_topic, "nav_msgs/msg/Odometry", "cdr", ""});
  std::ofstream timing(out_dir + "/timing.csv");
  timing << "stamp_s,track_s,local_mapping_wait_s,state,map_id\n";
  std::ofstream events(out_dir + "/events.csv");
  events << "stamp_s,data_s,event\n";
  std::ofstream relative(out_dir + "/relative_motion.csv");
  relative << "from_ns,to_ns,valid,tx,ty,tz,qx,qy,qz,qw\n" << std::setprecision(10);

  rclcpp::Serialization<sensor_msgs::msg::Imu> imu_ser;
  rclcpp::Serialization<sensor_msgs::msg::Image> img_ser;
  std::map<int64_t, std::pair<sensor_msgs::msg::Image::SharedPtr, sensor_msgs::msg::Image::SharedPtr>> pending;
  std::deque<StereoPair> ready;
  std::deque<ORB_SLAM3::IMU::Point> imu_buffer;
  Eigen::Vector3f last_gyro = Eigen::Vector3f::Zero();
  Eigen::Vector3d last_pos = Eigen::Vector3d::Zero();
  double last_imu = -1.0, first_data = -1.0, last_data = -1.0, first_frame = -1.0, distance = 0.0;
  double first_init = -1.0, last_written = -1.0, max_wait = 0.0;
  long n_imu = 0, n_pairs = 0, n_unpaired = 0, n_written = 0, n_left_over = 0;
  long n_stage_frames = 0, n_recently_lost = 0, n_lost = 0, n_not_init = 0, n_map_changes = 0, n_wait_timeouts = 0;
  long map_id = -1, n_relative = 0, n_relative_invalid = 0;
  FrameRef previous;
  bool world_moved = false;  // since `previous`
  bool imu_init = false, ba1 = false, ba2 = false;
  std::vector<double> track_times, output_dts;
  const auto wall0 = std::chrono::steady_clock::now();

  auto event = [&](double t, const std::string &what) {
    events << std::fixed << t << "," << t - first_data << "," << what << "\n";
    std::printf("orbslam3_serial: %s at %.3f s\n", what.c_str(), t - first_data);
  };

  auto wait_local_mapping = [&]() {
    const auto t0 = std::chrono::steady_clock::now();
    // Idle = queue empty and accepting keyframes (false while it processes one). Local
    // mapping cycles every 3 ms; the timeout only guards against a stopped mapper.
    while (mapper->KeyframesInQueue() > 0 || !mapper->AcceptKeyFrames()) {
      std::this_thread::sleep_for(std::chrono::microseconds(500));
      if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
        n_wait_timeouts++;
        break;
      }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  auto feed_ready = [&]() {
    while (!ready.empty() && last_imu > ready.front().t) {
      StereoPair p = std::move(ready.front());
      ready.pop_front();
      std::vector<ORB_SLAM3::IMU::Point> imu;
      while (!imu_buffer.empty() && imu_buffer.front().t <= p.t) {
        imu.push_back(imu_buffer.front());
        imu_buffer.pop_front();
      }
      if (first_frame < 0) first_frame = p.t;
      if (!idle_pacing) {
        const auto due = wall0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                     std::chrono::duration<double>((p.t - first_frame) / opt.playback_rate));
        std::this_thread::sleep_until(due);
      }
      const auto t0 = std::chrono::steady_clock::now();
      slam.TrackStereo(p.left, p.right, p.t, imu);
      const double track_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const double wait_s = idle_pacing ? wait_local_mapping() : 0.0;
      max_wait = std::max(max_wait, wait_s);
      track_times.push_back(track_s);
      n_pairs++;

      // Read after local mapping is idle: an inertial (re)initialization rotates the map
      // and the current frame together, so pose and flags then agree.
      ORB_SLAM3::Map *map = atlas->GetCurrentMap();
      const long id = static_cast<long>(map->GetId());
      if (id != map_id) {
        if (map_id >= 0) {
          n_map_changes++;
          event(p.t, "new map " + std::to_string(id));
        }
        map_id = id;
        imu_init = ba1 = ba2 = false;
      }
      const bool init_now = map->isImuInitialized();
      // The frame on which a stage is first seen still reports its pose in the world from
      // before that stage (measured: the step comes between it and the next frame); it is
      // not written.
      bool stage_frame = false;
      if (init_now && !imu_init) {
        event(p.t, "inertial initialization (map " + std::to_string(id) + ")");
        stage_frame = true;
      }
      if (map->GetIniertialBA1() && !ba1) {
        event(p.t, "inertial BA 1 (world re-solved)");
        stage_frame = true;
      }
      if (map->GetIniertialBA2() && !ba2) {
        event(p.t, "inertial BA 2 (world re-solved)");
        stage_frame = true;
      }
      n_stage_frames += stage_frame;
      imu_init = init_now;
      ba1 = map->GetIniertialBA1();
      ba2 = map->GetIniertialBA2();

      const int state = tracker->mState;
      world_moved |= stage_frame;
      if ((n_pairs - 1) % opt.relative_stride == 0) {
        FrameRef now;
        now.ns = p.ns;
        now.map_id = id;
        now.ok = state == ORB_SLAM3::Tracking::OK && !tracker->mlFrameTimes.empty() &&
                 tracker->mlFrameTimes.back() == p.t;
        if (now.ok) {
          now.T_c_ref = tracker->mlRelativeFramePoses.back();
          now.ref = tracker->mlpReferences.back();
          now.T_cw = tracker->mCurrentFrame.GetPose().cast<double>();
        }
        if (world_moved) {
          previous.ok = previous.ok && current_pose(previous, map, previous.T_cw);
          now.ok = now.ok && current_pose(now, map, now.T_cw);
          world_moved = false;
        }
        if (n_pairs > 1) {
          Sophus::SE3d T_ab;
          const bool valid = previous.ok && now.ok && previous.map_id == now.map_id;
          if (valid) T_ab = T_B_C * previous.T_cw * now.T_cw.inverse() * T_B_C.inverse();
          const Eigen::Vector3d d = T_ab.translation();
          const Eigen::Quaterniond q = T_ab.unit_quaternion();
          relative << previous.ns << "," << now.ns << "," << valid << "," << d(0) << "," << d(1) << "," << d(2)
                   << "," << q.x() << "," << q.y() << "," << q.z() << "," << q.w() << "\n";
          if (live) {
            std::printf("REL %lld,%lld,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n",
                        static_cast<long long>(previous.ns), static_cast<long long>(now.ns), valid ? 1 : 0,
                        d(0), d(1), d(2), q.x(), q.y(), q.z(), q.w());
          }
          n_relative++;
          n_relative_invalid += !valid;
        }
        previous = now;
      }
      if (live) {
        std::printf("PAIR %lld %d\n", static_cast<long long>(p.ns), state);
        std::fflush(stdout);
      }
      timing << std::fixed << p.t << "," << track_s << "," << wait_s << "," << state << "," << id << "\n";
      ORB_SLAM3::Frame &frame = tracker->mCurrentFrame;
      const bool tracked = state == ORB_SLAM3::Tracking::OK || state == ORB_SLAM3::Tracking::RECENTLY_LOST;
      if (state == ORB_SLAM3::Tracking::RECENTLY_LOST) n_recently_lost++;
      if (state == ORB_SLAM3::Tracking::LOST) n_lost++;
      if (!imu_init) n_not_init++;
      if (!tracked || (inertial && (!imu_init || (after_ba2 && !ba2) || stage_frame)) ||
          !frame.HasPose() || frame.mTimeStamp <= last_written)
        continue;
      if (first_init < 0) first_init = frame.mTimeStamp;
      const Sophus::SE3d T_WB = inertial ? frame.GetImuPose().cast<double>()
                                         : T_W_C0 * (T_B_C * frame.GetPose().cast<double>()).inverse();
      const Eigen::Vector3d pos = T_WB.translation();
      Eigen::Vector3d v_W = Eigen::Vector3d::Zero();
      Eigen::Vector3d w_B = last_gyro.cast<double>();
      if (inertial) {
        const ORB_SLAM3::IMU::Bias &b = frame.mImuBias;
        v_W = frame.GetVelocity().cast<double>();
        w_B -= Eigen::Vector3d(b.bwx, b.bwy, b.bwz);
      } else if (n_written > 0) {
        v_W = (pos - last_pos) / (frame.mTimeStamp - last_written);
      }
      if (n_written > 0) {
        distance += (pos - last_pos).norm();
        output_dts.push_back(frame.mTimeStamp - last_written);
      }
      last_pos = pos;
      auto odom = to_odometry(frame.mTimeStamp, T_WB, v_W, w_B, distance, opt);
      writer->write(odom, opt.odom_topic, rclcpp::Time(odom.header.stamp));
      last_written = frame.mTimeStamp;
      n_written++;
    }
  };

  auto read_exact = [](void *to, size_t bytes) { return std::fread(to, 1, bytes, stdin) == bytes; };
  char kind = 0;
  if (live) {
    std::printf("READY\n");
    std::fflush(stdout);
  }
  while (live && read_exact(&kind, 1)) {
    int64_t ns = 0;
    if (!read_exact(&ns, 8)) break;
    const double t = ns / 1000000000LL + (ns % 1000000000LL) * 1e-9;  // as stamp_s
    if (kind == 'I') {
      double v[6];
      if (!read_exact(v, sizeof(v))) break;
      if (first_data < 0) first_data = t;
      last_data = t;
      last_gyro << v[3], v[4], v[5];
      if (t > last_imu) {
        imu_buffer.emplace_back(v[0], v[1], v[2], last_gyro.x(), last_gyro.y(), last_gyro.z(), t);
        last_imu = t;
        n_imu++;
      }
      feed_ready();
    } else if (kind == 'S') {
      int32_t wh[2];
      if (!read_exact(wh, sizeof(wh)) || wh[0] <= 0 || wh[1] <= 0 || wh[0] > 8192 || wh[1] > 8192) break;
      cv::Mat left(wh[1], wh[0], CV_8UC1), right(wh[1], wh[0], CV_8UC1);
      if (!read_exact(left.data, left.total()) || !read_exact(right.data, right.total())) break;
      ready.push_back({ns, t, left, right});
    } else {
      std::fprintf(stderr, "orbslam3_serial: bad record type %d on stdin\n", kind);
      break;
    }
  }
  while (!live && reader.has_next() && rclcpp::ok()) {
    auto bag_msg = reader.read_next();
    rclcpp::SerializedMessage ser(*bag_msg->serialized_data);
    if (bag_msg->topic_name == opt.imu_topic) {
      auto msg = std::make_shared<sensor_msgs::msg::Imu>();
      imu_ser.deserialize_message(&ser, msg.get());
      const double t = stamp_s(msg->header.stamp);
      if (first_data < 0) first_data = t;
      last_data = t;
      last_gyro << msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z;
      if (t > last_imu) {  // ORB-SLAM3 integrates in order; drop a repeated/older stamp
        imu_buffer.emplace_back(msg->linear_acceleration.x, msg->linear_acceleration.y,
                                msg->linear_acceleration.z, last_gyro.x(), last_gyro.y(), last_gyro.z(), t);
        last_imu = t;
        n_imu++;
      }
      feed_ready();
      continue;
    }
    auto img = std::make_shared<sensor_msgs::msg::Image>();
    img_ser.deserialize_message(&ser, img.get());
    const int64_t key = static_cast<int64_t>(img->header.stamp.sec) * 1000000000LL + img->header.stamp.nanosec;
    auto &slot = pending[key];
    (bag_msg->topic_name == opt.cam0_topic ? slot.first : slot.second) = img;
    if (slot.first && slot.second) {
      ready.push_back({key, stamp_s(slot.first->header.stamp), to_mono(slot.first), to_mono(slot.second)});
      pending.erase(key);
    }
    while (!pending.empty() && pending.begin()->first < key - 100000000LL) {
      pending.erase(pending.begin());
      n_unpaired++;
    }
  }
  n_unpaired += static_cast<long>(pending.size());
  n_left_over = static_cast<long>(ready.size());  // after the last IMU sample

  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  const double data = last_data - first_data;
  const int n_maps = atlas->CountMaps();
  writer.reset();
  timing.close();
  events.close();
  relative.close();

  slam.Shutdown();
  long n_final = 0;
  if (n_written > 0) {
    slam.SaveTrajectoryEuRoC(out_dir + "/trajectory_final_euroc.txt");
    slam.SaveKeyFrameTrajectoryEuRoC(out_dir + "/keyframes_final_euroc.txt");
    n_final = write_final_trajectory(atlas, out_dir, opt, inertial, T_W_C0, T_B_C);
  }

  std::FILE *summary = std::fopen((out_dir + "/serial_summary.json").c_str(), "w");
  std::fprintf(summary,
               "{\n  \"estimator\": \"orbslam3\",\n  \"mode\": \"%s\",\n  \"relative_stride\": %d,\n"
               "  \"relative_motions\": %ld,\n  \"relative_motions_invalid\": %ld,\n  \"pacing\": \"%s\",\n"
               "  \"imu_messages\": %ld,\n  \"stereo_pairs\": %ld,\n  \"unpaired_frames\": %ld,\n"
               "  \"pairs_after_last_imu\": %ld,\n  \"odometry_written\": %ld,\n  \"initialized\": %s,\n"
               "  \"first_initialized_s\": %.3f,\n  \"frames_before_inertial_init\": %ld,\n"
               "  \"stage_frames_skipped\": %ld,\n  \"recently_lost_frames\": %ld,\n  \"lost_frames\": %ld,\n  \"maps\": %d,\n"
               "  \"map_changes\": %ld,\n  \"local_mapping_wait_timeouts\": %ld,\n"
               "  \"local_mapping_wait_max_s\": %.3f,\n  \"track_ms_median\": %.2f,\n"
               "  \"output_period_s_median\": %.4f,\n  \"output_from\": \"%s\",\n"
               "  \"final_trajectory_poses\": %ld,\n"
               "  \"covariance\": \"placeholder (not from ORB-SLAM3)\",\n"
               "  \"data_seconds\": %.3f,\n  \"wall_seconds\": %.3f,\n  \"realtime_factor\": %.3f\n}\n",
               opt.mode.c_str(), opt.relative_stride, n_relative, n_relative_invalid, opt.pacing.c_str(), n_imu, n_pairs, n_unpaired, n_left_over, n_written,
               n_written > 0 ? "true" : "false", first_init > 0 ? first_init - first_data : -1.0, n_not_init,
               n_stage_frames, n_recently_lost, n_lost, n_maps, n_map_changes, n_wait_timeouts, max_wait,
               1e3 * median(track_times), median(output_dts), opt.output_from.c_str(), n_final, data, wall, wall > 0 ? data / wall : 0.0);
  std::fclose(summary);
  std::printf("orbslam3_serial: %ld IMU, %ld stereo pairs (%ld unpaired), %ld states written, %d map(s), "
              "%ld recently-lost frames, %.1f s of data in %.1f s (%.2fx real time)\n",
              n_imu, n_pairs, n_unpaired, n_written, n_maps, n_recently_lost, data, wall,
              wall > 0 ? data / wall : 0.0);
  // ORB-SLAM3's threads and globals do not tear down cleanly; outputs are closed, so
  // exit without running destructors.
  rclcpp::shutdown();
  std::fflush(nullptr);
  std::_Exit(n_written > 0 ? 0 : 3);
}
