// Offline ("serial") VINS-Fusion runner for the PPBv2 VIO bench (stereo + IMU).
//
// Reads a ROS 2 bag on the /vio/* contract in stamp order and drives the
// VINS-Fusion estimator (pinned ROS 2 port, compiled into this package from its
// source tree, unmodified algorithm) single-threaded: multiple_thread is forced
// to 0, so Estimator::inputImage processes the frame before returning. Nothing
// goes through DDS, so no message is dropped and a run is repeatable up to the
// solver's wall-clock cap (max_solver_time).
//
// A stereo pair is handed to VINS only once IMU samples newer than its stamp
// (plus the current time offset td) have been fed: single-threaded VINS would
// otherwise defer the frame and stay one frame behind for the rest of the run.
//
// After every frame that leaves the estimator in NON_LINEAR (initialized) state,
// the newest window state is written as nav_msgs/Odometry in the convention
// vio_odom_adapter expects (same as openvins_serial):
//   pose        p_WI, R_WI of the IMU ("body") frame in VINS' gravity-aligned world
//   twist       linear: IMU velocity in the IMU frame; angular: gyro - bias_g
//   covariance  PLACEHOLDER (VINS-Fusion does not estimate one): position sigma
//               floor + per_m * distance, orientation likewise, [position in W,
//               orientation in I]; do not fuse with it.
// A VINS failure reset (back to INITIAL) is counted; the world frame restarts.
//
// Usage:
//   vinsfusion_serial <vins_config.yaml> <input_bag> <output_dir>
// The config is the VINS-Fusion YAML written by tools/vinsfusion_config.py, which
// adds ppb_odom_topic and ppb_cov_* keys (VINS ignores keys it does not read).

#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <string>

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

#include "estimator/estimator.h"
#include "estimator/parameters.h"
#include "utility/visualization.h"

namespace {

struct Placeholder {
  double pos_floor_m = 0.05, pos_per_m = 0.02, rot_floor_deg = 0.5, rot_deg_per_m = 0.02;
  double lin_vel_sigma = 0.2, ang_vel_sigma = 0.05;
};

struct StereoPair {
  double t;
  cv::Mat left, right;
};

cv::Mat to_mono(const sensor_msgs::msg::Image::SharedPtr &img) {
  // VINS tracks on 8-bit grey; the /vio/* contract is mono8 already.
  return cv_bridge::toCvCopy(img, sensor_msgs::image_encodings::MONO8)->image.clone();
}

double stamp_s(const builtin_interfaces::msg::Time &t) { return t.sec + t.nanosec * 1e-9; }

nav_msgs::msg::Odometry state_to_odometry(const Estimator &est, const Eigen::Vector3d &gyro_raw,
                                          double distance_m, const Placeholder &cov) {
  const int k = WINDOW_SIZE;
  const Eigen::Matrix3d R_WI = est.Rs[k];
  const Eigen::Quaterniond q(R_WI);
  nav_msgs::msg::Odometry odom;
  const long long ns = std::llround(est.Headers[k] * 1e9);
  odom.header.stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
  odom.header.stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
  odom.header.frame_id = "vins_world";
  odom.child_frame_id = "imu";
  odom.pose.pose.position.x = est.Ps[k](0);
  odom.pose.pose.position.y = est.Ps[k](1);
  odom.pose.pose.position.z = est.Ps[k](2);
  odom.pose.pose.orientation.x = q.x();
  odom.pose.pose.orientation.y = q.y();
  odom.pose.pose.orientation.z = q.z();
  odom.pose.pose.orientation.w = q.w();
  const double sp = cov.pos_floor_m + cov.pos_per_m * distance_m;
  const double so = (cov.rot_floor_deg + cov.rot_deg_per_m * distance_m) * M_PI / 180.0;
  for (int i = 0; i < 3; i++) {
    odom.pose.covariance[7 * i] = sp * sp;
    odom.pose.covariance[7 * (i + 3)] = so * so;
    odom.twist.covariance[7 * i] = cov.lin_vel_sigma * cov.lin_vel_sigma;
    odom.twist.covariance[7 * (i + 3)] = cov.ang_vel_sigma * cov.ang_vel_sigma;
  }
  const Eigen::Vector3d v_I = R_WI.transpose() * est.Vs[k];
  const Eigen::Vector3d w_I = gyro_raw - est.Bgs[k];
  odom.twist.twist.linear.x = v_I(0);
  odom.twist.twist.linear.y = v_I(1);
  odom.twist.twist.linear.z = v_I(2);
  odom.twist.twist.angular.x = w_I(0);
  odom.twist.twist.angular.y = w_I(1);
  odom.twist.twist.angular.z = w_I(2);
  return odom;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <vins_config.yaml> <input_bag> <output_dir>\n", argv[0]);
    return 2;
  }
  const std::string config_path = argv[1], in_bag = argv[2], out_dir = argv[3];

  std::string odom_topic = "/vins_estimator/odometry";
  Placeholder cov;
  {
    cv::FileStorage fs(config_path, cv::FileStorage::READ);
    if (!fs.isOpened()) {
      std::fprintf(stderr, "vinsfusion_serial: cannot read %s\n", config_path.c_str());
      return 2;
    }
    if (!fs["ppb_odom_topic"].empty()) fs["ppb_odom_topic"] >> odom_topic;
    if (!fs["ppb_cov_position_sigma_floor_m"].empty()) cov.pos_floor_m = fs["ppb_cov_position_sigma_floor_m"];
    if (!fs["ppb_cov_position_sigma_per_m"].empty()) cov.pos_per_m = fs["ppb_cov_position_sigma_per_m"];
    if (!fs["ppb_cov_orientation_sigma_floor_deg"].empty()) cov.rot_floor_deg = fs["ppb_cov_orientation_sigma_floor_deg"];
    if (!fs["ppb_cov_orientation_sigma_deg_per_m"].empty()) cov.rot_deg_per_m = fs["ppb_cov_orientation_sigma_deg_per_m"];
  }

  rclcpp::init(1, argv);
  auto node = rclcpp::Node::make_shared("vinsfusion_serial");
  readParameters(config_path);
  MULTIPLE_THREAD = 0;  // repeatability: process each frame inside inputImage
  SHOW_TRACK = 0;
  if (!USE_IMU || NUM_OF_CAM != 2) {
    std::fprintf(stderr, "vinsfusion_serial: the bench runs stereo + IMU (imu: 1, num_of_cam: 2)\n");
    return 2;
  }
  auto est = std::make_unique<Estimator>();
  est->setParameter();
  registerPub(node);  // VINS publishes internally; publishers must exist (nobody listens)

  rosbag2_cpp::Reader reader;
  reader.open(in_bag);
  rosbag2_storage::StorageFilter filter;
  filter.topics = {IMU_TOPIC, IMAGE0_TOPIC, IMAGE1_TOPIC};
  reader.set_filter(filter);

  auto writer = std::make_unique<rosbag2_cpp::Writer>();
  rosbag2_storage::StorageOptions out_opts;
  out_opts.uri = out_dir + "/odom";
  out_opts.storage_id = "mcap";
  writer->open(out_opts, {"cdr", "cdr"});
  writer->create_topic({odom_topic, "nav_msgs/msg/Odometry", "cdr", ""});
  std::ofstream timing(out_dir + "/timing.csv");
  timing << "stamp_s,process_s\n";

  rclcpp::Serialization<sensor_msgs::msg::Imu> imu_ser;
  rclcpp::Serialization<sensor_msgs::msg::Image> img_ser;
  std::map<int64_t, std::pair<sensor_msgs::msg::Image::SharedPtr, sensor_msgs::msg::Image::SharedPtr>> pending;
  std::deque<StereoPair> ready;
  Eigen::Vector3d last_gyro = Eigen::Vector3d::Zero();
  Eigen::Vector3d last_pos = Eigen::Vector3d::Zero();
  double last_imu = -1.0, last_written = -1.0, first_data = -1.0, last_data = -1.0, distance = 0.0;
  long n_imu = 0, n_pairs = 0, n_unpaired = 0, n_written = 0, n_resets = 0, n_left_over = 0;
  bool was_initialized = false;
  double first_init = -1.0;
  const auto wall0 = std::chrono::steady_clock::now();

  auto feed_ready = [&]() {
    // Margin past t + td so IMUAvailable() holds even if td moves a little.
    while (!ready.empty() && last_imu > ready.front().t + est->td + 0.005) {
      StereoPair p = std::move(ready.front());
      ready.pop_front();
      const auto t0 = std::chrono::steady_clock::now();
      est->inputImage(p.t, p.left, p.right);
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      n_pairs++;
      const bool initialized = est->solver_flag == Estimator::SolverFlag::NON_LINEAR;
      if (was_initialized && !initialized) {
        n_resets++;
        std::printf("vinsfusion_serial: estimator reset at %.3f s (failure detection)\n",
                    p.t - first_data);
      }
      was_initialized = initialized;
      if (!initialized || est->Headers[WINDOW_SIZE] <= last_written)
        continue;
      if (first_init < 0) first_init = est->Headers[WINDOW_SIZE];
      if (n_written > 0) distance += (est->Ps[WINDOW_SIZE] - last_pos).norm();
      last_pos = est->Ps[WINDOW_SIZE];
      auto odom = state_to_odometry(*est, last_gyro, distance, cov);
      writer->write(odom, odom_topic, rclcpp::Time(odom.header.stamp));
      timing << std::fixed << est->Headers[WINDOW_SIZE] << "," << dt << "\n";
      last_written = est->Headers[WINDOW_SIZE];
      n_written++;
    }
  };

  while (reader.has_next() && rclcpp::ok()) {
    auto bag_msg = reader.read_next();
    rclcpp::SerializedMessage ser(*bag_msg->serialized_data);
    if (bag_msg->topic_name == IMU_TOPIC) {
      auto msg = std::make_shared<sensor_msgs::msg::Imu>();
      imu_ser.deserialize_message(&ser, msg.get());
      const double t = stamp_s(msg->header.stamp);
      if (first_data < 0) first_data = t;
      last_data = t;
      const Eigen::Vector3d acc(msg->linear_acceleration.x, msg->linear_acceleration.y,
                                msg->linear_acceleration.z);
      last_gyro << msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z;
      est->inputIMU(t, acc, last_gyro);
      last_imu = t;
      n_imu++;
      feed_ready();
      continue;
    }
    auto img = std::make_shared<sensor_msgs::msg::Image>();
    img_ser.deserialize_message(&ser, img.get());
    const int64_t key = static_cast<int64_t>(img->header.stamp.sec) * 1000000000LL + img->header.stamp.nanosec;
    auto &slot = pending[key];
    (bag_msg->topic_name == IMAGE0_TOPIC ? slot.first : slot.second) = img;
    if (slot.first && slot.second) {
      ready.push_back({stamp_s(slot.first->header.stamp), to_mono(slot.first), to_mono(slot.second)});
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
  std::FILE *summary = std::fopen((out_dir + "/serial_summary.json").c_str(), "w");
  std::fprintf(summary,
               "{\n  \"estimator\": \"vinsfusion\",\n  \"imu_messages\": %ld,\n  \"stereo_pairs\": %ld,\n"
               "  \"unpaired_frames\": %ld,\n  \"pairs_after_last_imu\": %ld,\n  \"odometry_written\": %ld,\n"
               "  \"initialized\": %s,\n  \"first_initialized_s\": %.3f,\n  \"failure_resets\": %ld,\n"
               "  \"final_td_s\": %.5f,\n  \"covariance\": \"placeholder (not from VINS-Fusion)\",\n"
               "  \"data_seconds\": %.3f,\n  \"wall_seconds\": %.3f,\n  \"realtime_factor\": %.3f\n}\n",
               n_imu, n_pairs, n_unpaired, n_left_over, n_written, n_written > 0 ? "true" : "false",
               first_init > 0 ? first_init - first_data : -1.0, n_resets, est->td, data, wall,
               wall > 0 ? data / wall : 0.0);
  std::fclose(summary);
  std::printf("vinsfusion_serial: %ld IMU, %ld stereo pairs (%ld unpaired), %ld states written, "
              "%ld resets, %.1f s of data in %.1f s (%.2fx real time)\n",
              n_imu, n_pairs, n_unpaired, n_written, n_resets, data, wall, wall > 0 ? data / wall : 0.0);
  // VINS keeps its ROS publishers in globals, which would be destroyed after the ROS
  // context is gone (segfault at exit). Close the outputs, then exit without running
  // static destructors.
  writer.reset();
  timing.close();
  est.reset();
  rclcpp::shutdown();
  std::fflush(nullptr);
  std::_Exit(n_written > 0 ? 0 : 3);
}
