// MIT License
//
// Copyright (c) 2026 hsiaochuan
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// run_resple_online: run_resple on live topics instead of a rosbag (a sensor driver, or `rosbag play`).
// The same RespleMapping and config (config/resple/*.yaml); the lidar message type follows `lidar_type`
// (LIVOX: livox_ros_driver/CustomMsg, otherwise sensor_msgs/PointCloud2).  Ctrl-C ends the node and saves the
// trajectory to --output_dir.
//
// One callback thread (ros::spin) runs the IMU and lidar callbacks one after the other, so the buffers need no
// extra locking and the result is the one of run_resple on the same message order.  The filter runs inside the
// lidar callback; while it runs the IMU messages wait in the subscriber queue.

#include <gflags/gflags.h>
#include <ros/ros.h>

#include <boost/filesystem.hpp>
#include "resple_mapping.h"

namespace fs = boost::filesystem;

DEFINE_string(config_file, "./config/resple/mcd_viral_atv.yaml", "path to config file");
DEFINE_string(output_dir, "./resple_online_result", "save the result to the dir");

namespace {
std::shared_ptr<kuma_lio::RespleMapping> mapping;

void ImuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
    // the time origin is the first IMU message, as run_resple takes the first IMU message of the bag
    if (std::isnan(kuma_lio::global_offset_time)) {
        kuma_lio::global_offset_time = msg->header.stamp.toSec();
        LOG(INFO) << "Offset time: " << std::fixed << kuma_lio::global_offset_time;
    }
    mapping->IMUCallBack(msg);
}

void LivoxCallback(const livox_ros_driver::CustomMsg::ConstPtr& msg) {
    mapping->PushScan(mapping->ScanFromLivox(msg));
    mapping->Run();
}

void PointCloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
    mapping->PushScan(mapping->ScanFromPCL(msg));
    mapping->Run();
}
}  // namespace

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    FLAGS_stderrthreshold = google::INFO;
    FLAGS_colorlogtostderr = true;
    google::InitGoogleLogging(argv[0]);

    // ros: its own SIGINT handler ends ros::spin(), the trajectory is saved after it
    ros::init(argc, argv, "resple_online");
    ros::NodeHandle nh;

    fs::create_directories(FLAGS_output_dir);
    mapping = std::make_shared<kuma_lio::RespleMapping>();
    mapping->output_dir = FLAGS_output_dir;
    if (!mapping->Init(FLAGS_config_file)) {
        LOG(ERROR) << "resple mapping init failed.";
        return -1;
    }
    mapping->InitialPublishers(nh);

    const auto& prm = mapping->param;
    // the queues hold what arrives while a scan is processed: 100 scans, ~10 s of a 200 Hz IMU
    ros::Subscriber sub_imu = nh.subscribe<sensor_msgs::Imu>(prm->imu_topic_, 2000, ImuCallback,
                                                            ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
    ros::Subscriber sub_lidar;
    if (kuma_lio::LidarTypeFromString(prm->lidar_type) == kuma_lio::LidarType::LIVOX) {
        sub_lidar = nh.subscribe<livox_ros_driver::CustomMsg>(prm->lidar_topic_, 100, LivoxCallback,
                                                              ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
    } else {
        sub_lidar = nh.subscribe<sensor_msgs::PointCloud2>(prm->lidar_topic_, 100, PointCloudCallback,
                                                           ros::VoidConstPtr(), ros::TransportHints().tcpNoDelay());
    }
    LOG(INFO) << "Waiting for " << prm->imu_topic_ << " and " << prm->lidar_topic_;

    ros::spin();

    LOG(INFO) << "Finish";
    mapping->Finish();
    mapping->Savetrajectory();
    mapping.reset();  // before the static teardown: rosbag's plugin loader must outlive the Bag it was used by
    return 0;
}
