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

// run_gp: the recursive Gaussian-process LIO (src/gp_lio.*, doc gp_recursive_estimator.pdf, Scheme C) on an ikd-tree
// local map, offline from a rosbag.  Pure LIO: no local BA, no loop closure, no camera, no GNSS.
// Config: config/gp/*.yaml.

#include <gflags/gflags.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>

#include <boost/filesystem.hpp>
#include "gp_mapping.h"

namespace fs = boost::filesystem;

namespace {
// One message of the bag, read and decoded by the reader thread: the lidar ones already turned into their scan.
struct BagItem {
    enum Kind { kLidar, kImu, kEnd } kind = kEnd;
    kuma_lio::PointCloud::Ptr scan;  // kLidar: null when the message is older than the offset time
    sensor_msgs::Imu::ConstPtr imu;
};

// FIFO between the reader and the processing thread; the reader blocks once `capacity` items wait.
class BagQueue {
   public:
    explicit BagQueue(size_t capacity) : capacity_(capacity) {}
    void Push(BagItem item) {
        std::unique_lock<std::mutex> lock(mtx_);
        not_full_.wait(lock, [this] { return items_.size() < capacity_; });
        items_.push_back(std::move(item));
        not_empty_.notify_one();
    }
    BagItem Pop() {
        std::unique_lock<std::mutex> lock(mtx_);
        not_empty_.wait(lock, [this] { return !items_.empty(); });
        BagItem item = std::move(items_.front());
        items_.pop_front();
        not_full_.notify_one();
        return item;
    }

   private:
    const size_t capacity_;
    std::mutex mtx_;
    std::condition_variable not_full_, not_empty_;
    std::deque<BagItem> items_;
};
}  // namespace

DEFINE_string(config_file, "./config/gp/mcd_viral_atv.yaml", "path to config file");
DEFINE_string(bag_file, "", "path to the ros bag");
DEFINE_string(output_dir, "", "save the result to the dir");
DEFINE_double(start, 0.0, "start time in seconds from beginning of bag");
DEFINE_double(duration, -1.0, "duration in seconds, -1 means till end");
DEFINE_int32(scan_wait_ms, 50, "sleep after each scan, so rviz keeps up; 0 runs as fast as possible");
std::atomic<bool> if_exit{false};  // set by the signal handler, read by the reader thread
void SigHandle(int sig) {
    if_exit = true;
    LOG(INFO) << "Catch Kill Signal";
}
int main(int argc, char **argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    const std::string bag_file = FLAGS_bag_file;
    const std::string config_file = FLAGS_config_file;
    const std::string output_dir = FLAGS_output_dir;
    fs::create_directories(output_dir);
    // glog
    FLAGS_stderrthreshold = google::INFO;
    FLAGS_colorlogtostderr = true;
    google::InitGoogleLogging(argv[0]);

    // ros
    ros::init(argc, argv, "gp_lio", ros::init_options::AnonymousName);  // parallel runs must not kill each other
    ros::NodeHandle nh;

    // gp mapping
    auto mapping = std::make_shared<kuma_lio::GpMapping>();
    mapping->output_dir = output_dir;
    if (!mapping->Init(config_file)) {
        LOG(ERROR) << "gp mapping init failed.";
        return -1;
    }
    mapping->InitialPublishers(nh);

    // handle ctrl-c
    signal(SIGINT, SigHandle);

    // read the bag
    LOG(INFO) << "Opening rosbag, be patient";
    rosbag::Bag bag(bag_file, rosbag::bagmode::Read);
    if (!bag.isOpen()) {
        LOG(ERROR) << "Failed to open bag";
        return -1;
    }
    rosbag::View full_view(bag);
    ros::Time bag_start = full_view.getBeginTime();
    ros::Time bag_end = full_view.getEndTime();
    ros::Time start_time = bag_start + ros::Duration(FLAGS_start);

    ros::Time end_time;
    if (FLAGS_duration < 0) {
        end_time = bag_end;
    } else {
        end_time = start_time + ros::Duration(FLAGS_duration);
        if (end_time > bag_end) {
            end_time = bag_end;
        }
    }
    LOG(INFO) << "Go!";
    // LiDAR-only: the IMU topic is not read at all
    std::vector<std::string> topics = {mapping->param->lidar_topic_};
    if (mapping->param->imu_enable_) topics.push_back(mapping->param->imu_topic_);
    rosbag::View view(bag, rosbag::TopicQuery(topics), start_time, end_time);
    // the time origin: the first IMU stamp, or the first scan stamp when LiDAR-only
    for (const rosbag::MessageInstance &m : view) {
        double start_offset_time = std::numeric_limits<double>::quiet_NaN();
        if (mapping->param->imu_enable_) {
            auto imu_msg = m.instantiate<sensor_msgs::Imu>();
            if (m.getTopic() == mapping->param->imu_topic_ && imu_msg) start_offset_time = imu_msg->header.stamp.toSec();
        } else if (m.getTopic() == mapping->param->lidar_topic_) {
            if (auto livox_msg = m.instantiate<livox_ros_driver::CustomMsg>()) {
                start_offset_time = livox_msg->header.stamp.toSec();
            } else if (auto cloud_msg = m.instantiate<sensor_msgs::PointCloud2>()) {
                start_offset_time = cloud_msg->header.stamp.toSec();
            }
            start_offset_time += mapping->param->lidar_time_offset_;
        }
        if (std::isnan(start_offset_time)) continue;
        CHECK(std::isnan(kuma_lio::global_offset_time));
        kuma_lio::global_offset_time = start_offset_time;
        LOG(INFO) << "Offset time: " << std::fixed << start_offset_time;
        break;
    }

    // The reader thread reads and decodes the bag and builds the lidar scans; this thread takes the items in bag
    // order and does everything that touches the state, so the result is the one of a single loop.
    BagQueue queue(64);
    std::thread reader([&]() {
        const auto &prm = mapping->param;
        for (const rosbag::MessageInstance &m : view) {
            if (if_exit) break;
            BagItem item;
            if (m.getTopic() == prm->lidar_topic_) {
                if (auto livox_msg = m.instantiate<livox_ros_driver::CustomMsg>()) {
                    item.kind = BagItem::kLidar;
                    item.scan = mapping->ScanFromLivox(livox_msg);
                } else if (auto point_cloud_msg = m.instantiate<sensor_msgs::PointCloud2>()) {
                    item.kind = BagItem::kLidar;
                    item.scan = mapping->ScanFromPCL(point_cloud_msg);
                }
            } else if (m.getTopic() == prm->imu_topic_) {
                if ((item.imu = m.instantiate<sensor_msgs::Imu>())) item.kind = BagItem::kImu;
            }
            if (item.kind != BagItem::kEnd) queue.Push(std::move(item));
        }
        queue.Push(BagItem());  // kEnd
    });
    const std::uint32_t wait_time_us = std::max(0, FLAGS_scan_wait_ms) * 1000;
    for (BagItem item = queue.Pop(); item.kind != BagItem::kEnd; item = queue.Pop()) {
        switch (item.kind) {
            case BagItem::kLidar:
                mapping->PushScan(item.scan);
                mapping->Run();
                if (wait_time_us > 0) usleep(wait_time_us);
                break;
            case BagItem::kImu:
                mapping->IMUCallBack(item.imu);
                break;
            default:
                break;
        }
    }
    reader.join();

    LOG(INFO) << "Finish bag iteration";
    mapping->Finish();
    mapping->Savetrajectory();

    return 0;
}
