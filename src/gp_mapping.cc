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

#include "gp_mapping.h"

#include <nav_msgs/Path.h>
#include <pcl/common/transforms.h>
#include <pcl_conversions/pcl_conversions.h>
#include <tf/transform_broadcaster.h>
#include <boost/filesystem.hpp>
#include <unordered_map>

namespace fs = boost::filesystem;

namespace kuma_lio {
double global_offset_time = std::numeric_limits<double>::quiet_NaN();

namespace {
void SortByTime(const PointCloud::Ptr& scan) {
    std::sort(scan->points.begin(), scan->points.end(),
              [](const Point& a, const Point& b) { return a.GetTimeNs() < b.GetTimeNs(); });
}
}  // namespace

bool GpMapping::Init(const std::string& config_fname) {
    LOG(INFO) << "init gp mapping from " << config_fname;
    Eigen::setNbThreads(1);
    param = std::make_shared<GpParam>();
    param->LoadFromYaml(config_fname);
    preprocess_ = std::make_shared<PointCloudPreprocess>();
    preprocess_->param = param->Preprocess();

    gp_lio_ = std::make_shared<GP_LIO>();
    gp_lio_->param = param;
    gp_lio_->Init();

    if (param->bag_save_en_) {
        bag_.open((fs::path(output_dir) / "dump.bag").string(), rosbag::bagmode::Write);
        if (!bag_.isOpen()) {
            throw std::runtime_error("Could not open bag");
        }
    }
    return true;
}

void GpMapping::InitialPublishers(ros::NodeHandle& nh) {
    pub_laser_cloud_world_ = nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered", 100000);
    pub_laser_cloud_effect_world_ = nh.advertise<sensor_msgs::PointCloud2>("/cloud_registered_effect_world", 100000);
    pub_odom_aft_mapped_ = nh.advertise<nav_msgs::Odometry>("/Odometry", 100000);
    pub_path_ = nh.advertise<nav_msgs::Path>("/path", 100000);
}

void GpMapping::AddScanToBuffer(const PointCloud::Ptr& scan) {
    if (scan->empty()) {
        LOG(INFO) << "empty in scan, no points pushed into buffer";
        return;
    }
    int skip_scan_points = 0;
    for (int i = 0; i < scan->size(); ++i) {
        if (points_buffer_.empty()) {
            points_buffer_.push_back(scan->at(i));
            continue;
        }
        if (points_buffer_.back().GetTimeNs() <= scan->at(i).GetTimeNs()) {
            points_buffer_.push_back(scan->at(i));
        } else {
            skip_scan_points++;
        }
    }

    if (skip_scan_points != 0)
        LOG(INFO) << "skip " << skip_scan_points << " scan points for timestamp of point error, " << scan->size()
                  << " points total";
}

void GpMapping::PushScan(const PointCloud::Ptr& scan) {
    if (!scan) return;
    std::lock_guard<std::mutex> lock(mtx_buffer_);
    AddScanToBuffer(scan);
}

PointCloud::Ptr GpMapping::ScanFromPCL(const sensor_msgs::PointCloud2::ConstPtr& msg) const {
    double timestamp = msg->header.stamp.toSec();

    // time offset
    timestamp += param->lidar_time_offset_;
    if (std::isnan(global_offset_time) || timestamp < global_offset_time) return nullptr;
    timestamp = timestamp - global_offset_time;
    PointCloud::Ptr scan(new PointCloud());
    switch (LidarTypeFromString(param->lidar_type)) {
        case LidarType::OUSTER:
            scan = preprocess_->OusterHandler(msg, S_TO_NS(timestamp));
            break;
        case LidarType::HESAI:
            scan = preprocess_->HesaiHandler(msg, S_TO_NS(timestamp));
            break;
        case LidarType::ROBOSENSE:
            scan = preprocess_->RobosenseHandler(msg, S_TO_NS(timestamp));
            break;
        case LidarType::VELODYNE_POINTCLOUD2:
            scan = preprocess_->VelodynePointsHandler(msg, S_TO_NS(timestamp));
            break;
        default:
            throw std::logic_error("unknown lidar type");
    }
    SortByTime(scan);
    return scan;
}

PointCloud::Ptr GpMapping::ScanFromLivox(const livox_ros_driver::CustomMsg::ConstPtr& msg) const {
    double timestamp = msg->header.stamp.toSec();

    // time offset
    timestamp += param->lidar_time_offset_;
    if (std::isnan(global_offset_time) || timestamp < global_offset_time) return nullptr;
    timestamp = timestamp - global_offset_time;
    PointCloud::Ptr scan = preprocess_->LivoxHandler(msg, S_TO_NS(timestamp));
    SortByTime(scan);
    return scan;
}

void GpMapping::IMUCallBack(const sensor_msgs::Imu::ConstPtr& msg_in) {
    std::lock_guard<std::mutex> lock(mtx_buffer_);
    double timestamp = msg_in->header.stamp.toSec();
    if (std::isnan(global_offset_time) || timestamp < global_offset_time) return;
    timestamp = timestamp - global_offset_time;
    // push to buffer
    Imu imu;
    imu.time_ns = S_TO_NS(timestamp);
    imu.angular_velocity.x() = msg_in->angular_velocity.x;
    imu.angular_velocity.y() = msg_in->angular_velocity.y;
    imu.angular_velocity.z() = msg_in->angular_velocity.z;
    imu.linear_acceleration.x() = msg_in->linear_acceleration.x;
    imu.linear_acceleration.y() = msg_in->linear_acceleration.y;
    imu.linear_acceleration.z() = msg_in->linear_acceleration.z;
    if (param->acc_ratio_) imu.linear_acceleration *= GP_LIO::GRAVITY_NORM;
    imu_buffer_.emplace_back(imu);
}

void GpMapping::Run() {
    // static start: the first INIT_SPAN of points seed the map at the initial pose, and the IMU samples of the same
    // interval give gravity (roll, pitch) and the gyroscope bias (doc Section 11.1). LiDAR-only: the world frame is the
    // first body frame and the biases stay zero (nothing observes them)
    static constexpr int64_t INIT_SPAN = S_TO_NS(0.5);
    static constexpr int kMinInitImu = 10;
    if (!if_localmap_initialized) {
        const bool use_imu = param->imu_enable_;
        if (points_buffer_.empty() || (use_imu && imu_buffer_.empty())) return;
        // the first node is the first multiple of the node spacing after the init span
        const int64_t end_time_ns = points_buffer_.front().GetTimeNs() + INIT_SPAN;
        if (points_buffer_.back().GetTimeNs() < end_time_ns || (use_imu && imu_buffer_.back().time_ns < end_time_ns)) {
            LOG(INFO) << "buffer is not enough, wait";
            return;
        }
        const int64_t t0_ns = (end_time_ns + param->dt_ns - 1) / param->dt_ns * param->dt_ns;

        Vec3 bg0 = Vec3::Zero();
        q0_ = Eigen::Quaterniond::Identity();
        if (use_imu) {
            Vec3 acc_sum = Vec3::Zero(), gyro_sum = Vec3::Zero();
            int n_imu = 0;
            for (const Imu& imu : imu_buffer_) {
                if (imu.time_ns >= t0_ns) break;
                acc_sum += imu.linear_acceleration;
                gyro_sum += imu.angular_velocity;
                n_imu++;
            }
            CHECK_GE(n_imu, kMinInitImu) << "too few IMU samples in the init interval";
            const Vec3 gravity_body = (acc_sum / n_imu).normalized() * GP_LIO::GRAVITY_NORM;
            Mat3 R0 = Eigen::Quaterniond::FromTwoVectors(gravity_body.normalized(), Vec3(0, 0, 1)).toRotationMatrix();
            const double yaw = std::atan2(R0(1, 0), R0(0, 0));
            R0 = Eigen::AngleAxisd(-yaw, Vec3::UnitZ()).toRotationMatrix() * R0;
            q0_ = Eigen::Quaterniond(R0);
            gp_lio_->gravity = q0_ * gravity_body;
            bg0 = gyro_sum / n_imu;
            LOG(INFO) << "Static init from " << n_imu << " IMU samples: gravity " << gp_lio_->gravity.transpose()
                      << " gyro bias " << bg0.transpose();
        } else {
            LOG(INFO) << "LiDAR-only: no IMU, the world frame is the first body frame";
        }

        PointCloud::Ptr init_points(new PointCloud);
        while (!points_buffer_.empty() && points_buffer_.front().GetTimeNs() < t0_ns) {
            init_points->emplace_back(points_buffer_.front());
            points_buffer_.pop_front();
        }
        while (!imu_buffer_.empty() && imu_buffer_.front().time_ns < t0_ns) {
            imu_buffer_.pop_front();
        }

        if (init_points->size() < 100) {
            LOG(WARNING) << "only " << init_points->size() << " points for map init, waiting";
            return;
        }
        if (param->ds_window_voxel > 0) UniformSample(*init_points, param->ds_window_voxel);
        PointCloud::Ptr init_points_world(new PointCloud);
        Pose3 world_from_lidar(q0_, Vec3::Zero());
        world_from_lidar = world_from_lidar * param->extrin_il_;
        pcl::transformPointCloud(*init_points, *init_points_world, world_from_lidar.Mat4d(), true);
        std::vector<Vec3> init_ps;
        init_ps.reserve(init_points_world->size());
        for (const Point& pt : init_points_world->points) init_ps.push_back(pt.getVector3fMap().cast<double>());
        gp_lio_->SeedMap(init_ps);
        gp_lio_->InitState(q0_, t0_ns, bg0);
        if_localmap_initialized = true;
        LOG(INFO) << "localmap initialized with " << init_points_world->size() << " points, first node at "
                  << NS_TO_S(t0_ns) << " s";
        return;
    }

    while (CollectMeasures(gp_lio_->WindowEndNs())) {
        Timer t_part;
        gp_lio_->ProcessMeasurement(measures_);
        ApplyCorrections();
        t_part.ElapsedMiniSeconds(true);
        PublishROSMsg();
        PostUpdate();
        TimeProfiler::Instance().Add("gp/5_output", t_part.ElapsedMiniSeconds(true));
        gp_lio_->Shift();
        TimeProfiler::Instance().Add("gp/6_predict", t_part.ElapsedMiniSeconds(true));
    }
}

bool GpMapping::CollectMeasures(const std::int64_t& meas_end) {
    if (points_buffer_.empty()) return false;
    const bool use_imu = param->imu_enable_;
    if (use_imu && imu_buffer_.empty()) return false;

    // buffer is not beyond the measures end
    if (use_imu && imu_buffer_.back().time_ns < meas_end) return false;
    if (points_buffer_.back().GetTimeNs() < meas_end) return false;

    // push the imu data
    measures_.imu_.clear();
    while (!imu_buffer_.empty() && imu_buffer_.front().time_ns < meas_end) {
        measures_.imu_.emplace_back(imu_buffer_.front());
        imu_buffer_.pop_front();
    }
    // push the lidar points data
    measures_.lidar_->clear();
    while (!points_buffer_.empty() && points_buffer_.front().GetTimeNs() < meas_end) {
        measures_.lidar_->emplace_back(points_buffer_.front());
        points_buffer_.pop_front();
    }
    measures_.mea_end_ = meas_end;

    if (measures_.lidar_->empty()) {
        LOG(INFO) << "Empty lidar points in measures";
    }
    return true;
}

// lba.async_feedback: a delayed BA also corrected the end nodes of the windows since its frame closed
void GpMapping::ApplyCorrections() {
    const auto corrections = gp_lio_->TakeCorrections();
    auto it = trajectory_.rbegin();
    for (auto c = corrections.rbegin(); c != corrections.rend(); ++c) {
        const double t = global_offset_time + c->first * 1e-9;
        while (it != trajectory_.rend() && it->time != t) ++it;
        if (it == trajectory_.rend()) break;
        it->pose = c->second;
    }
}

void GpMapping::PostUpdate() {
    // the newest node of the updated window, the zero-latency pose (RESPLE logs the newest instant of its spline)
    const int64_t node_time_ns = gp_lio_->WindowEndNs();
    trajectory_.emplace_back(global_offset_time + node_time_ns * 1e-9, gp_lio_->NodePose(1));
    rates_.push_back((Eigen::Matrix<double, 7, 1>() << global_offset_time + node_time_ns * 1e-9, gp_lio_->NodeRates(1))
                         .finished());
}

void GpMapping::PublishROSMsg() {
    PublishOdometry(gp_lio_->NodePose(1), gp_lio_->WindowEndNs());
    PublishFrameWorld();
    PublishFrameEffectWorld();
}

void GpMapping::PublishOdometry(const Eigen::Isometry3d& pub_pose, std::int64_t time_ns) {
    nav_msgs::Odometry body_odometry;
    geometry_msgs::PoseStamped pose_stamped;
    pose_stamped.pose.position.x = pub_pose.translation().x();
    pose_stamped.pose.position.y = pub_pose.translation().y();
    pose_stamped.pose.position.z = pub_pose.translation().z();
    Eigen::Quaterniond q(pub_pose.linear());
    pose_stamped.pose.orientation.x = q.x();
    pose_stamped.pose.orientation.y = q.y();
    pose_stamped.pose.orientation.z = q.z();
    pose_stamped.pose.orientation.w = q.w();
    ros::Time ros_stamp = ros::Time().fromSec(NS_TO_S(time_ns));
    pose_stamped.header.stamp = ros_stamp;
    pose_stamped.header.frame_id = "world";

    body_odometry.header.frame_id = "world";
    body_odometry.child_frame_id = "body";
    body_odometry.header.stamp = ros_stamp;
    body_odometry.pose.pose = pose_stamped.pose;

    // publish
    static nav_msgs::Path path;
    static int call_once = [&]() {
        path.header.frame_id = "world";
        path.header.stamp = ros_stamp;
        return 0;
    }();
    if (pub_odom_aft_mapped_) pub_odom_aft_mapped_.publish(body_odometry);
    path.poses.push_back(pose_stamped);
    if (pub_path_) pub_path_.publish(path);
    if (bag_.isOpen()) bag_.write("/Odometry", ros_stamp, pose_stamped);
    if (bag_.isOpen()) bag_.write("/path", ros_stamp, path);

    // transform broadcast
    static tf::TransformBroadcaster br;
    tf::Transform transform;
    tf::Quaternion tf_q;
    tf::Vector3 t;
    t.setX(pub_pose.translation().x());
    t.setY(pub_pose.translation().y());
    t.setZ(pub_pose.translation().z());
    tf_q.setX(q.x());
    tf_q.setY(q.y());
    tf_q.setZ(q.z());
    tf_q.setW(q.w());
    transform.setOrigin(t);
    transform.setRotation(tf_q);
    br.sendTransform(tf::StampedTransform(transform, body_odometry.header.stamp, "world", "body"));
}

void GpMapping::PublishFrameWorld() {
    if (gp_lio_->pt_meas.empty()) return;
    ros::Time ros_stamp = ros::Time().fromSec(NS_TO_S(gp_lio_->WindowEndNs()));
    PointCloud::Ptr points_world(new PointCloud);
    points_world->reserve(gp_lio_->pt_meas.size());
    for (int i = 0; i < gp_lio_->pt_meas.size(); ++i) {
        Point point{};
        point.getVector3fMap() = gp_lio_->pt_meas[i].point_world.cast<float>();
        points_world->push_back(point);
    }
    sensor_msgs::PointCloud2 scan_msg;
    pcl::toROSMsg(*points_world, scan_msg);
    scan_msg.header.stamp = ros_stamp;
    scan_msg.header.frame_id = "world";
    if (pub_laser_cloud_world_) pub_laser_cloud_world_.publish(scan_msg);
    if (bag_.isOpen()) bag_.write("/cloud_registered", ros_stamp, scan_msg);
}

void GpMapping::PublishFrameEffectWorld() {
    if (gp_lio_->pt_meas.empty()) return;
    ros::Time ros_stamp = ros::Time().fromSec(NS_TO_S(gp_lio_->WindowEndNs()));
    PointCloud::Ptr eff_points(new PointCloud);
    eff_points->reserve(gp_lio_->pt_meas.size());
    for (int i = 0; i < gp_lio_->pt_meas.size(); ++i) {
        if (!gp_lio_->pt_meas[i].if_valid) continue;
        Point point{};
        point.getVector3fMap() = gp_lio_->pt_meas[i].point_world.cast<float>();
        eff_points->push_back(point);
    }
    sensor_msgs::PointCloud2 eff_scan_msg;
    pcl::toROSMsg(*eff_points, eff_scan_msg);
    eff_scan_msg.header.stamp = ros_stamp;
    eff_scan_msg.header.frame_id = "world";
    if (pub_laser_cloud_effect_world_) pub_laser_cloud_effect_world_.publish(eff_scan_msg);
    if (bag_.isOpen()) bag_.write("/cloud_registered_effect_world", ros_stamp, eff_scan_msg);
}

void GpMapping::Savetrajectory() {
    gp_lio_->FlushBA();
    ApplyCorrections();
    LOG(INFO) << "Save states in imu frame";
    TrajectoryGenerator::save_to_tumtxt(trajectory_, (fs::path(output_dir) / "traj_log.txt").string());
    {  // knot rates at the update time (zero latency; delayed BA corrections of the poses are not applied here)
        std::ofstream f((fs::path(output_dir) / "traj_rates.txt").string());
        f << "# time wx_B wy_B wz_B vx_W vy_W vz_W (rad/s, m/s)\n" << std::fixed;
        for (const auto& r : rates_)
            f << std::setprecision(6) << r[0] << std::setprecision(9) << ' ' << r[1] << ' ' << r[2] << ' ' << r[3] << ' '
              << r[4] << ' ' << r[5] << ' ' << r[6] << '\n';
    }
    {  // BA feedback diagnostics (gp_lio.h)
        std::ofstream f((fs::path(output_dir) / "fb_residual.txt").string());
        f << "# time points_used rms_prior median_prior rms_last (m)\n" << std::fixed << std::setprecision(6);
        for (const auto& r : gp_lio_->prior_residual_)
            f << global_offset_time + r[0] * 1e-9 << ' ' << r[1] << ' ' << r[2] << ' ' << r[3] << ' ' << r[4] << '\n';
        std::ofstream g((fs::path(output_dir) / "fb_discrepancy.txt").string());
        g << "# frame_closure_time e_p e_r (m, rad)\n" << std::fixed << std::setprecision(6);
        for (const auto& r : gp_lio_->discrepancy_)
            g << global_offset_time + r[0] * 1e-9 << ' ' << r[1] << ' ' << r[2] << '\n';
        std::ofstream h((fs::path(output_dir) / "fb_ba_poses.txt").string());
        h << "# frame_closure_time | odometry end pose px py pz qx qy qz qw | BA-refined pose px py pz qx qy qz qw\n"
          << std::fixed << std::setprecision(9);
        std::ofstream hv((fs::path(output_dir) / "fb_velocity.txt").string());
        hv << "# time (current window end) | end-node velocity v_W before the feedback | after\n" << std::fixed;
        for (const auto& r : gp_lio_->fb_velocity_) {
            hv << std::setprecision(6) << global_offset_time + r[0] * 1e-9 << std::setprecision(9);
            for (int i = 1; i < 7; ++i) hv << ' ' << r[i];
            hv << '\n';
        }
        std::ofstream hp((fs::path(output_dir) / "fb_p2pl.txt").string());
        hp << "# time (current window end) | n_before n_after n_both | mean|r| before after | rms r before after\n"
           << std::fixed;
        for (const auto& r : gp_lio_->fb_p2pl_) {
            hp << std::setprecision(6) << global_offset_time + r[0] * 1e-9 << std::setprecision(9);
            for (int i = 1; i < 8; ++i) hp << ' ' << r[i];
            hp << '\n';
        }
        for (const auto& r : gp_lio_->ba_poses_) {
            h << std::setprecision(6) << global_offset_time + r[0] * 1e-9 << std::setprecision(9);
            for (int i = 1; i < 15; ++i) h << ' ' << r[i];
            h << '\n';
        }
    }
    LOG(INFO) << "timing [ms]:\n" << TimeProfiler::Instance().Report();
    if (!TimeProfiler::Instance().Save((fs::path(output_dir) / "timing.txt").string()))
        LOG(WARNING) << "could not write " << output_dir << "/timing.txt";
    if (!TimeProfiler::Instance().SaveSamples((fs::path(output_dir) / "timing_samples.csv").string()))
        LOG(WARNING) << "could not write " << output_dir << "/timing_samples.csv";
}

void GpMapping::Finish() {
    bag_.close();
}

}  // namespace kuma_lio
