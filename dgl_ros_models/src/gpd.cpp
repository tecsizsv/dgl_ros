#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <dgl_ros_interfaces/action/sample_grasp_poses.hpp>
#include <Eigen/Dense>
#include <pcl_conversions/pcl_conversions.h>
#include <dgl_ros/util/geometry.hpp>
#include <dgl_ros/util/cloud.hpp>
#include <dgl_ros_models/gpd.hpp>
#include <gpd/grasp_detector.h>
#include <pcl/filters/crop_box.h>
#include <pcl/common/transforms.h>
#include <pcl/common/common.h>
//my code:
#include <chrono>
#include <filesystem>
#include <fstream>
#include <ctime>
#include <iomanip>
#include <sstream>

using dgl_ros_interfaces::action::SampleGraspPoses;
using sensor_msgs::msg::PointCloud2;

typedef pcl::PointCloud<pcl::PointXYZRGB> PointCloudRGB;
typedef pcl::PointCloud<pcl::PointXYZRGBA> PointCloudRGBA;

namespace dgl_models
{

std::string getTimestamp()
{
  const auto now = std::chrono::system_clock::now();
  const auto time = std::chrono::system_clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
    now.time_since_epoch()) % 1000;

  std::ostringstream timestamp;
  timestamp << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S")
            << "." << std::setfill('0') << std::setw(3) << ms.count();

  return timestamp.str();
}

Gpd::Gpd(rclcpp::NodeOptions& options) : GpdAgent(options)
{
  tf_lookup_ = std::make_unique<dgl::util::TransformLookup>(this);

  this->declare_parameter("tf_timeout_seconds", 10);
  this->declare_parameter("gpd_config_path", "/simply_ws/src/dgl_ros/dgl_ros_models/config/gpd_config.yaml");

  gpd_grasp_detector_ = std::make_unique<gpd::GraspDetector>(this->get_parameter("gpd_config_path").as_string());

  tf_lookup_->get_tf_isometry(
    this->get_parameter("world_frame").as_string(),
    this->get_parameter("src_frame0").as_string(),
    this->get_parameter("tf_timeout_seconds").as_int(),
    tf_world_src_);

    //my code: Configure file logging
    this->declare_parameter("enable_file_logging", false);
    this->declare_parameter("log_dir", "");
    this->declare_parameter("experiment_id", "");
    bool enable_file_logging = this->get_parameter("enable_file_logging").as_bool();
    auto log_dir = std::filesystem::path(this->get_parameter("log_dir").as_string()) / "grasp_server";
    auto experiment_id = this->get_parameter("experiment_id").as_string();

    if (enable_file_logging){
      std::filesystem::create_directories(log_dir);
      auto file_path = log_dir / ("grasp_server_" + experiment_id + ".csv");
      metrics_file_.open(file_path);
      metrics_file_ << "timestamp,cycle_id,cloud_point_count,cropped_point_count,gpd_ms\n";
    }
}

SampleGraspPoses::Result::SharedPtr Gpd::actionFromObs(std::shared_ptr<GpdObserver> observer, GoalSharedPtr goal)
{
  const auto& workspace = goal->workspace; // workspace = (xmin xmax ymin ymax zmin zmax)
  const auto cycle_id = goal->cycle_id;

  RCLCPP_INFO(this->get_logger(), "New action received...");
  RCLCPP_INFO_STREAM(this->get_logger(), "Workspace size: " << workspace.size());
  
  // Get the latest observation
  auto [id, msg] = observer->observe();

  // Convert to PCL.
  PointCloudRGB cloud;
  pcl::fromROSMsg(*msg, cloud);
  //pcl::io::savePCDFileASCII ("temp_ros_cloud.pcd", cloud); // Save the point cloud to a PCD file
  
  // Convert to RGBA for cropping and GPD
  auto grasp_cloud = std::make_shared<PointCloudRGBA>();
  pcl::copyPointCloud(cloud, *grasp_cloud);

  //my code: saving original pointcloud size
  const auto cloud_point_count = grasp_cloud->size();

  if(workspace.size() == 6)
  {
    // Workspace corners in the world frame (from the action goal)
    Eigen::Vector3d ws_min_world(workspace[0], workspace[2], workspace[4]);
    Eigen::Vector3d ws_max_world(workspace[1], workspace[3], workspace[5]);
    RCLCPP_INFO_STREAM(this->get_logger(), "Workspace (world) min: " << ws_min_world.transpose() << " | max: " << ws_max_world.transpose());

    // world -> camera transform
    const Eigen::Isometry3d tf_src_world = tf_world_src_.inverse();

    auto cloud_world = std::make_shared<PointCloudRGBA>();
    auto cropped_cloud_world = std::make_shared<PointCloudRGBA>();

    // Step 1: transform cloud from camera to world frame so the workspace box is aligned with the cloud
    pcl::transformPointCloud(*grasp_cloud, *cloud_world, tf_world_src_.cast<float>().matrix());
    
    pcl::PointXYZRGBA min_pt, max_pt;
    pcl::getMinMax3D(*cloud_world, min_pt, max_pt);
    RCLCPP_DEBUG_STREAM(this->get_logger(), "Cloud (world) min: " << min_pt.x << " " << min_pt.y << " " << min_pt.z << " | max: " << max_pt.x << " " << max_pt.y << " " << max_pt.z);
    
    // Corners in the camera frame
    // Eigen::Vector3d ws_corner_a_cam = tf_src_world * ws_min_world;
    // Eigen::Vector3d ws_corner_b_cam = tf_src_world * ws_max_world;

    // Sort vectors
    // Eigen::Vector3d ws_min_cam = ws_corner_a_cam.cwiseMin(ws_corner_b_cam);
    // Eigen::Vector3d ws_max_cam = ws_corner_a_cam.cwiseMax(ws_corner_b_cam);
    // RCLCPP_INFO_STREAM(this->get_logger(), "ws_min_cam: " << ws_min_cam.transpose() << " | ws_max_cam: " << ws_max_cam.transpose());

    // Step 2: Crop the cloud in the world frame
    pcl::CropBox<pcl::PointXYZRGBA> crop_box;
    // crop_box.setMin(ws_min_cam.cast<float>().homogeneous());
    // crop_box.setMax(ws_max_cam.cast<float>().homogeneous());
    // crop_box.setInputCloud(grasp_cloud);
    // crop_box.filter(*grasp_cloud);

    crop_box.setMin(ws_min_world.cast<float>().homogeneous());
    crop_box.setMax(ws_max_world.cast<float>().homogeneous());
    crop_box.setInputCloud(cloud_world);
    crop_box.filter(*cropped_cloud_world);

    // Step 3: transform back cloud from world to camera frame because GPD expects the camera frame
    pcl::transformPointCloud(*cropped_cloud_world, *grasp_cloud, tf_src_world.cast<float>().matrix());

    RCLCPP_INFO_STREAM(this->get_logger(), "Crop: " << cloud_world->size() << " -> " << grasp_cloud->size() << " points");

    if(grasp_cloud->empty())
    {
      RCLCPP_WARN(this->get_logger(), "No points left after cropping to workspace, skipping grasp detection.");

      //my code: Log metrics to file
      if (metrics_file_.is_open())
      {
        metrics_file_ << getTimestamp() << "," << cycle_id << ","<< cloud_point_count << ",0," << std::endl;
      }

      return std::make_shared<SampleGraspPoses::Result>();
    }
  }
  else
  {
    RCLCPP_WARN_STREAM(this->get_logger(), "Workspace has " << workspace.size() << " values, expected 6. Skipping crop."); 
  }

  const auto cropped_point_count = grasp_cloud->size(); //my code: cropped point cloud

  // Convert to GPD.
  RCLCPP_INFO(this->get_logger(), "Preprocess pointcloud...");
  Eigen::Matrix3Xd camera_view_point(3, 1);
  gpd::util::Cloud gpd_cloud(grasp_cloud, 0, camera_view_point);

  auto gpd_start = std::chrono::steady_clock::now(); //my code: timestamp when gpd starts

  gpd_grasp_detector_->preprocessPointCloud(gpd_cloud);

  // Detect grasps
  RCLCPP_INFO(this->get_logger(), "Starting grasp detection...");
  std::vector<std::unique_ptr<gpd::candidate::Hand>> grasps;  
  grasps = gpd_grasp_detector_->detectGrasps(gpd_cloud);  // detect grasp poses in the point cloud

  double gpd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gpd_start).count(); //my code: gpd estimation time

  std::vector<unsigned int> grasp_ids;
  for (unsigned int i = 0; i < grasps.size(); i++)
  {
    grasp_ids.push_back(i);
  }
  RCLCPP_INFO_STREAM(this->get_logger(), "Detected " << grasps.size() << " grasps.");

  // Transform grasps to world frame and build result
  auto result = std::make_shared<SampleGraspPoses::Result>();
  for (auto id : grasp_ids)
  {
    // Transform grasp from camera optical link into frame_id
    const Eigen::Isometry3d transform_opt_grasp =
        Eigen::Translation3d(grasps.at(id)->getPosition()) * Eigen::Quaterniond(grasps.at(id)->getOrientation());
    const Eigen::Isometry3d transform_base_grasp = tf_world_src_ * transform_opt_grasp;
    const Eigen::Vector3d trans = transform_base_grasp.translation();
    const Eigen::Quaterniond rot(transform_base_grasp.rotation());

    // Convert back to PoseStamped
    geometry_msgs::msg::PoseStamped grasp_pose;
    grasp_pose.header.frame_id = "world";
    grasp_pose.pose.position.x = trans.x();
    grasp_pose.pose.position.y = trans.y();
    grasp_pose.pose.position.z = trans.z();

    grasp_pose.pose.orientation.w = rot.w();
    grasp_pose.pose.orientation.x = rot.x();
    grasp_pose.pose.orientation.y = rot.y();
    grasp_pose.pose.orientation.z = rot.z();

    result->grasp_candidates.emplace_back(grasp_pose);
    
    // Grasp is selected based on cost not score
    // Invert score to represent grasp with lowest cost
    result->costs.emplace_back(static_cast<double>(1.0 / grasps.at(id)->getScore()));
  }

  RCLCPP_INFO(this->get_logger(), "Log grasp detection metrics and send result.");

  //my code: Log metrics to file
  if (metrics_file_.is_open())
  {
    metrics_file_ << getTimestamp() << "," << cycle_id << "," << cloud_point_count << ","<< cropped_point_count << ","<< gpd_ms << std::endl;
  }

  return result;
}

std::unique_ptr<PointCloud2> Gpd::obsFromSrcs(std::shared_ptr<PointCloud2> msg)
{
  // Convert to PCL
  auto cloud = std::make_shared<PointCloudRGB>();
  pcl::fromROSMsg(*msg, *cloud);

  // Segementation works best with XYXRGB
  //dgl::util::cloud::removeTable(cloud);

  // Return the final observation
  std::unique_ptr<PointCloud2> cloud_msg = std::make_unique<PointCloud2>();
  pcl::toROSMsg(*cloud, *cloud_msg);
  return cloud_msg;
}
}  // namespace dgl_models

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions options;
  options.allow_undeclared_parameters(true);
  dgl_models::Gpd server(options);
  server.run();
  rclcpp::shutdown();
  return 0;
}