cmake_minimum_required(VERSION 3.5)
project(faster_lio)

set(DEFAULT_BUILD_TYPE "Release")

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS_DEBUG "-g -ggdb")

find_package(catkin REQUIRED COMPONENTS
        geometry_msgs
        nav_msgs
        sensor_msgs
        roscpp
        rospy
        std_msgs
        pcl_ros
        tf
        eigen_conversions
)

find_package(Eigen3 REQUIRED)
find_package(PCL 1.8 REQUIRED)
add_definitions(-DPCL_NO_PRECOMPILE)
find_package(yaml-cpp REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(Ceres REQUIRED)
find_package(GTSAM REQUIRED)
find_package(OpenMP REQUIRED)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
include_directories(
        ${catkin_INCLUDE_DIRS}
        ${EIGEN3_INCLUDE_DIR}
        ${PCL_INCLUDE_DIRS}
        ${PYTHON_INCLUDE_DIRS}
        ${yaml-cpp_INCLUDE_DIRS}
        ${CERES_INCLUDE_DIRS}
        ${GTSAM_INCLUDE_DIR}
        include
)


include_directories(src)
set(RTKLIB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/RTKLIB)
file(GLOB RTKLIB_SRCS CONFIGURE_DEPENDS ${RTKLIB_DIR}/src/*.c)
list(APPEND RTKLIB_SRCS
        ${RTKLIB_DIR}/src/rcv/binex.c
        ${RTKLIB_DIR}/src/rcv/crescent.c
        ${RTKLIB_DIR}/src/rcv/javad.c
        ${RTKLIB_DIR}/src/rcv/novatel.c
        ${RTKLIB_DIR}/src/rcv/nvs.c
        ${RTKLIB_DIR}/src/rcv/rt17.c
        ${RTKLIB_DIR}/src/rcv/septentrio.c
        ${RTKLIB_DIR}/src/rcv/skytraq.c
        ${RTKLIB_DIR}/src/rcv/swiftnav.c
        ${RTKLIB_DIR}/src/rcv/ublox.c
        ${RTKLIB_DIR}/src/rcv/unicore.c
)

add_library(rtklib STATIC ${RTKLIB_SRCS})
set_target_properties(rtklib PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
target_include_directories(rtklib PUBLIC ${RTKLIB_DIR}/src)
target_compile_definitions(rtklib PUBLIC
        ENAGLO ENAGAL ENAQZS ENACMP ENAIRN
        NFREQ=3 NEXOBS=3 SVR_REUSEADDR)

target_compile_options(rtklib PRIVATE -w)
target_link_libraries(rtklib PUBLIC m pthread)
foreach (rtklib_app rnx2rtkp convbin pos2kml)
        add_executable(${rtklib_app} ${RTKLIB_DIR}/app/consapp/${rtklib_app}/${rtklib_app}.c)
        target_link_libraries(${rtklib_app} rtklib)
        target_compile_options(${rtklib_app} PRIVATE -w)
endforeach ()
add_library(${PROJECT_NAME}
        src/laser_mapping.cc
        src/pointcloud_preprocess.cc
        src/pose3.cpp
        src/rgb_image.cpp
        src/stamp_pose.cpp
        src/local_ba.cpp
        src/gnss_epoch.cpp
        src/fast_lio.cpp
        src/loop_closure.cpp
        src/timer.cpp
        )

target_include_directories(${PROJECT_NAME} PRIVATE third_party/stb)
target_link_libraries(${PROJECT_NAME}
        faster_pgo
        ${catkin_LIBRARIES}
        ${PCL_LIBRARIES}
        ${CERES_LIBRARIES}
        ${OpenMP_CXX_LIBRARIES}
        glog
        yaml-cpp
        gtsam
        rtklib
        gflags
        dw
        )

add_executable(run_mapping_offline app/run_mapping_offline.cc)
target_link_libraries(run_mapping_offline
        ${PROJECT_NAME}
        )

# RESPLE spline LIO on an ikd-tree local map: its own sources, nothing of the library above.
# run_resple reads a rosbag, run_resple_online subscribes to the topics.
set(RESPLE_SOURCES
        src/resple_mapping.cc
        src/resple_lio.cpp
        src/spline_state.cpp
        src/pointcloud_preprocess.cc
        src/ikd-Tree/ikd_Tree.cpp
        src/pose3.cpp
        src/stamp_pose.cpp
        src/timer.cpp
        )
foreach(resple_app run_resple run_resple_online)
    add_executable(${resple_app} app/${resple_app}.cc ${RESPLE_SOURCES})
    # common_lib.h includes the RTKLIB headers
    target_link_libraries(${resple_app}
            rtklib
            ${catkin_LIBRARIES}
            ${PCL_LIBRARIES}
            ${OpenMP_CXX_LIBRARIES}
            glog
            yaml-cpp
            gflags
            )
endforeach()

add_executable(run_gp
        app/run_gp.cc
        src/gp_model.cc
        src/gp_mapping.cc
        src/gp_lio.cpp
        src/gp_ba.cpp
        src/octo_map.cpp
        src/pointcloud_preprocess.cc
        src/pose3.cpp
        src/stamp_pose.cpp
        src/timer.cpp
        src/time_profiler.cpp
        )
target_link_libraries(run_gp
        rtklib
        ${catkin_LIBRARIES}
        ${PCL_LIBRARIES}
        ${OpenMP_CXX_LIBRARIES}
        glog
        yaml-cpp
        gflags
        )

# simulation after arXiv:2307.00637 Sec. V-C: the GP two-node filter vs CTE-MLO's single-state filter (Eigen only)
add_executable(gp_case_study app/gp_case_study.cc)
target_link_libraries(gp_case_study gflags)

# pose graph optimization: its own library and executable, nothing here depends on the odometry;
# the odometry library links it for the coupled loop closure (src/loop_closure.cpp)
add_library(faster_pgo STATIC
        src/pgo/pgo_param.cc
        src/pgo/plane_cloud.cc
        src/pgo/icp_normal.cc
        src/pgo/btc.cc
        src/pgo/loop_detector.cc
        src/pgo/pose_graph.cc
        src/pgo/pgo_backend.cc
        src/stamp_pose.cpp
        src/timer.cpp
        )
set_target_properties(faster_pgo PROPERTIES POSITION_INDEPENDENT_CODE ON)
# common_lib.h (VOXEL_LOCATION) includes the RTKLIB headers
target_link_libraries(faster_pgo
        rtklib
        ${catkin_LIBRARIES}
        ${PCL_LIBRARIES}
        ${OpenMP_CXX_LIBRARIES}
        glog
        gflags
        yaml-cpp
        gtsam
        )

add_executable(run_pgo app/run_pgo.cc)
target_link_libraries(run_pgo faster_pgo Boost::program_options)

add_executable(run_clean app/run_clean.cc)
target_link_libraries(run_clean ${PCL_LIBRARIES} ${OpenMP_CXX_LIBRARIES} glog yaml-cpp Boost::program_options)

add_executable(run_ba app/run_ba.cc)
target_link_libraries(run_ba faster_pgo Boost::program_options)

add_executable(run_mls app/run_mls.cpp)
target_link_libraries(run_mls ${PROJECT_NAME})

add_executable(run_merge app/run_merge.cpp)
target_link_libraries(run_merge ${PROJECT_NAME})

# structure from motion on the LiDAR map and map colorization, after COLMAP but without linking it (src/sfm)
find_path(SQLite3_INCLUDE_DIR sqlite3.h)
find_library(SQLite3_LIBRARY sqlite3)
if (NOT SQLite3_INCLUDE_DIR OR NOT SQLite3_LIBRARY)
    message(FATAL_ERROR "SQLite3 not found (libsqlite3-dev): run_sfm reads the COLMAP database with it")
endif ()
add_library(kuma_sfm STATIC
        src/sfm/database.cc
        src/sfm/image_io.cc
        src/sfm/reconstruction.cc
        src/sfm/triangulator.cc
        src/sfm/lidar_map.cc
        src/sfm/lidar_ba.cc
        src/sfm/photometric_model.cc
        src/sfm/lidar_colorizer.cc
        src/sfm/lvba.cc
        src/rgb_image.cpp
        )
target_include_directories(kuma_sfm PRIVATE third_party/stb ${SQLite3_INCLUDE_DIR})
# common_lib.h (RgbImage) includes the RTKLIB headers
target_link_libraries(kuma_sfm
        rtklib
        ${PCL_LIBRARIES}
        ${CERES_LIBRARIES}
        ${OpenMP_CXX_LIBRARIES}
        ${SQLite3_LIBRARY}
        glog
        yaml-cpp
        )

add_executable(run_sfm app/run_sfm.cc)
target_link_libraries(run_sfm kuma_sfm Boost::program_options)

add_executable(run_lvba app/run_lvba.cc)
target_link_libraries(run_lvba kuma_sfm Boost::program_options)

add_executable(run_pano_stitch app/run_pano_stitch.cc)
target_include_directories(run_pano_stitch PRIVATE third_party/stb)
target_link_libraries(run_pano_stitch kuma_sfm Boost::program_options)

add_executable(run_colorize app/run_colorize.cc)
target_link_libraries(run_colorize kuma_sfm Boost::program_options)
