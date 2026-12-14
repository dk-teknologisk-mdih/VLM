cmake_minimum_required(VERSION 3.8)
project(renee_skill_hub)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(renee_skill_hub_msgs REQUIRED)

include_directories(SYSTEM include ${EIGEN3_INCLUDE_DIRS})

# Generate parameter library
find_package(generate_parameter_library REQUIRED)

# Generate parameter library
generate_parameter_library(renee_skill_hub_parameters
  config/renee_skill_hub_parameters.yaml
)

# RENEE Skill Hub
add_library(renee_skill_hub
  src/renee_skill_hub.cpp

)

target_link_libraries(
  renee_skill_hub
  ${rclcpp_LIBRARIES}
  renee_skill_hub_parameters
)

ament_target_dependencies(
  renee_skill_hub
  rclcpp
  rclcpp_lifecycle
  rclcpp_service_client_wrapper
  std_srvs
  renee_skill_hub_msgs
)

# Node
add_executable(renee_skill_hub_node src/renee_skill_hub_node.cpp)

target_link_libraries(
  renee_skill_hub_node
  ${rclcpp_LIBRARIES}
  renee_skill_hub
)

ament_target_dependencies(
  renee_skill_hub_node
  rclcpp
  rclcpp_lifecycle
)

# Install node
install(TARGETS renee_skill_hub_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY
  launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
