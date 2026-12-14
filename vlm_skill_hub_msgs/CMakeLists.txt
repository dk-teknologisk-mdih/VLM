cmake_minimum_required(VERSION 3.8)
project(vlm_skill_hub_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/AddDepthToDetections.action"
  "action/AskSkipValidation.action"
  "action/BuildCodePrompt.action"
  "action/CaptureImage.action"
  "action/ConnectRobot.action"
  "action/ConvertPlanTo3d.action"
  "action/DescribeError.action"
  "action/DetectBlocks.action"
  "action/DetectInspectionWaypoints.action"
  "action/DetectObjects.action"
  "action/DetectTargetLocation.action"
  "action/DrawPoints.action"
  "action/ExtractCodeBlock.action"
  "action/FixRobotCode.action"
  "action/GenerateRobotCode.action"
  "action/GetUserInput.action"
  "action/HumanReview.action"
  "action/LoadCodeFile.action"
  "action/LoadModuleOnRobot.action"
  "action/LoadPlanFile.action"
  "action/OrderInspectionWaypoints.action"
  "action/PlanStackingWaypoints.action"
  "action/PrepareModule.action"
  "action/Simulate.action"
  "action/StartExecution.action"
  "action/TransferModule.action"
  "action/VerifyInspectionWaypoints.action"
  "action/VerifyOrderedInspectionPath.action"
  "action/VerifySyntax.action"
  DEPENDENCIES sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
