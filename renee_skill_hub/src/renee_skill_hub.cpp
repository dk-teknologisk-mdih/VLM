#include <renee_skill_hub/renee_skill_hub.h>

namespace renee_skill_hub {

ReneeSkillHub::ReneeSkillHub(
    std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node) {
  // Copy params
  node_ = node;

  // Create callback group & executor for service client management
  callback_group_ = node_->create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive, false);
  callback_group_executor_ =
      std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  callback_group_executor_->add_callback_group(
      callback_group_, node_->get_node_base_interface());
}

ReneeSkillHub::~ReneeSkillHub() {}

bool ReneeSkillHub::configure() {
  std::vector<double> xyz(3, 0), rpy(3, 0);

  // Retrieve parameters
  RCLCPP_INFO(node_->get_logger(), "Retrieving parameters...");

  // Initialize the parameter handler
  try {
    // Create the parameter listener and get the parameters
    param_listener_ = std::make_shared<renee_skill_hub::ParamListener>(node_);
    params_ = param_listener_->get_params();
  } catch (const std::exception &e) {
    RCLCPP_ERROR(node_->get_logger(), "Error retrieving parameters");
    return false;
  }

  return true;
}

bool ReneeSkillHub::activate() {
  // Init actions
  place_motor_action_server_ = rclcpp_action::create_server<PlaceMotor>(
      node_, std::string(node_->get_name()) + "/place_motor",
      std::bind(&ReneeSkillHub::placeMotorGoalCB, this, _1, _2),
      std::bind(&ReneeSkillHub::placeMotorCancelCB, this, _1),
      std::bind(&ReneeSkillHub::placeMotorAcceptedCB, this, _1));

  RCLCPP_INFO(node_->get_logger(), "%s'Place motor'%s action active 🚀",
              COLOR_GREEN, COLOR_RESET);

  return true;
}

bool ReneeSkillHub::deactivate() {
  // Actions
  place_motor_action_server_.reset();

  return true;
}

bool ReneeSkillHub::cleanup() { return true; }

bool ReneeSkillHub::shutdown() {
  // Actions
  place_motor_action_server_.reset();

  return true;
}

rclcpp_action::GoalResponse ReneeSkillHub::placeMotorGoalCB(
    const rclcpp_action::GoalUUID &uuid,
    std::shared_ptr<const typename PlaceMotor::Goal> goal) {
  RCLCPP_INFO(node_->get_logger(),
              "'PLACE MOTOR' - Received goal request with ID %s",
              goal->id.c_str());
  (void)uuid;
  return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse ReneeSkillHub::placeMotorCancelCB(
    const std::shared_ptr<rclcpp_action::ServerGoalHandle<PlaceMotor>>
        goal_handle) {
  RCLCPP_INFO(node_->get_logger(),
              "'PLACE MOTOR' - Received request to cancel goal");
  (void)goal_handle;
  return rclcpp_action::CancelResponse::ACCEPT;
}

void ReneeSkillHub::placeMotorAcceptedCB(
    const std::shared_ptr<rclcpp_action::ServerGoalHandle<PlaceMotor>>
        goal_handle) {
  auto execute_in_thread = [this, goal_handle]() {
    return this->executePlaceMotor(goal_handle);
  };
  std::thread{execute_in_thread}.detach();
}

void ReneeSkillHub::executePlaceMotor(
    const std::shared_ptr<GoalHandlePlaceMotor> goal_handle) {

  // Declare action vars
  std::shared_ptr<PlaceMotor::Result> result =
      std::make_shared<PlaceMotor::Result>();
  auto goal = goal_handle->get_goal();

  // Get initial time
  std::chrono::time_point<std::chrono::high_resolution_clock> start_time =
      std::chrono::high_resolution_clock::now();

  // Do things

  // Finish
  RCLCPP_INFO(node_->get_logger(), "PLACE MOTOR successfully executed");
  sendResult(goal_handle, result, goal->id, true,
             "PLACE MOTOR successfully executed", 0, "", start_time);
  return;
}

} // namespace renee_skill_hub
