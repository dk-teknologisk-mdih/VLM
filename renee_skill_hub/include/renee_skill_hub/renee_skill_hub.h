#ifndef RENEE_SKILL_HUB
#define RENEE_SKILL_HUB

#define COLOR_RESET "\033[0m"
#define COLOR_RED "\033[31m"
#define COLOR_GREEN "\033[32m"
#define COLOR_YELLOW "\033[33m"

#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

// RENEE Skills
#include <renee_skill_hub_msgs/action/place_motor.hpp>

using std::placeholders::_1;
using namespace std::chrono_literals;

using PlaceMotor = renee_skill_hub_msgs::action::PlaceMotor;
using GoalHandlePlaceMotor = rclcpp_action::ServerGoalHandle<PlaceMotor>;

namespace renee_skill_hub
{
class ReneeSkillHub
{
private:
  // Node
  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node_;

  rclcpp::CallbackGroup::SharedPtr callback_group_;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> callback_group_executor_;

  // Parameter handlers
  renee_skill_hub::Params params_;
  std::shared_ptr<renee_skill_hub::ParamListener> param_listener_;

  // Action servers
  bool executing_action_;

  rclcpp_action::Server<PlaceMotor>::SharedPtr place_motor_action_server_;

  // Place motor
  rclcpp_action::GoalResponse placeMotorGoalCB(const rclcpp_action::GoalUUID& uuid,
                                               std::shared_ptr<const typename PlaceMotor::Goal> goal);
  rclcpp_action::CancelResponse
  placeMotorCancelCB(const std::shared_ptr<rclcpp_action::ServerGoalHandle<PlaceMotor>> goal_handle);
  void placeMotorAcceptedCB(const std::shared_ptr<rclcpp_action::ServerGoalHandle<PlaceMotor>> goal_handle);
  void executePlaceMotor(const std::shared_ptr<GoalHandlePlaceMotor> goal_handle);

public:
  ReneeSkillHub(std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node);
  ~ReneeSkillHub();

  // State transitions
  bool configure();
  bool activate();
  bool deactivate();
  bool cleanup();
  bool shutdown();
};

template <class T, class U>
void ReneeSkillHub::sendResult(T goal_handle, U result, const std::string id, bool success, const std::string message,
                               int error_code, const std::string error_message,
                               const std::chrono::time_point<std::chrono::high_resolution_clock>& start_time)
{
  result->id = id;
  result->success = success;
  result->message = message;
  result->error_code = error_code;
  result->error_message = error_message;
  result->elapsed_time = getDurationMillis(start_time) / 1000.0;
  goal_handle->succeed(result);
}

}  // namespace renee_skill_hub

#endif
