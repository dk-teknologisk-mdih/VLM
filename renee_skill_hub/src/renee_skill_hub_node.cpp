#include <iostream>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

#include <renee_skill_hub/renee_skill_hub.h>

class ReneeSkillHubNode : public rclcpp_lifecycle::LifecycleNode
{
private:
  std::shared_ptr<renee_skill_hub::ReneeSkillHub> renee_skill_hub_;

public:
  explicit ReneeSkillHubNode(const std::string& node_name, bool intra_process_comms = false)
    : rclcpp_lifecycle::LifecycleNode(node_name, rclcpp::NodeOptions().use_intra_process_comms(intra_process_comms))
  {
    // Constructor
  }

  rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
  on_configure(const rclcpp_lifecycle::State& state)
  {
    RCUTILS_LOG_INFO_NAMED(get_name(), "'on configure' is called from state %s", state.label().c_str());

    // Create Renee Skill Hub class
    renee_skill_hub_ = std::make_shared<renee_skill_hub::ReneeSkillHub>(shared_from_this());

    // Configure Renee Skill Hub class
    if (renee_skill_hub_->configure())
    {
      RCLCPP_INFO(get_logger(), "Node configured");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Node could not be configured");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::ERROR;
    }
  }

  rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
  on_activate(const rclcpp_lifecycle::State& state)
  {
    RCUTILS_LOG_INFO_NAMED(get_name(), "'on activate' is called from state %s", state.label().c_str());

    if (renee_skill_hub_->activate())
    {
      RCLCPP_INFO(get_logger(), "Node activated");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Node could not be activated");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::ERROR;
    }
  }

  rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
  on_deactivate(const rclcpp_lifecycle::State& state)
  {
    RCUTILS_LOG_INFO_NAMED(get_name(), "'on deactivate' is called from state %s", state.label().c_str());

    if (renee_skill_hub_->deactivate())
    {
      RCLCPP_INFO(get_logger(), "Node deactivated");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Node could not be deactivated");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::ERROR;
    }

    return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
  }

  rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
  on_cleanup(const rclcpp_lifecycle::State& state)
  {
    RCUTILS_LOG_INFO_NAMED(get_name(), "'on cleanup' is called from state %s", state.label().c_str());

    if (renee_skill_hub_->cleanup())
    {
      RCLCPP_INFO(get_logger(), "Node cleaned up");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Node could not be cleaned up");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::ERROR;
    }
  }

  rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn
  on_shutdown(const rclcpp_lifecycle::State& state)
  {
    RCUTILS_LOG_INFO_NAMED(get_name(), "'on shutdown' is called from state %s", state.label().c_str());

    if (renee_skill_hub_->shutdown())
    {
      RCLCPP_INFO(get_logger(), "Node shutdown");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS;
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Node could not be shutdown");
      return rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::ERROR;
    }
  }
};

int main(int argc, char* argv[])
{
  rclcpp::init(argc, argv);

  std::shared_ptr<rclcpp::executors::MultiThreadedExecutor> executor =
      std::make_shared<rclcpp::executors::MultiThreadedExecutor>();

  std::shared_ptr<ReneeSkillHubNode> renee_skill_hub_node = std::make_shared<ReneeSkillHubNode>("renee_skill_hub_node");

  executor->add_node(renee_skill_hub_node->get_node_base_interface());

  executor->spin();

  rclcpp::shutdown();
  return 0;
}
