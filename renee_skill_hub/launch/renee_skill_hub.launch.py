import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # Create launch description
    ld = LaunchDescription()

    # Params
    params_yaml = os.path.join(
        get_package_share_directory('renee_skill_hub'),
        'config',
        'params.yaml')

    # Renee Skill Hub node
    renee_skill_hub = Node(
        package="renee_skill_hub",
        executable="renee_skill_hub_node",
        name='renee_skill_hub',
        parameters=[params_yaml]
    )

    # Add all actions
    ld.add_action(renee_skill_hub)

    return ld
