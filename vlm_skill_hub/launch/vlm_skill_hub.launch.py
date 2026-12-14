import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable
from launch_ros.actions import Node


def _orchestrator_root():
    if os.environ.get('VLM_ORCHESTRATOR_ROOT'):
        return os.environ['VLM_ORCHESTRATOR_ROOT']
    # With --symlink-install this file resolves into the source repo.
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / 'vlm_programming_orchestrator').is_dir():
        return str(candidate)
    raise RuntimeError(
        'Cannot find vlm_programming_orchestrator; set VLM_ORCHESTRATOR_ROOT '
        'or build with --symlink-install')


def generate_launch_description():
    # Create launch description
    ld = LaunchDescription()

    # Params
    params_yaml = os.path.join(
        get_package_share_directory('vlm_skill_hub'),
        'config',
        'params.yaml')

    # VLM Skill Hub node
    vlm_skill_hub = Node(
        package='vlm_skill_hub',
        executable='vlm_skill_hub_node',
        name='vlm_skill_hub',
        parameters=[params_yaml]
    )

    # Add all actions
    ld.add_action(AppendEnvironmentVariable('PYTHONPATH', _orchestrator_root()))
    ld.add_action(vlm_skill_hub)

    return ld
