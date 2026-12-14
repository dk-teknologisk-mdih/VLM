"""Write the `vlm_skill_hub_msgs` ROS2 package with one `.action` per skill.

Usage: python -m vlm_programming_orchestrator.ros2.generate [package_dir]
Then, in a sourced ROS2 environment: colcon build --packages-select vlm_skill_hub_msgs
"""

import sys
from pathlib import Path

from ..skills.base import list_skills
from .interfaces import PACKAGE, action_text

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / PACKAGE

_PACKAGE_XML = f"""<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>{PACKAGE}</name>
  <version>1.0.0</version>
  <description>Actions for the VLM Skill Hub, generated from the @skill registry</description>

  <maintainer email="todo@todo.todo">DTI</maintainer>

  <license>TODO: License declaration</license>

  <buildtool_depend>ament_cmake</buildtool_depend>
  <buildtool_depend>rosidl_default_generators</buildtool_depend>

  <depend>action_msgs</depend>
  <depend>sensor_msgs</depend>

  <exec_depend>rosidl_default_runtime</exec_depend>
  <member_of_group>rosidl_interface_packages</member_of_group>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
"""


def _cmake_lists(action_files: list[str]) -> str:
    actions = "\n".join(f'  "action/{name}"' for name in action_files)
    return f"""cmake_minimum_required(VERSION 3.8)
project({PACKAGE})

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${{PROJECT_NAME}}
{actions}
  DEPENDENCIES sensor_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
"""


def package_files() -> dict[str, str]:
    """Relative path -> content for every generated file."""
    files = {f"action/{spec.name}.action": action_text(spec) for spec in list_skills()}
    action_files = sorted(path.split("/", 1)[1] for path in files)
    files["CMakeLists.txt"] = _cmake_lists(action_files)
    files["package.xml"] = _PACKAGE_XML
    return files


def write_package(out_dir: Path = DEFAULT_OUT_DIR) -> list[Path]:
    """Write the interface package, removing `.action` files for skills that no longer exist."""
    out_dir = Path(out_dir)
    files = package_files()
    action_dir = out_dir / "action"
    action_dir.mkdir(parents=True, exist_ok=True)
    for stale in action_dir.glob("*.action"):
        if f"action/{stale.name}" not in files:
            stale.unlink()
    written = []
    for relative, content in files.items():
        path = out_dir / relative
        path.write_text(content, encoding="utf-8", newline="\n")
        written.append(path)
    return written


if __name__ == "__main__":
    for written_path in write_package(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT_DIR):
        print(written_path)
