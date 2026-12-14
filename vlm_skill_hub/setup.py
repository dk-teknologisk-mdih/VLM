from glob import glob

from setuptools import setup

package_name = "vlm_skill_hub"

setup(
    name=package_name,
    version="1.0.0",
    packages=[],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="DTI",
    maintainer_email="todo@todo.todo",
    description="VLM Skill Hub: serves the VLM orchestrator skills as ROS2 actions",
    license="TODO: License declaration",
    entry_points={
        "console_scripts": [
            # The orchestrator package must be importable; the launch file adds the repo root to PYTHONPATH.
            "vlm_skill_hub_node = vlm_programming_orchestrator.ros2.server:main",
        ],
    },
)
