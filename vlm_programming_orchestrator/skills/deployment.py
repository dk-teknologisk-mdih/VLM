"""Skills that transfer and run a module on the physical robot."""

import shutil
from pathlib import Path

from .base import DEPLOYMENT, skill


@skill(
    category=DEPLOYMENT,
    params={
        "module_path": ("string", "Local module file"),
        "destination_dir": ("string", "Shared folder the robot loads programs from"),
    },
    outputs={"destination_path": ("string", "Path of the copied module")},
)
def transfer_module(module_path, destination_dir):
    """Copies a module to the robot's shared program folder."""
    destination_path = Path(destination_dir) / Path(module_path).name
    shutil.copy2(str(module_path), str(destination_path))
    return destination_path


@skill(
    category=DEPLOYMENT,
    resources=("executor",),
    params={},
    outputs={"connected": ("boolean", "Whether the robot connection is open")},
)
def connect_robot(executor):
    """Opens the robot control connection if it is not already open."""
    return executor.is_connected() or executor.connect()


@skill(
    category=DEPLOYMENT,
    resources=("executor",),
    params={"module_filename": ("string", "Module file name in the robot's shared folder")},
    outputs={
        "ok": ("boolean", "Whether the robot loaded the module"),
        "message": ("string", "Robot reply, e.g. SYNTAX_ERROR or LINK_ERROR on failure"),
    },
)
def load_module_on_robot(executor, module_filename):
    """Tells the robot to load a module from its shared program folder."""
    return executor.load_module(module_filename)


@skill(
    category=DEPLOYMENT,
    resources=("executor",),
    params={},
    outputs={
        "ok": ("boolean", "Whether the program ran to completion"),
        "message": ("string", "Robot reply"),
    },
)
def start_execution(executor):
    """Starts the loaded program on the robot and waits until it is done."""
    return executor.start_execution()
