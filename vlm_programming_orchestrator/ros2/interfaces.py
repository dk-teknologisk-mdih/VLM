"""Maps registered skills to typed ROS2 `.action` definitions.

Every action follows the `renee_skill_hub_msgs` layout: the goal starts with
`id`/`timeout`, the result with `id`/`success`/`message`/`elapsed_time`/
`error_code`/`error_message`, and the feedback is the shared progress message.
"""

import inspect
import json
import re
from dataclasses import dataclass

from ..skills.base import SkillSpec

PACKAGE = "vlm_skill_hub_msgs"

ERROR_NONE = 0
ERROR_INVALID_GOAL = 1
ERROR_EXECUTION = 2
ERROR_TIMEOUT = 3
ERROR_CANCELLED = 4
_ERROR_CONSTANTS = {
    "ERROR_NONE": ERROR_NONE,
    "ERROR_INVALID_GOAL": ERROR_INVALID_GOAL,
    "ERROR_EXECUTION": ERROR_EXECUTION,
    "ERROR_TIMEOUT": ERROR_TIMEOUT,
    "ERROR_CANCELLED": ERROR_CANCELLED,
}

_GOAL_HEADER = [
    "# Request",
    "string id # Identifier for traceability",
    "float64 timeout # In seconds, 0 = no limit",
]
_RESULT_HEADER = [
    "# Result",
    "string id",
    "",
    "bool success",
    "string message",
    "float64 elapsed_time # In seconds",
    "",
    "int16 error_code",
    "string error_message",
    *(f"int16 {name}={value}" for name, value in _ERROR_CONSTANTS.items()),
]
_FEEDBACK = [
    "# Feedback",
    "string id",
    "string message",
    "float64 elapsed_time # In seconds",
    "float64 completed_percentage",
]
RESERVED_GOAL_FIELDS = {"id", "timeout"}
RESERVED_RESULT_FIELDS = {"id", "success", "message", "elapsed_time", "error_code", "error_message"}

# Converter key -> ROS field type; None means the value stays on the server.
CONVERTERS = {
    "string": "string",
    "bool": "bool",
    "float64": "float64",
    "int64": "int64",
    "json": "string",
    "image": "sensor_msgs/Image",
    "depth_image": "sensor_msgs/Image",
    "image_list": "sensor_msgs/Image[]",
    "intrinsics_dict": "sensor_msgs/CameraInfo",
    "rs_intrinsics": "sensor_msgs/CameraInfo",
    "local": None,
}
_JSON_TYPE_CONVERTERS = {
    "string": "string",
    "boolean": "bool",
    "number": "float64",
    "integer": "int64",
    "array": "json",
    "object": "json",
}
_NULLABLE_PRIMITIVES = {"bool", "float64", "int64"}
_FIELD_NAME = re.compile(r"^(?!.*__)[a-z][a-z0-9_]*(?<!_)$")
_ACTION_NAME = re.compile(r"^[A-Z][A-Za-z0-9]*$")

EMPTY = inspect.Parameter.empty


@dataclass(frozen=True)
class Field:
    name: str
    converter: str
    description: str
    default: object = EMPTY

    @property
    def ros_type(self) -> str | None:
        return CONVERTERS[self.converter]


def _converter(spec: SkillSpec, name: str, json_type: str, default=EMPTY) -> str:
    key = spec.ros_types.get(name)
    if key is not None:
        if key not in CONVERTERS:
            raise ValueError(f"{spec.name}.{name}: unknown ROS converter {key!r}")
        return key
    key = _JSON_TYPE_CONVERTERS[json_type]
    # ROS primitives cannot be null, so carry nullable ones as JSON.
    if key in _NULLABLE_PRIMITIVES and default is None:
        return "json"
    return key


def goal_fields(spec: SkillSpec) -> list[Field]:
    signature = inspect.signature(spec.func)
    fields = []
    for name, (json_type, description) in spec.params.items():
        default = signature.parameters[name].default
        fields.append(Field(name, _converter(spec, name, json_type, default), description, default))
    return fields


def result_fields(spec: SkillSpec) -> list[Field]:
    return [
        Field(name, _converter(spec, name, json_type), description)
        for name, (json_type, description) in spec.outputs.items()
    ]


def action_name(spec: SkillSpec, node_name: str) -> str:
    """Action name relative to the node namespace, like `renee_skill_hub/place_motor`."""
    return f"{node_name}/{spec.func.__name__}"


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _default_literal(field: Field) -> str:
    default = field.default
    if default is EMPTY or default is None:
        return ""
    if field.converter == "bool":
        return " true" if default else " false"
    if field.converter == "float64":
        return f" {float(default)!r}"
    if field.converter == "int64":
        return f" {int(default)}"
    if field.converter == "string":
        text = str(default)
    elif field.converter == "json":
        text = json.dumps(default)
    else:
        return ""
    return f" {_quote(text)}" if text else ""


def _comment(text: str) -> str:
    return "# " + " ".join(text.split())


def _field_lines(spec: SkillSpec, fields: list[Field], reserved: set[str]) -> list[str]:
    lines = []
    for field in fields:
        if field.ros_type is None:
            continue
        if not _FIELD_NAME.match(field.name):
            raise ValueError(f"{spec.name}.{field.name} is not a valid ROS field name")
        if field.name in reserved:
            raise ValueError(f"{spec.name}.{field.name} collides with a standard skill hub field")
        note = field.description
        if field.converter == "json":
            note += " [JSON]"
        if field.default is None:
            note += " (empty = null)"
        lines.append(_comment(note))
        lines.append(f"{field.ros_type} {field.name}{_default_literal(field)}")
    return ["", "# Skill-specific fields", *lines] if lines else []


def action_text(spec: SkillSpec) -> str:
    """Return the `.action` file content for one skill."""
    if not _ACTION_NAME.match(spec.name):
        raise ValueError(f"{spec.name!r} is not a valid ROS action name")
    lines = [
        _comment(spec.description),
        "# Generated by vlm_programming_orchestrator.ros2.generate; do not edit.",
        "",
        *_GOAL_HEADER,
        *_field_lines(spec, goal_fields(spec), RESERVED_GOAL_FIELDS),
        "---",
        *_RESULT_HEADER,
        *_field_lines(spec, result_fields(spec), RESERVED_RESULT_FIELDS),
        "---",
        *_FEEDBACK,
    ]
    return "\n".join(lines) + "\n"
