"""`@skill` decorator and registry for independently callable pipeline skills.

A skill is a plain Python function. The decorator only records metadata used
to generate JSON descriptors (see `skill_examples/*.json`); the function is
returned unchanged, so it can be imported, called and patched as usual.

Resource arguments (detectors, robot/LLM backends, event queues) are excluded
from the descriptor because they are provided by the host, not the caller.
A skill returns its single output directly, or a tuple in `outputs` order.
"""

import importlib
import inspect
from dataclasses import dataclass, field
from typing import Callable

DEFAULT_AUTHOR = "DTI"

PERCEPTION = "Perception"
PLANNING = "Planning"
CODE_GENERATION = "Code Generation"
VALIDATION = "Validation & Simulation"
INTERACTION = "Human Interaction"
DEPLOYMENT = "Robot Deployment"

PATH_INSPECTION = "Path Inspection"
BLOCK_STACKING = "Block Stacking"
ALL_USE_CASES = (PATH_INSPECTION, BLOCK_STACKING)

# Imported on demand so every decorated skill is registered.
_SKILL_MODULES = (
    "vlm_programming_orchestrator.tasks.common",
    "vlm_programming_orchestrator.skills.perception",
    "vlm_programming_orchestrator.skills.planning",
    "vlm_programming_orchestrator.skills.codegen",
    "vlm_programming_orchestrator.skills.validation",
    "vlm_programming_orchestrator.skills.interaction",
    "vlm_programming_orchestrator.skills.deployment",
    "vlm_programming_orchestrator.tasks.path_inspection.pipeline",
    "vlm_programming_orchestrator.tasks.stack_blocks.detection",
    "vlm_programming_orchestrator.tasks.stack_blocks.pipeline",
)

_REGISTRY: dict[str, "SkillSpec"] = {}


def _camel_case(snake_name: str) -> str:
    return "".join(part.capitalize() for part in snake_name.split("_"))


def _json_default(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@dataclass(frozen=True)
class SkillSpec:
    """Metadata describing one registered skill."""

    func: Callable
    name: str
    display_name: str
    description: str
    category: str
    use_cases: tuple[str, ...]
    params: dict[str, tuple[str, str]]
    outputs: dict[str, tuple[str, str]]
    resources: tuple[str, ...]
    example_use_case: str
    author: str
    # Field name -> ROS converter key (see `ros2.interfaces.CONVERTERS`); others follow the JSON type.
    ros_types: dict[str, str] = field(default_factory=dict)

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    def call(self, **kwargs) -> dict:
        """Call the skill and return its outputs as a name -> value mapping."""
        result = self.func(**kwargs)
        names = list(self.outputs)
        if not names:
            return {}
        if len(names) == 1:
            return {names[0]: result}
        return dict(zip(names, result))

    def descriptor(self) -> dict:
        """JSON-serialisable descriptor in the `skill_examples/` format."""
        signature = inspect.signature(self.func)
        properties = {}
        required = []
        for name, (json_type, description) in self.params.items():
            prop = {"type": json_type, "description": description}
            default = signature.parameters[name].default
            if default is inspect.Parameter.empty:
                required.append(name)
            elif default is not None:
                prop["default"] = _json_default(default)
            properties[name] = prop
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "category": self.category,
            "use_cases": list(self.use_cases),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
            "outputs": {
                name: {"type": json_type, "description": description}
                for name, (json_type, description) in self.outputs.items()
            },
            "example_use_case": self.example_use_case,
            "author": self.author,
        }


def skill(
    *,
    category: str,
    params: dict[str, tuple[str, str]],
    outputs: dict[str, tuple[str, str]],
    use_cases: tuple[str, ...] = ALL_USE_CASES,
    resources: tuple[str, ...] = (),
    example: str | None = None,
    author: str = DEFAULT_AUTHOR,
    ros_types: dict[str, str] | None = None,
):
    """Register a function as a skill. `params`/`outputs` map name -> (json_type, description).

    `ros_types` maps param/output names whose values are not JSON (images,
    intrinsics, camera handles) to a ROS2 converter key.
    """

    def decorator(func: Callable) -> Callable:
        signature_names = [
            name for name, parameter in inspect.signature(func).parameters.items()
            if parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        ]
        expected = [name for name in signature_names if name not in resources]
        if sorted(expected) != sorted(params) or not set(resources) <= set(signature_names):
            raise TypeError(
                f"@skill params/resources for {func.__qualname__} do not match its "
                f"signature: params={sorted(params)}, resources={sorted(resources)}, "
                f"signature={signature_names}")
        unknown = set(ros_types or ()) - set(params) - set(outputs)
        if unknown:
            raise TypeError(
                f"@skill ros_types for {func.__qualname__} name unknown fields: {sorted(unknown)}")

        name = _camel_case(func.__name__)
        if name in _REGISTRY and _REGISTRY[name].func is not func:
            raise ValueError(f"Duplicate skill name {name!r}")
        description = " ".join(
            (inspect.getdoc(func) or "").split("\n\n", 1)[0].split())
        if example is None:
            tag = " ".join([name] + [
                f'{param}="{{{param}}}"' for param in expected
                if inspect.signature(func).parameters[param].default
                is inspect.Parameter.empty])
            example_text = f"{description}\n<{tag}/>"
        else:
            example_text = example

        _REGISTRY[name] = SkillSpec(
            func=func,
            name=name,
            display_name=" ".join(part.capitalize() for part in func.__name__.split("_")),
            description=description,
            category=category,
            use_cases=tuple(use_cases),
            params=dict(params),
            outputs=dict(outputs),
            resources=tuple(resources),
            example_use_case=example_text,
            author=author,
            ros_types=dict(ros_types or {}),
        )
        return func

    return decorator


def _load_all() -> None:
    for module_name in _SKILL_MODULES:
        importlib.import_module(module_name)


def list_skills() -> list[SkillSpec]:
    """All registered skills, sorted by category then name."""
    _load_all()
    return sorted(_REGISTRY.values(), key=lambda spec: (spec.category, spec.name))


def get_skill(name: str) -> SkillSpec:
    """Look up a skill by its descriptor name (`GraspMotor`) or function name (`grasp_motor`)."""
    _load_all()
    key = name if name in _REGISTRY else _camel_case(name)
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"Unknown skill {name!r}. Available: {', '.join(sorted(_REGISTRY))}") from None
