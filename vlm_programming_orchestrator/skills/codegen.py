"""LLM robot-code generation skills."""

from pathlib import Path

from ..tasks.common import extract_code_block
from .base import CODE_GENERATION, skill

_CODE_OUTPUTS = {
    "raw_code": ("string", "Full LLM reply (may include markdown fences), empty on failure"),
    "code": ("string", "Robot program extracted from the reply"),
}


@skill(
    category=CODE_GENERATION,
    resources=("task_backend",),
    params={
        "plan_data": ("array", "Plan steps with 3D waypoints"),
        "robot_type": ("string", "Robot vendor, e.g. ABB or UR"),
        "code_language": ("string", "Target language, e.g. Rapid or URScript"),
        "task_description_file": ("string", "RAG file name describing the task"),
        "best_practices_file": ("string", "RAG file name with coding best practices"),
    },
    outputs={"prompt": ("string", "LLM code-generation prompt")},
)
def build_code_prompt(task_backend, plan_data, robot_type, code_language,
                      task_description_file, best_practices_file):
    """Builds the task-specific LLM prompt that turns a plan into robot code."""
    return task_backend.build_prompt(
        plan_data,
        robot_type=robot_type,
        code_language=code_language,
        task_description_file=task_description_file,
        best_practices_file=best_practices_file,
    )


@skill(
    category=CODE_GENERATION,
    resources=("codegen_backend", "events"),
    params={"prompt": ("string", "LLM code-generation prompt")},
    outputs=_CODE_OUTPUTS,
)
def generate_robot_code(codegen_backend, prompt, events=None):
    """Generates robot code from a prompt with the LLM."""
    raw_code = codegen_backend.generate_code(prompt, events=events) or ""
    return raw_code, extract_code_block(raw_code)


@skill(
    category=CODE_GENERATION,
    resources=("codegen_backend", "events"),
    params={
        "code": ("string", "Previous program (raw LLM reply preferred)"),
        "error_message": ("string", "Error or reviewer feedback describing what to fix"),
        "original_prompt": ("string", "Prompt that produced the previous program"),
        "robot_type": ("string", "Robot vendor, e.g. ABB or UR"),
        "code_language": ("string", "Target language, e.g. Rapid or URScript"),
    },
    outputs=_CODE_OUTPUTS,
)
def fix_robot_code(codegen_backend, code, error_message, original_prompt,
                   robot_type, code_language, events=None):
    """Asks the LLM to fix robot code given an error message or reviewer feedback."""
    raw_code = codegen_backend.fix_code(
        code,
        error_message,
        original_prompt,
        robot_type=robot_type,
        code_language=code_language,
        events=events,
    ) or ""
    return raw_code, extract_code_block(raw_code)


@skill(
    category=CODE_GENERATION,
    params={"code_file": ("string", "Saved robot code or LLM reply")},
    outputs=_CODE_OUTPUTS,
)
def load_code_file(code_file):
    """Loads previously generated robot code from a file."""
    raw_code = Path(code_file).read_text(encoding="utf-8")
    return raw_code, extract_code_block(raw_code)
