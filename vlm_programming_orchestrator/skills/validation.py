"""Skills that validate robot code with the selected robot backend."""

from pathlib import Path

from .base import VALIDATION, skill


@skill(
    category=VALIDATION,
    resources=("module_preparer",),
    params={
        "code": ("string", "Robot program as generated"),
        "output_path": ("string", "Where to save the execution version of the module"),
    },
    outputs={
        "validation_code": ("string", "Module prepared for syntax check and simulation"),
        "execution_code": ("string", "Module prepared for the real robot (saved to output_path)"),
    },
)
def prepare_module(module_preparer, code, output_path):
    """Prepares validation and execution versions of a module and saves the execution one."""
    validation_code = module_preparer.prepare_for_validation(code)
    execution_code = module_preparer.prepare_for_execution(code)
    Path(output_path).write_text(execution_code, encoding="utf-8")
    return validation_code, execution_code


@skill(
    category=VALIDATION,
    resources=("syntax_verifier",),
    params={"validation_code": ("string", "Module prepared for validation")},
    outputs={
        "connected": ("boolean", "Whether the verifier was reachable"),
        "ok": ("boolean", "Whether the code passed the syntax check"),
        "error": ("string", "Raw verifier error output"),
    },
)
def verify_syntax(syntax_verifier, validation_code):
    """Checks that robot code compiles on the robot backend's verifier."""
    if not syntax_verifier.is_connected() and not syntax_verifier.connect():
        return False, False, "Syntax verifier is not available."
    ok, error = syntax_verifier.verify(validation_code)
    return True, ok, error


@skill(
    category=VALIDATION,
    resources=("simulator",),
    params={},
    outputs={
        "started": ("boolean", "Whether the simulation could be started"),
        "ok": ("boolean", "Whether the simulation completed without errors"),
        "error": ("string", "Raw simulator error output"),
    },
)
def simulate(simulator):
    """Runs the loaded program in the robot simulator and waits for completion."""
    if not simulator.start_simulation():
        return False, False, "Failed to start simulation."
    ok, error = simulator.wait_for_simulation_complete()
    simulator.stop_simulation()
    return True, ok, error


@skill(
    category=VALIDATION,
    resources=("error_describer",),
    params={"raw_error": ("string", "Raw verifier or simulator error output")},
    outputs={"description": ("string", "Error rewritten as LLM fix instructions")},
)
def describe_error(error_describer, raw_error):
    """Turns a raw verifier or simulator error into text suitable for an LLM fix prompt."""
    return error_describer.describe_error(raw_error)
