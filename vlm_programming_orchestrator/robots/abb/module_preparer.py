"""Prepare RAPID modules for RobotStudio or dynamic robot execution."""

import re


_ENTRYPOINT_DECLARATION = re.compile(
    r"(?im)^(?P<prefix>[ \t]*PROC[ \t]+)(?P<name>main|run_task)(?=[ \t]*\()"
)


class RapidModulePreparer:
    """Normalize the unique task procedure to the target RAPID entrypoint."""

    def prepare(self, code: str) -> str:
        """Keep the legacy preparation behavior for robot execution."""
        return self.prepare_for_execution(code)

    def prepare_for_validation(self, code: str) -> str:
        """Return a module with RobotStudio's required ``main`` procedure."""
        return self._rename_entrypoint(code, "main")

    def prepare_for_execution(self, code: str) -> str:
        """Return a dynamically loaded module with ``run_task`` only."""
        return self._rename_entrypoint(code, "run_task")

    @staticmethod
    def _rename_entrypoint(code: str, target_name: str) -> str:
        declarations = list(_ENTRYPOINT_DECLARATION.finditer(code))
        if len(declarations) != 1:
            found = ", ".join(match.group("name") for match in declarations)
            detail = found or "none"
            raise ValueError(
                "Expected exactly one PROC main(...) or PROC run_task(...) "
                f"declaration; found {detail}."
            )

        declaration = declarations[0]
        name_start, name_end = declaration.span("name")
        return code[:name_start] + target_name + code[name_end:]
