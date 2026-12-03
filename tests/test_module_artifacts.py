"""Tests for role-specific robot code preparation and orchestration."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vlm_programming_orchestrator.config import State
from vlm_programming_orchestrator.orchestrator import VLMOrchestrator
from vlm_programming_orchestrator.robots.abb.module_preparer import (
    RapidModulePreparer,
)
from vlm_programming_orchestrator.robots.ur.module_preparer import (
    URScriptModulePreparer,
)


class RapidModulePreparerTests(unittest.TestCase):
    def setUp(self):
        self.preparer = RapidModulePreparer()

    def test_main_source_produces_role_specific_entrypoints(self):
        source = """MODULE Task
    ! PROC run_task() is only mentioned in this comment.
    PROC main ()
        MoveJ pHome, v100, fine, tool0;
    ENDPROC
ENDMODULE
"""

        validation = self.preparer.prepare_for_validation(source)
        execution = self.preparer.prepare_for_execution(source)

        self.assertIn("PROC main ()", validation)
        self.assertIn("PROC run_task ()", execution)
        self.assertNotIn("PROC main ()", execution)
        self.assertIn("MoveJ pHome, v100, fine, tool0;", validation)
        self.assertIn("MoveJ pHome, v100, fine, tool0;", execution)
        self.assertIn("PROC run_task() is only mentioned", execution)

    def test_run_task_source_produces_role_specific_entrypoints(self):
        source = "MODULE Task\nPROC run_task()\n    WaitTime 1;\nENDPROC\nENDMODULE\n"

        validation = self.preparer.prepare_for_validation(source)
        execution = self.preparer.prepare_for_execution(source)

        self.assertIn("PROC main()", validation)
        self.assertNotIn("PROC run_task()", validation)
        self.assertIn("PROC run_task()", execution)
        self.assertNotIn("PROC main()", execution)

    def test_rejects_missing_or_ambiguous_task_declarations(self):
        for source in (
            "MODULE Task\nENDMODULE\n",
            "MODULE Task\nPROC main()\nENDPROC\nPROC run_task()\nENDPROC\nENDMODULE\n",
            "MODULE Task\nPROC main()\nENDPROC\nPROC main()\nENDPROC\nENDMODULE\n",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.preparer.prepare_for_execution(source)

    def test_legacy_prepare_targets_execution_entrypoint(self):
        source = "MODULE Task\nPROC main()\nENDPROC\nENDMODULE\n"
        self.assertEqual(
            self.preparer.prepare(source),
            self.preparer.prepare_for_execution(source),
        )


class URModulePreparerTests(unittest.TestCase):
    def test_validation_and_execution_preserve_existing_behavior(self):
        preparer = URScriptModulePreparer()
        source = "def main():\n  stopj(1)\n"
        expected = "def run_task():\n  stopj(1)\n"

        self.assertEqual(preparer.prepare_for_validation(source), expected)
        self.assertEqual(preparer.prepare_for_execution(source), expected)


class OrchestratorArtifactTests(unittest.TestCase):
    def test_validation_uses_main_but_saved_module_uses_run_task(self):
        source = "MODULE Task\nPROC main()\n    WaitTime 1;\nENDPROC\nENDMODULE\n"
        with tempfile.TemporaryDirectory() as temp_dir:
            orchestrator = VLMOrchestrator.__new__(VLMOrchestrator)
            orchestrator.config = SimpleNamespace(
                local_output_dir=Path(temp_dir),
                module_filename="generated_task.mod",
                use_robotstudio_validation=True,
            )
            orchestrator.robot_backend = SimpleNamespace(
                module_preparer=RapidModulePreparer()
            )
            orchestrator.current_code = source
            orchestrator.validation_code = ""
            orchestrator.execution_code = ""
            orchestrator.error_message = ""
            orchestrator.state = State.SAVE_MODULE

            orchestrator._state_save_module()

            saved_code = (Path(temp_dir) / "generated_task.mod").read_text(
                encoding="utf-8"
            )
            self.assertEqual(orchestrator.current_code, source)
            self.assertIn("PROC main()", orchestrator.validation_code)
            self.assertNotIn("PROC main()", saved_code)
            self.assertIn("PROC run_task()", saved_code)
            self.assertEqual(orchestrator.execution_code, saved_code)

            class Verifier:
                verified_code = None

                def is_connected(self):
                    return True

                def verify(self, code):
                    self.verified_code = code
                    return True, ""

            verifier = Verifier()
            orchestrator.robot_backend.syntax_verifier = verifier
            orchestrator._state_validate()

            self.assertEqual(verifier.verified_code, orchestrator.validation_code)
            self.assertEqual(orchestrator.state, State.SIMULATE)


if __name__ == "__main__":
    unittest.main()