"""Tests for the skill registry, descriptors and standalone skill calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from vlm_programming_orchestrator.skills import get_skill, list_skills
from vlm_programming_orchestrator.skills import codegen, deployment, validation
from vlm_programming_orchestrator.skills.export import export_descriptors

_EXAMPLE = Path(__file__).resolve().parents[1] / "skill_examples" / "ControlScrewdriver.json"


class SkillRegistryTests(unittest.TestCase):
    def test_descriptors_match_example_schema(self):
        example = json.loads(_EXAMPLE.read_text(encoding="utf-8"))
        skills = list_skills()
        self.assertGreater(len(skills), 20)
        for spec in skills:
            with self.subTest(skill=spec.name):
                descriptor = spec.descriptor()
                self.assertEqual(set(descriptor), set(example))
                self.assertEqual(descriptor["parameters"]["type"], "object")
                self.assertTrue(descriptor["description"])
                self.assertTrue(descriptor["outputs"])
                self.assertTrue(set(descriptor["parameters"]["required"])
                                <= set(descriptor["parameters"]["properties"]))
                self.assertFalse(set(spec.resources)
                                 & set(descriptor["parameters"]["properties"]))
                json.dumps(descriptor)

    def test_lookup_by_descriptor_or_function_name(self):
        self.assertIs(get_skill("VerifySyntax"), get_skill("verify_syntax"))
        self.assertIs(get_skill("VerifySyntax").func, validation.verify_syntax)
        with self.assertRaises(KeyError):
            get_skill("NoSuchSkill")

    def test_call_maps_tuple_results_to_output_names(self):
        verifier = Mock()
        verifier.is_connected.return_value = True
        verifier.verify.return_value = (False, "line 3")
        result = get_skill("VerifySyntax").call(
            syntax_verifier=verifier, validation_code="code")
        self.assertEqual(result, {"connected": True, "ok": False, "error": "line 3"})

    def test_export_writes_one_file_per_skill(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            written = export_descriptors(Path(temp_dir))
            self.assertEqual(len(written), len(list_skills()))
            saved = json.loads((Path(temp_dir) / "PrepareModule.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["parameters"]["required"], ["code", "output_path"])


class StandaloneSkillTests(unittest.TestCase):
    def test_prepare_module_saves_execution_version(self):
        preparer = Mock()
        preparer.prepare_for_validation.return_value = "validate"
        preparer.prepare_for_execution.return_value = "execute"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "task.mod"
            self.assertEqual(
                validation.prepare_module(preparer, "src", path), ("validate", "execute"))
            self.assertEqual(path.read_text(encoding="utf-8"), "execute")

    def test_verify_syntax_reports_unavailable_verifier(self):
        verifier = Mock()
        verifier.is_connected.return_value = False
        verifier.connect.return_value = False
        connected, ok, _ = validation.verify_syntax(verifier, "code")
        self.assertFalse(connected)
        self.assertFalse(ok)
        verifier.verify.assert_not_called()

    def test_simulate_stops_after_completion(self):
        simulator = Mock()
        simulator.start_simulation.return_value = True
        simulator.wait_for_simulation_complete.return_value = (True, "")
        self.assertEqual(validation.simulate(simulator), (True, True, ""))
        simulator.stop_simulation.assert_called_once()

    def test_load_code_file_strips_fences(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "reply.txt"
            path.write_text("Here:\n```rapid\nMODULE A\nENDMODULE\n```\n", encoding="utf-8")
            raw_code, code = codegen.load_code_file(path)
        self.assertIn("```rapid", raw_code)
        self.assertEqual(code, "MODULE A\nENDMODULE")

    def test_generate_robot_code_handles_empty_reply(self):
        backend = Mock()
        backend.generate_code.return_value = None
        self.assertEqual(codegen.generate_robot_code(backend, "prompt"), ("", ""))

    def test_transfer_module_copies_into_destination(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "task.mod"
            source.write_text("MODULE A", encoding="utf-8")
            destination_dir = Path(temp_dir) / "ftp"
            destination_dir.mkdir()
            destination = deployment.transfer_module(source, destination_dir)
            self.assertEqual(destination, destination_dir / "task.mod")
            self.assertEqual(destination.read_text(encoding="utf-8"), "MODULE A")


if __name__ == "__main__":
    unittest.main()
