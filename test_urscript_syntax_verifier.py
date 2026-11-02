"""Offline tests for URScript syntax-verification input formatting."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vlm_programming_orchestrator.robots.ur import syntax_verifier


class UrscriptSyntaxVerifierTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            ur_validate_image="ursim:test",
            ur_validate_robot_model="UR5",
            ur_validate_timeout=10,
        )

    def verify_and_capture_script(self, code):
        captured = {}

        def capture_script(script_path, **kwargs):
            path = Path(script_path)
            captured["path"] = path
            captured["contents"] = path.read_text(encoding="utf-8")
            return 0, ""

        with patch.object(
            syntax_verifier, "validate_script", side_effect=capture_script
        ) as validate_script:
            result = syntax_verifier.UrscriptSyntaxVerifier(self.config).verify(code)

        validate_script.assert_called_once_with(
            captured["path"],
            image="ursim:test",
            robot="UR5",
            timeout=10,
            verbose=True,
        )
        self.assertFalse(captured["path"].exists())
        return captured["contents"], result

    def test_wraps_and_indents_source_with_crlf_and_no_final_newline(self):
        code = "global x = 1\r\nmovej(p[0, 0, 0, 0, 0, 0])"

        contents, result = self.verify_and_capture_script(code)

        self.assertEqual(
            contents,
            "def func():\n"
            "    global x = 1\n"
            "    movej(p[0, 0, 0, 0, 0, 0])\n"
            "end\n",
        )
        self.assertEqual(result, (True, ""))

    def test_always_wraps_already_wrapped_source(self):
        contents, _ = self.verify_and_capture_script("def main():\n    end\nend")

        self.assertEqual(
            contents,
            "def func():\n"
            "    def main():\n"
            "        end\n"
            "    end\n"
            "end\n",
        )

    def test_wraps_empty_source(self):
        contents, _ = self.verify_and_capture_script("")

        self.assertEqual(contents, "def func():\nend\n")


if __name__ == "__main__":
    unittest.main()