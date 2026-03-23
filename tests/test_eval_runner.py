"""Tests for eval prompt construction."""
from __future__ import annotations

import unittest

from skill_eval_runner.eval_runner import EVAL_PROMPT_TEMPLATE


class TestEvalPromptTemplate(unittest.TestCase):
    def test_includes_simulation_guardrails(self):
        self.assertIn("evaluation simulation", EVAL_PROMPT_TEMPLATE)
        self.assertIn("Do NOT inspect the workspace", EVAL_PROMPT_TEMPLATE)
        self.assertIn(
            "Assume the skill text above is the only context you need",
            EVAL_PROMPT_TEMPLATE,
        )


if __name__ == "__main__":
    unittest.main()
