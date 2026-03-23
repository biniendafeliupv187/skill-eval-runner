"""Tests for provider propagation through the optimization loop."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from skill_eval_runner.loop import run_loop


class TestLoopProviderPropagation(unittest.TestCase):
    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_all_evals")
    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_provider_is_passed_to_eval_grade_and_improver(
        self,
        mock_parse_skill_md,
        mock_run_all_evals,
        mock_grade_response,
        mock_improve_content,
    ):
        mock_parse_skill_md.return_value = ("test-skill", "desc", "---\nname: test\n---\nbody")
        mock_run_all_evals.return_value = {1: "resp-1", 2: "resp-2"}
        mock_grade_response.return_value = {
            "expectations": [{"text": "a", "passed": False, "evidence": "x"}],
            "summary": {"passed": 0, "failed": 1, "total": 1, "pass_rate": 0.0},
        }
        mock_improve_content.return_value = "---\nname: test\n---\nbody-v2"

        run_loop(
            evals=[
                {"id": 1, "prompt": "prompt-1", "assertions": [{"text": "a"}]},
                {"id": 2, "prompt": "prompt-2", "assertions": [{"text": "a"}]},
            ],
            skill_path=Path("."),
            provider="codex",
            model="gpt-5.4",
            max_iterations=2,
            holdout=0.5,
            patience=3,
            pass_rate_threshold=2.0,
            num_workers=1,
        )

        self.assertEqual(mock_run_all_evals.call_args.kwargs["provider"], "codex")
        for call in mock_grade_response.call_args_list:
            self.assertEqual(call.kwargs["provider"], "codex")
        self.assertEqual(mock_improve_content.call_args.kwargs["provider"], "codex")


if __name__ == "__main__":
    unittest.main()
