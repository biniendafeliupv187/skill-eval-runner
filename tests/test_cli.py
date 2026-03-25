"""Tests for CLI argument parsing and run_loop wiring."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skill_eval_runner.cli import main


class TestCli(unittest.TestCase):
    @patch("skill_eval_runner.cli.print_report")
    @patch("skill_eval_runner.cli.run_loop")
    def test_claude_is_forwarded_to_run_loop_by_default(
        self,
        mock_run_loop,
        mock_print_report,
    ):
        mock_run_loop.return_value = {
            "exit_reason": "done",
            "best_test_score": 1.0,
            "iterations_run": 1,
            "history": [],
        }

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "SKILL.md").write_text("---\nname: test\ndescription: x\n---\n")
            evals_path = root / "evals.json"
            evals_path.write_text(json.dumps({"evals": []}))

            main(
                [
                    "--eval-set",
                    str(evals_path),
                    "--skill-path",
                    str(root),
                    "--model",
                    "claude-sonnet-4-6",
                ]
            )

        self.assertEqual(mock_run_loop.call_args.kwargs["provider"], "claude")
        self.assertEqual(mock_run_loop.call_args.kwargs["model"], "claude-sonnet-4-6")
        mock_print_report.assert_called_once()

    @patch("skill_eval_runner.cli.print_report")
    @patch("skill_eval_runner.cli.run_loop")
    def test_dry_run_is_forwarded_to_run_loop(self, mock_run_loop, mock_print_report):
        mock_run_loop.return_value = {
            "exit_reason": "done",
            "best_test_score": 1.0,
            "iterations_run": 1,
            "history": [],
        }

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "SKILL.md").write_text("---\nname: test\ndescription: x\n---\n")
            evals_path = root / "evals.json"
            evals_path.write_text(json.dumps({"evals": []}))

            main(
                [
                    "--eval-set",
                    str(evals_path),
                    "--skill-path",
                    str(root),
                    "--dry-run",
                ]
            )

        self.assertTrue(mock_run_loop.call_args.kwargs["dry_run"])
        mock_print_report.assert_called_once()

    @patch("skill_eval_runner.cli.print_report")
    @patch("skill_eval_runner.cli.run_loop")
    def test_runs_per_eval_is_forwarded_to_run_loop(
        self,
        mock_run_loop,
        mock_print_report,
    ):
        mock_run_loop.return_value = {
            "exit_reason": "done",
            "best_test_score": 1.0,
            "iterations_run": 1,
            "history": [],
        }

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "SKILL.md").write_text("---\nname: test\ndescription: x\n---\n")
            evals_path = root / "evals.json"
            evals_path.write_text(json.dumps({"evals": []}))

            main(
                [
                    "--eval-set",
                    str(evals_path),
                    "--skill-path",
                    str(root),
                    "--runs-per-eval",
                    "3",
                ]
            )

        self.assertEqual(mock_run_loop.call_args.kwargs["runs_per_eval"], 3)
        mock_print_report.assert_called_once()

    def test_provider_flag_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "SKILL.md").write_text("---\nname: test\ndescription: x\n---\n")
            evals_path = root / "evals.json"
            evals_path.write_text(json.dumps({"evals": []}))

            with self.assertRaises(SystemExit):
                main(
                    [
                        "--eval-set",
                        str(evals_path),
                        "--skill-path",
                        str(root),
                        "--provider",
                        "codex",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
