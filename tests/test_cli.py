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
    def test_provider_is_forwarded_to_run_loop(self, mock_run_loop, mock_print_report):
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
                    "--provider",
                    "codex",
                    "--model",
                    "gpt-5.4",
                ]
            )

        self.assertEqual(mock_run_loop.call_args.kwargs["provider"], "codex")
        self.assertEqual(mock_run_loop.call_args.kwargs["model"], "gpt-5.4")
        mock_print_report.assert_called_once()

    @patch("skill_eval_runner.cli.print_report")
    @patch("skill_eval_runner.cli.run_loop")
    def test_provider_defaults_to_claude(self, mock_run_loop, mock_print_report):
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
                ]
            )

        self.assertEqual(mock_run_loop.call_args.kwargs["provider"], "claude")
        mock_print_report.assert_called_once()
