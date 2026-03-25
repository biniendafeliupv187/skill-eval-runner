"""Tests for utility functions."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skill_eval_runner.utils import call_claude, call_model, parse_skill_md, rebuild_skill_md


class TestParseSkillMd(unittest.TestCase):
    def test_basic_frontmatter(self):
        content = '---\nname: test-skill\ndescription: "A test skill"\n---\n\nBody here.\n'
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "SKILL.md").write_text(content)
            name, desc, full = parse_skill_md(p)
        self.assertEqual(name, "test-skill")
        self.assertEqual(desc, "A test skill")
        self.assertIn("Body here.", full)

    def test_multiline_description(self):
        content = "---\nname: multi\ndescription: >\n  line one\n  line two\n---\n\nBody.\n"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "SKILL.md").write_text(content)
            name, desc, _ = parse_skill_md(p)
        self.assertEqual(name, "multi")
        self.assertEqual(desc, "line one line two")

    def test_missing_frontmatter(self):
        content = "No frontmatter here."
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "SKILL.md").write_text(content)
            with self.assertRaises(ValueError):
                parse_skill_md(p)


class TestRebuildSkillMd(unittest.TestCase):
    def test_preserves_frontmatter(self):
        original = '---\nname: foo\ndescription: bar\n---\n\nOld body.\n'
        result = rebuild_skill_md(original, "New body content.")
        self.assertIn("name: foo", result)
        self.assertIn("New body content.", result)
        self.assertNotIn("Old body.", result)


class TestCallClaude(unittest.TestCase):
    @patch("skill_eval_runner.utils.subprocess.run")
    def test_includes_stdout_in_error_message(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["claude"],
            returncode=1,
            stdout="API Error: Rate limit reached\n",
            stderr="",
        )

        with self.assertRaises(RuntimeError) as ctx:
            call_claude("hello")

        self.assertIn("stdout: API Error: Rate limit reached", str(ctx.exception))


class TestCallModel(unittest.TestCase):
    @patch("skill_eval_runner.utils.subprocess.run")
    def test_claude_provider_builds_expected_command(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["claude"],
            returncode=0,
            stdout="ok",
            stderr="",
        )

        result = call_model(
            "hello",
            provider="claude",
            model="claude-sonnet-4-6",
            timeout=12,
        )

        self.assertEqual(result, "ok")
        args, kwargs = mock_run.call_args
        self.assertEqual(
            args[0],
            ["claude", "-p", "--output-format", "text", "--model", "claude-sonnet-4-6"],
        )
        self.assertEqual(kwargs["input"], "hello")
        self.assertEqual(kwargs["timeout"], 12)

    def test_unknown_provider_raises(self):
        with self.assertRaises(ValueError):
            call_model("hello", provider="unknown")


if __name__ == "__main__":
    unittest.main()
