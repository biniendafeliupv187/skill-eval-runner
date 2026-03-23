"""Tests for utility functions."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skill_eval_runner.utils import (
    call_claude,
    call_model,
    parse_skill_md,
    rebuild_skill_md,
)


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

    @patch("skill_eval_runner.utils.subprocess.run")
    def test_codex_provider_uses_isolated_codex_home_and_output_file(self, mock_run):
        with tempfile.TemporaryDirectory() as source_home_dir:
            source_home = Path(source_home_dir)
            (source_home / "auth.json").write_text('{"token": "test"}')

            def fake_run(cmd, **kwargs):
                output_index = cmd.index("-o") + 1
                output_path = Path(cmd[output_index])
                isolated_home = Path(kwargs["env"]["CODEX_HOME"])
                self.assertNotEqual(isolated_home, source_home)
                self.assertTrue((isolated_home / "auth.json").exists())
                self.assertTrue((isolated_home / "config.toml").exists())
                self.assertIn("--ephemeral", cmd)
                self.assertIn("--skip-git-repo-check", cmd)
                self.assertIn("--model", cmd)
                output_path.write_text("pong")
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="banner noise",
                    stderr="",
                )

            mock_run.side_effect = fake_run

            with patch.dict(os.environ, {"CODEX_HOME": str(source_home)}, clear=False):
                result = call_model(
                    "hello",
                    provider="codex",
                    model="gpt-5.4",
                    timeout=21,
                )

        self.assertEqual(result, "pong")

    @patch("skill_eval_runner.utils.subprocess.run")
    def test_codex_provider_errors_when_output_file_missing(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["codex"],
            returncode=0,
            stdout="",
            stderr="",
        )

        with self.assertRaises(RuntimeError) as ctx:
            call_model("hello", provider="codex")

        self.assertIn("without writing a final message", str(ctx.exception))

    @patch("skill_eval_runner.utils.subprocess.run")
    def test_codex_provider_uses_default_model_and_low_reasoning(self, mock_run):
        def fake_run(cmd, **kwargs):
            output_path = Path(cmd[cmd.index("-o") + 1])
            output_path.write_text("pong")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="",
            )

        mock_run.side_effect = fake_run

        result = call_model("hello", provider="codex")

        self.assertEqual(result, "pong")
        cmd = mock_run.call_args.args[0]
        self.assertIn("gpt-5.4-mini", cmd)
        self.assertIn('model_reasoning_effort="low"', cmd)

    @patch("skill_eval_runner.utils.subprocess.run")
    def test_codex_provider_returns_output_file_after_timeout(self, mock_run):
        def fake_run(cmd, **kwargs):
            output_path = Path(cmd[cmd.index("-o") + 1])
            output_path.write_text("pong")
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=5,
                output="partial stdout",
                stderr="partial stderr",
            )

        mock_run.side_effect = fake_run

        result = call_model("hello", provider="codex", timeout=5)

        self.assertEqual(result, "pong")

    @patch("skill_eval_runner.utils.subprocess.run")
    def test_codex_provider_recovers_transcript_after_timeout(self, mock_run):
        mock_run.side_effect = subprocess.TimeoutExpired(
            cmd=["codex"],
            timeout=5,
            output="",
            stderr="warning line\ncodex\npython3 -m skill_eval_runner --eval-set evals/evals.json",
        )

        result = call_model("hello", provider="codex", timeout=5)

        self.assertIn("python3 -m skill_eval_runner", result)


if __name__ == "__main__":
    unittest.main()
