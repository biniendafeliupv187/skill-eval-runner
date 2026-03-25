"""Tests for execution helpers and run artifact generation."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skill_eval_runner.execution import (
    materialize_skill_bundle,
    parse_claude_stream_output,
    run_iteration_evals,
    run_single_config_eval,
)


class TestMaterializeSkillBundle(unittest.TestCase):
    def test_materialize_skill_bundle_copies_resources_and_overrides_skill_md(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source-skill"
            source.mkdir()
            (source / "SKILL.md").write_text(
                '---\nname: sample-skill\ndescription: "demo"\n---\n\nOld body.\n'
            )
            (source / "scripts").mkdir()
            (source / "scripts" / "helper.py").write_text("print('ok')\n")

            destination = root / "materialized-skill"
            materialize_skill_bundle(
                source_skill_dir=source,
                destination_skill_dir=destination,
                skill_content='---\nname: sample-skill\ndescription: "demo"\n---\n\nNew body.\n',
            )

            self.assertEqual(
                (destination / "SKILL.md").read_text(),
                '---\nname: sample-skill\ndescription: "demo"\n---\n\nNew body.\n',
            )
            self.assertEqual(
                (destination / "scripts" / "helper.py").read_text(),
                "print('ok')\n",
            )


class TestRunSingleConfigEval(unittest.TestCase):
    def test_parse_claude_stream_output_handles_stream_events_and_partial_json(self):
        installed_skill_dir = Path("/tmp/demo/.claude/skills/sample-skill")
        stream_output = "\n".join(
            [
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "tool_use", "name": "Skill"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": '{"skill": "sample-skill"',
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "input_json_delta", "partial_json": "}"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {"type": "content_block_stop", "index": 0},
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_start",
                            "index": 1,
                            "content_block": {"type": "tool_use", "name": "Read"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_delta",
                            "index": 1,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(
                                    {"file_path": str(installed_skill_dir / "SKILL.md")},
                                    ensure_ascii=False,
                                ),
                            },
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {"type": "content_block_stop", "index": 1},
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_start",
                            "index": 2,
                            "content_block": {"type": "text", "text": ""},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_delta",
                            "index": 2,
                            "delta": {"type": "text_delta", "text": "Final"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {
                            "type": "content_block_delta",
                            "index": 2,
                            "delta": {"type": "text_delta", "text": " answer"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "stream_event",
                        "event": {"type": "content_block_stop", "index": 2},
                    }
                ),
                json.dumps(
                    {"type": "result", "usage": {"total_tokens": 321}}
                ),
            ]
        )

        parsed = parse_claude_stream_output(
            stream_output=stream_output,
            skill_name="sample-skill",
            installed_skill_dir=installed_skill_dir,
        )

        self.assertTrue(parsed["triggered"])
        self.assertEqual(parsed["final_response"], "Final answer")
        self.assertEqual(parsed["total_tokens"], 321)
        self.assertIn('[TOOL_CALL] Skill(skill: "sample-skill")', parsed["response_text"])
        self.assertIn(
            f'[TOOL_CALL] Read(file_path: "{installed_skill_dir / "SKILL.md"}")',
            parsed["response_text"],
        )

    def test_parse_claude_stream_output_extracts_tool_calls_and_trigger(self):
        installed_skill_dir = Path("/tmp/demo/.claude/skills/sample-skill")
        stream_output = "\n".join(
            [
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "name": "Skill",
                                    "input": {"skill": "sample-skill"},
                                },
                                {
                                    "type": "tool_use",
                                    "name": "Read",
                                    "input": {
                                        "file_path": str(
                                            installed_skill_dir / "SKILL.md"
                                        )
                                    },
                                },
                                {"type": "text", "text": "final answer"},
                            ]
                        },
                    }
                ),
                json.dumps({"type": "result"}),
            ]
        )

        parsed = parse_claude_stream_output(
            stream_output=stream_output,
            skill_name="sample-skill",
            installed_skill_dir=installed_skill_dir,
        )

        self.assertTrue(parsed["triggered"])
        self.assertEqual(parsed["final_response"], "final answer")
        self.assertIn("[TOOL_CALL] Skill(", parsed["response_text"])
        self.assertIn("[TOOL_CALL] Read(", parsed["response_text"])
        self.assertEqual(parsed["tool_counts"]["Skill"], 1)
        self.assertEqual(parsed["tool_counts"]["Read"], 1)

    @patch("skill_eval_runner.execution.subprocess.run")
    def test_run_single_config_eval_installs_skill_and_copies_eval_files(
        self,
        mock_run,
    ):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["claude"],
            returncode=0,
            stdout="\n".join(
                [
                    json.dumps(
                        {
                            "type": "assistant",
                            "message": {
                                "content": [
                                    {
                                        "type": "tool_use",
                                        "name": "Read",
                                        "input": {
                                            "file_path": ".claude/skills/sample-skill/SKILL.md"
                                        },
                                    },
                                    {"type": "text", "text": "final answer"},
                                ]
                            },
                        }
                    ),
                    json.dumps({"type": "result"}),
                ]
            ),
            stderr="",
        )

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            skill_dir = root / "skill"
            (skill_dir / "evals" / "files").mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n'
            )
            (skill_dir / "evals" / "files" / "sample.txt").write_text("input data\n")

            run_dir = root / "iteration-1" / "eval-1" / "candidate" / "run-1"
            result = run_single_config_eval(
                skill_name="sample-skill",
                skill_source_dir=skill_dir,
                skill_content=(skill_dir / "SKILL.md").read_text(),
                eval_item={
                    "id": 1,
                    "prompt": "Please evaluate this skill with evals/files/sample.txt.",
                    "files": ["evals/files/sample.txt"],
                },
                run_dir=run_dir,
                provider="claude",
                model="claude-sonnet-test",
                timeout=15,
                install_skill=True,
            )

            self.assertIn("[TOOL_CALL] Read(", result.response_text)
            self.assertEqual(
                (run_dir / "outputs" / "final_response.txt").read_text(),
                "final answer",
            )
            self.assertEqual(
                (run_dir / ".claude" / "skills" / "sample-skill" / "SKILL.md").read_text(),
                (skill_dir / "SKILL.md").read_text(),
            )
            self.assertEqual(
                (run_dir / "evals" / "files" / "sample.txt").read_text(),
                "input data\n",
            )

            timing = json.loads((run_dir / "timing.json").read_text())
            self.assertGreaterEqual(timing["total_duration_seconds"], 0.0)

            transcript = (run_dir / "transcript.md").read_text()
            self.assertIn("Please evaluate this skill with evals/files/sample.txt.", transcript)
            self.assertIn("final answer", transcript)

            args, kwargs = mock_run.call_args
            self.assertEqual(
                args[0],
                [
                    "claude",
                    "-p",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--include-partial-messages",
                    "--model",
                    "claude-sonnet-test",
                ],
            )
            self.assertEqual(kwargs["cwd"], run_dir)
            self.assertIn("evals/files/sample.txt", kwargs["input"])


class TestRunIterationEvals(unittest.TestCase):
    @patch("skill_eval_runner.execution.run_single_config_eval")
    def test_run_iteration_evals_supports_multiple_runs_per_eval(
        self,
        mock_run_single_config_eval,
    ):
        def _make_result(*, config_name, eval_item, run_dir, **kwargs):
            run_number = int(run_dir.name.split("-")[1])
            return type(
                "Result",
                (),
                {
                    "eval_id": eval_item["id"],
                    "prompt": eval_item["prompt"],
                    "config_name": config_name,
                    "response_text": f"{config_name} response run {run_number}",
                    "run_dir": run_dir,
                    "duration_seconds": 1.0,
                    "total_tokens": 100,
                    "triggered": True,
                },
            )()

        mock_run_single_config_eval.side_effect = _make_result

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            skill_dir = root / "skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n'
            )
            iteration_dir = root / "results" / "iteration-1"

            results = run_iteration_evals(
                skill_name="sample-skill",
                skill_source_dir=skill_dir,
                candidate_content=(skill_dir / "SKILL.md").read_text(),
                baseline_content=(skill_dir / "SKILL.md").read_text(),
                evals=[{"id": 1, "prompt": "Evaluate my skill"}],
                iteration_dir=iteration_dir,
                provider="claude",
                model="claude-sonnet-4-6",
                timeout=30,
                num_workers=1,
                runs_per_eval=2,
            )

            self.assertEqual(len(results["candidate"][1]), 2)
            self.assertEqual(len(results["baseline"][1]), 2)
            self.assertEqual(
                results["candidate"][1][1].run_dir,
                iteration_dir / "eval-1" / "candidate" / "run-2",
            )
            metadata = json.loads(
                (iteration_dir / "eval-1" / "eval_metadata.json").read_text()
            )
            self.assertEqual(metadata["files"], [])


if __name__ == "__main__":
    unittest.main()
