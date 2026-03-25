"""Tests for loop orchestration with iteration workspaces."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from skill_eval_runner.loop import run_loop, split_eval_set


def _run_result(
    *,
    response_text: str,
    run_dir: Path,
    triggered: bool,
):
    return SimpleNamespace(
        response_text=response_text,
        run_dir=run_dir,
        triggered=triggered,
    )


class TestLoopIterationWorkspace(unittest.TestCase):
    def test_split_eval_set_stratifies_by_should_trigger(self):
        evals = [
            {"id": 1, "prompt": "a", "should_trigger": True},
            {"id": 2, "prompt": "b", "should_trigger": True},
            {"id": 3, "prompt": "c", "should_trigger": True},
            {"id": 4, "prompt": "d", "should_trigger": False},
            {"id": 5, "prompt": "e", "should_trigger": False},
            {"id": 6, "prompt": "f", "should_trigger": False},
        ]

        train, test = split_eval_set(evals, holdout=0.5, seed=42)

        self.assertEqual(sum(1 for e in train if e["should_trigger"]), 2)
        self.assertEqual(sum(1 for e in train if not e["should_trigger"]), 2)
        self.assertEqual(sum(1 for e in test if e["should_trigger"]), 1)
        self.assertEqual(sum(1 for e in test if not e["should_trigger"]), 1)

    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_run_loop_rejects_non_claude_provider(self, mock_parse_skill_md):
        mock_parse_skill_md.return_value = (
            "sample-skill",
            "demo",
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n',
        )

        with self.assertRaises(ValueError):
            run_loop(
                evals=[],
                skill_path=Path("."),
                provider="codex",
                max_iterations=1,
                holdout=0,
                patience=1,
            )

    @patch("skill_eval_runner.loop.generate_static_review")
    @patch("skill_eval_runner.loop.generate_benchmark_for_iteration")
    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_run_loop_counts_trigger_expectations_across_multiple_runs(
        self,
        mock_parse_skill_md,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
        mock_generate_benchmark,
        mock_generate_static_review,
    ):
        mock_parse_skill_md.return_value = (
            "sample-skill",
            "demo",
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n',
        )
        mock_grade_response.return_value = {
            "expectations": [{"text": "assertion", "passed": True, "evidence": "ok"}],
            "summary": {"passed": 1, "failed": 0, "total": 1, "pass_rate": 1.0},
        }
        mock_improve_content.return_value = '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n'
        mock_generate_benchmark.return_value = {"skill_name": "sample-skill"}

        with tempfile.TemporaryDirectory() as d:
            results_dir = Path(d) / "results"
            candidate_run_1 = results_dir / "iteration-1" / "eval-1" / "candidate" / "run-1"
            candidate_run_2 = results_dir / "iteration-1" / "eval-1" / "candidate" / "run-2"
            baseline_run_1 = results_dir / "iteration-1" / "eval-1" / "baseline" / "run-1"
            baseline_run_2 = results_dir / "iteration-1" / "eval-1" / "baseline" / "run-2"
            mock_run_iteration_evals.return_value = {
                "candidate": {
                    1: [
                        _run_result(
                            response_text="candidate response 1",
                            run_dir=candidate_run_1,
                            triggered=True,
                        ),
                        _run_result(
                            response_text="candidate response 2",
                            run_dir=candidate_run_2,
                            triggered=False,
                        ),
                    ],
                },
                "baseline": {
                    1: [
                        _run_result(
                            response_text="baseline response 1",
                            run_dir=baseline_run_1,
                            triggered=True,
                        ),
                        _run_result(
                            response_text="baseline response 2",
                            run_dir=baseline_run_2,
                            triggered=True,
                        ),
                    ],
                },
            }

            result = run_loop(
                evals=[
                    {
                        "id": 1,
                        "prompt": "Evaluate my skill",
                        "assertions": [{"text": "assertion"}],
                        "should_trigger": True,
                    }
                ],
                skill_path=Path("."),
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=1,
                holdout=0,
                patience=1,
                pass_rate_threshold=1.0,
                num_workers=1,
                timeout=30,
                results_dir=results_dir,
                runs_per_eval=2,
            )

            self.assertEqual(result["best_test_score"], 0.75)
            grading = json.loads((candidate_run_2 / "grading.json").read_text())
            self.assertEqual(grading["summary"]["failed"], 1)
            self.assertTrue(
                any("trigger" in item["text"].lower() for item in grading["expectations"])
            )

    @patch("skill_eval_runner.loop.generate_static_review")
    @patch("skill_eval_runner.loop.generate_benchmark_for_iteration")
    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_run_loop_passes_feedback_and_benchmark_notes_to_improver(
        self,
        mock_parse_skill_md,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
        mock_generate_benchmark,
        mock_generate_static_review,
    ):
        mock_parse_skill_md.return_value = (
            "sample-skill",
            "demo",
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n',
        )
        mock_grade_response.return_value = {
            "expectations": [{"text": "assertion", "passed": False, "evidence": "missing"}],
            "summary": {"passed": 0, "failed": 1, "total": 1, "pass_rate": 0.0},
        }
        mock_improve_content.return_value = '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n'
        mock_generate_benchmark.return_value = {
            "skill_name": "sample-skill",
            "notes": ["Candidate is slower but more accurate"],
        }

        def _write_feedback(*, iteration_dir, **kwargs):
            (iteration_dir / "feedback.json").write_text(
                json.dumps(
                    {
                        "reviews": [
                            {
                                "run_id": "eval-1-candidate-run-1",
                                "feedback": "Please make the instructions clearer.",
                            }
                        ]
                    }
                )
            )

        mock_generate_static_review.side_effect = _write_feedback

        with tempfile.TemporaryDirectory() as d:
            results_dir = Path(d) / "results"
            candidate_run_dir = results_dir / "iteration-1" / "eval-1" / "candidate" / "run-1"
            baseline_run_dir = results_dir / "iteration-1" / "eval-1" / "baseline" / "run-1"
            mock_run_iteration_evals.return_value = {
                "candidate": {
                    1: [
                        _run_result(
                            response_text="candidate response",
                            run_dir=candidate_run_dir,
                            triggered=True,
                        )
                    ],
                },
                "baseline": {
                    1: [
                        _run_result(
                            response_text="baseline response",
                            run_dir=baseline_run_dir,
                            triggered=True,
                        )
                    ],
                },
            }
            run_loop(
                evals=[{"id": 1, "prompt": "Evaluate my skill", "assertions": [{"text": "assertion"}]}],
                skill_path=Path("."),
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=2,
                holdout=0,
                patience=1,
                pass_rate_threshold=1.0,
                num_workers=1,
                timeout=30,
                results_dir=results_dir,
                runs_per_eval=1,
            )

            self.assertEqual(
                mock_improve_content.call_args.kwargs["benchmark_notes"],
                ["Candidate is slower but more accurate"],
            )
            self.assertTrue(
                any(
                    "Please make the instructions clearer." in item
                    for item in mock_improve_content.call_args.kwargs["review_feedback"]
                )
            )

    @patch("skill_eval_runner.loop.generate_static_review")
    @patch("skill_eval_runner.loop.generate_benchmark_for_iteration")
    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_run_loop_generates_auto_review_feedback_without_human_input(
        self,
        mock_parse_skill_md,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
        mock_generate_benchmark,
        mock_generate_static_review,
    ):
        mock_parse_skill_md.return_value = (
            "sample-skill",
            "demo",
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n',
        )
        mock_grade_response.return_value = {
            "expectations": [{"text": "assertion", "passed": False, "evidence": "missing"}],
            "summary": {"passed": 0, "failed": 1, "total": 1, "pass_rate": 0.0},
        }
        mock_improve_content.return_value = '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n'
        mock_generate_benchmark.return_value = {
            "skill_name": "sample-skill",
            "notes": ["Candidate is slower but more accurate"],
            "analysis": {
                "configurations": {"primary": "candidate", "baseline": "baseline"},
                "assertions": [
                    {
                        "expectation": "uses specialized workflow",
                        "pattern": "skill_regression",
                        "note": "candidate regressed",
                    }
                ],
                "evals": [
                    {
                        "eval_id": 1,
                        "eval_name": "workflow-basics",
                        "configuration": "candidate",
                        "pattern": "high_variance",
                        "note": "workflow is flaky",
                    }
                ],
                "metrics": [],
                "notes": ["summary note"],
            },
        }

        with tempfile.TemporaryDirectory() as d:
            results_dir = Path(d) / "results"
            candidate_run_dir = results_dir / "iteration-1" / "eval-1" / "candidate" / "run-1"
            baseline_run_dir = results_dir / "iteration-1" / "eval-1" / "baseline" / "run-1"
            mock_run_iteration_evals.return_value = {
                "candidate": {
                    1: [
                        _run_result(
                            response_text="candidate response",
                            run_dir=candidate_run_dir,
                            triggered=True,
                        )
                    ],
                },
                "baseline": {
                    1: [
                        _run_result(
                            response_text="baseline response",
                            run_dir=baseline_run_dir,
                            triggered=True,
                        )
                    ],
                },
            }
            run_loop(
                evals=[{"id": 1, "prompt": "Evaluate my skill", "assertions": [{"text": "assertion"}]}],
                skill_path=Path("."),
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=2,
                holdout=0,
                patience=1,
                pass_rate_threshold=1.0,
                num_workers=1,
                timeout=30,
                results_dir=results_dir,
                runs_per_eval=1,
            )

            review_feedback = mock_improve_content.call_args.kwargs["review_feedback"]
            self.assertTrue(review_feedback)
            self.assertTrue(
                any("uses specialized workflow" in item for item in review_feedback)
            )
            self.assertTrue((results_dir / "iteration-1" / "auto_feedback.json").exists())

    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    @patch("skill_eval_runner.loop.generate_benchmark_for_iteration")
    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_run_loop_waits_for_all_quality_gates_before_stopping(
        self,
        mock_parse_skill_md,
        mock_generate_benchmark,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
    ):
        original_content = (
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nOld body.\n'
        )
        improved_content = (
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nImproved body.\n'
        )

        mock_parse_skill_md.return_value = (
            "sample-skill",
            "demo",
            original_content,
        )
        mock_grade_response.return_value = {
            "expectations": [{"text": "assertion", "passed": True, "evidence": "ok"}],
            "summary": {"passed": 1, "failed": 0, "total": 1, "pass_rate": 1.0},
        }
        mock_improve_content.return_value = improved_content
        mock_generate_benchmark.side_effect = [
            {
                "skill_name": "sample-skill",
                "notes": ["Correct but too slow"],
                "quality_gates": {
                    "correctness": {"passed": True},
                    "stability": {"passed": True},
                    "performance": {"passed": False},
                    "overall": {"passed": False},
                },
            },
            {
                "skill_name": "sample-skill",
                "notes": ["All gates passed"],
                "quality_gates": {
                    "correctness": {"passed": True},
                    "stability": {"passed": True},
                    "performance": {"passed": True},
                    "overall": {"passed": True},
                },
            },
        ]

        with tempfile.TemporaryDirectory() as d:
            skill_path = Path(d) / "skill"
            skill_path.mkdir()
            (skill_path / "SKILL.md").write_text(original_content)

            mock_run_iteration_evals.side_effect = [
                {
                    "candidate": {1: [_run_result(response_text="pass", run_dir=skill_path / "tmp1", triggered=True)]},
                    "baseline": {1: [_run_result(response_text="pass", run_dir=skill_path / "tmp2", triggered=True)]},
                },
                {
                    "candidate": {1: [_run_result(response_text="pass", run_dir=skill_path / "tmp3", triggered=True)]},
                    "baseline": {1: [_run_result(response_text="pass", run_dir=skill_path / "tmp4", triggered=True)]},
                },
            ]

            result = run_loop(
                evals=[{"id": 1, "prompt": "Evaluate my skill", "assertions": [{"text": "assertion"}]}],
                skill_path=skill_path,
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=3,
                holdout=0,
                patience=2,
                pass_rate_threshold=1.0,
                num_workers=1,
                timeout=30,
            )

            self.assertEqual(mock_run_iteration_evals.call_count, 2)
            self.assertEqual(
                mock_run_iteration_evals.call_args_list[1].kwargs["candidate_content"],
                improved_content,
            )
            self.assertEqual(result["exit_reason"], "quality_gates_passed")
            self.assertTrue(result["best_quality_gates"]["overall"]["passed"])
            self.assertEqual((skill_path / "SKILL.md").read_text(), improved_content)

    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    def test_run_loop_does_not_apply_best_content_when_threshold_not_met(
        self,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
    ):
        original_content = (
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nOld body.\n'
        )
        improved_content = (
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nNew body.\n'
        )

        def _grading_for_response(*, response, **kwargs):
            passed = response == "pass"
            return {
                "expectations": [
                    {
                        "text": "assertion",
                        "passed": passed,
                        "evidence": response,
                    }
                ],
                "summary": {
                    "passed": 1 if passed else 0,
                    "failed": 0 if passed else 1,
                    "total": 1,
                    "pass_rate": 1.0 if passed else 0.0,
                },
            }

        mock_grade_response.side_effect = _grading_for_response
        mock_improve_content.return_value = improved_content

        with tempfile.TemporaryDirectory() as d:
            skill_path = Path(d) / "skill"
            skill_path.mkdir()
            (skill_path / "SKILL.md").write_text(original_content)

            mock_run_iteration_evals.side_effect = [
                {
                    "candidate": {1: [_run_result(response_text="fail", run_dir=skill_path / "tmp1", triggered=True)]},
                    "baseline": {1: [_run_result(response_text="fail", run_dir=skill_path / "tmp2", triggered=True)]},
                },
                {
                    "candidate": {1: [_run_result(response_text="pass", run_dir=skill_path / "tmp3", triggered=True)]},
                    "baseline": {1: [_run_result(response_text="pass", run_dir=skill_path / "tmp4", triggered=True)]},
                },
            ]

            result = run_loop(
                evals=[{"id": 1, "prompt": "Evaluate my skill", "assertions": [{"text": "assertion"}]}],
                skill_path=skill_path,
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=2,
                holdout=0,
                patience=2,
                pass_rate_threshold=1.1,
                num_workers=1,
                timeout=30,
            )

            self.assertEqual((skill_path / "SKILL.md").read_text(), original_content)
            self.assertEqual(result["best_content"], improved_content)
            self.assertFalse(result["applied_best_content"])
            self.assertEqual(result["writeback_reason"], "threshold_not_met")

    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    def test_run_loop_rejects_invalid_improved_content(
        self,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
    ):
        original_content = (
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nOld body.\n'
        )
        invalid_content = "this is not a valid skill file"

        mock_grade_response.return_value = {
            "expectations": [{"text": "assertion", "passed": False, "evidence": "fail"}],
            "summary": {"passed": 0, "failed": 1, "total": 1, "pass_rate": 0.0},
        }
        mock_improve_content.return_value = invalid_content

        with tempfile.TemporaryDirectory() as d:
            skill_path = Path(d) / "skill"
            skill_path.mkdir()
            (skill_path / "SKILL.md").write_text(original_content)

            mock_run_iteration_evals.side_effect = [
                {
                    "candidate": {1: [_run_result(response_text="fail", run_dir=skill_path / "tmp1", triggered=True)]},
                    "baseline": {1: [_run_result(response_text="fail", run_dir=skill_path / "tmp2", triggered=True)]},
                },
                {
                    "candidate": {1: [_run_result(response_text="fail", run_dir=skill_path / "tmp3", triggered=True)]},
                    "baseline": {1: [_run_result(response_text="fail", run_dir=skill_path / "tmp4", triggered=True)]},
                },
            ]

            run_loop(
                evals=[{"id": 1, "prompt": "Evaluate my skill", "assertions": [{"text": "assertion"}]}],
                skill_path=skill_path,
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=2,
                holdout=0,
                patience=2,
                pass_rate_threshold=1.0,
                num_workers=1,
                timeout=30,
            )

            self.assertEqual(
                mock_run_iteration_evals.call_args_list[1].kwargs["candidate_content"],
                original_content,
            )
            self.assertEqual((skill_path / "SKILL.md").read_text(), original_content)

    @patch("skill_eval_runner.loop.generate_static_review")
    @patch("skill_eval_runner.loop.generate_benchmark_for_iteration")
    @patch("skill_eval_runner.loop.improve_content")
    @patch("skill_eval_runner.loop.grade_response")
    @patch("skill_eval_runner.loop.run_iteration_evals")
    @patch("skill_eval_runner.loop.parse_skill_md")
    def test_run_loop_uses_iteration_runner_and_generates_review_artifacts(
        self,
        mock_parse_skill_md,
        mock_run_iteration_evals,
        mock_grade_response,
        mock_improve_content,
        mock_generate_benchmark,
        mock_generate_static_review,
    ):
        mock_parse_skill_md.return_value = (
            "sample-skill",
            "demo",
            '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n',
        )
        mock_grade_response.return_value = {
            "expectations": [{"text": "assertion", "passed": True, "evidence": "ok"}],
            "summary": {"passed": 1, "failed": 0, "total": 1, "pass_rate": 1.0},
        }
        mock_improve_content.return_value = '---\nname: sample-skill\ndescription: "demo"\n---\n\nBody.\n'
        mock_generate_benchmark.return_value = {"skill_name": "sample-skill"}

        with tempfile.TemporaryDirectory() as d:
            results_dir = Path(d) / "results"
            candidate_run_dir = results_dir / "iteration-1" / "eval-1" / "candidate" / "run-1"
            baseline_run_dir = results_dir / "iteration-1" / "eval-1" / "baseline" / "run-1"
            mock_run_iteration_evals.return_value = {
                "candidate": {
                    1: SimpleNamespace(
                        response_text="candidate response",
                        run_dir=candidate_run_dir,
                    ),
                },
                "baseline": {
                    1: SimpleNamespace(
                        response_text="baseline response",
                        run_dir=baseline_run_dir,
                    ),
                },
            }
            run_loop(
                evals=[{"id": 1, "prompt": "Evaluate my skill", "assertions": [{"text": "assertion"}]}],
                skill_path=Path("."),
                provider="claude",
                model="claude-sonnet-4-6",
                max_iterations=1,
                holdout=0,
                patience=1,
                pass_rate_threshold=1.0,
                num_workers=1,
                timeout=30,
                results_dir=results_dir,
                runs_per_eval=1,
            )

            mock_run_iteration_evals.assert_called_once()
            self.assertEqual(
                mock_run_iteration_evals.call_args.kwargs["provider"],
                "claude",
            )
            self.assertEqual(
                mock_run_iteration_evals.call_args.kwargs["runs_per_eval"],
                1,
            )
            self.assertEqual(
                mock_run_iteration_evals.call_args.kwargs["iteration_dir"],
                results_dir / "iteration-1",
            )
            mock_generate_benchmark.assert_called_once_with(
                iteration_dir=results_dir / "iteration-1",
                skill_name="sample-skill",
                skill_path=str(Path(".")),
                correctness_threshold=1.0,
            )
            mock_generate_static_review.assert_called_once()


if __name__ == "__main__":
    unittest.main()
