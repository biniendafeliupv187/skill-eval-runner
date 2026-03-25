"""Tests for benchmark aggregation over iteration workspaces."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skill_eval_runner.benchmark import generate_benchmark_for_iteration


class TestBenchmarkGeneration(unittest.TestCase):
    def _write_eval_metadata(
        self,
        iteration_dir: Path,
        *,
        eval_id: int,
        eval_name: str,
        prompt: str,
        assertions: list[dict[str, str]],
    ) -> None:
        eval_dir = iteration_dir / f"eval-{eval_id}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "eval_metadata.json").write_text(
            json.dumps(
                {
                    "eval_id": eval_id,
                    "eval_name": eval_name,
                    "prompt": prompt,
                    "assertions": assertions,
                }
            )
        )

    def _write_run(
        self,
        iteration_dir: Path,
        *,
        eval_id: int,
        configuration: str,
        run_number: int,
        expectations: list[dict[str, object]],
        time_seconds: float,
        tokens: int,
        tool_calls: int = 0,
        errors: int = 0,
    ) -> None:
        run_dir = (
            iteration_dir
            / f"eval-{eval_id}"
            / configuration
            / f"run-{run_number}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        passed = sum(1 for expectation in expectations if expectation["passed"])
        total = len(expectations)
        failed = total - passed
        (run_dir / "grading.json").write_text(
            json.dumps(
                {
                    "expectations": expectations,
                    "summary": {
                        "passed": passed,
                        "failed": failed,
                        "total": total,
                        "pass_rate": round(passed / total, 4) if total else 0.0,
                    },
                }
            )
        )
        (run_dir / "timing.json").write_text(
            json.dumps(
                {
                    "total_duration_seconds": time_seconds,
                    "total_tokens": tokens,
                }
            )
        )
        (run_dir / "outputs").mkdir()
        (run_dir / "outputs" / "metrics.json").write_text(
            json.dumps(
                {
                    "total_tool_calls": tool_calls,
                    "errors_encountered": errors,
                }
            )
        )

    def test_generate_benchmark_for_iteration_summarizes_candidate_and_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            iteration_dir = Path(d) / "iteration-1"
            candidate_run = iteration_dir / "eval-1" / "candidate" / "run-1"
            baseline_run = iteration_dir / "eval-1" / "baseline" / "run-1"
            candidate_run.mkdir(parents=True)
            baseline_run.mkdir(parents=True)

            (iteration_dir / "eval-1" / "eval_metadata.json").write_text(
                json.dumps(
                    {
                        "eval_id": 1,
                        "eval_name": "single-eval",
                        "prompt": "Evaluate my skill",
                        "assertions": [{"text": "mentions benchmark"}],
                    }
                )
            )

            (candidate_run / "grading.json").write_text(
                json.dumps(
                    {
                        "expectations": [
                            {
                                "text": "mentions benchmark",
                                "passed": True,
                                "evidence": "benchmark",
                            }
                        ],
                        "summary": {
                            "passed": 1,
                            "failed": 0,
                            "total": 1,
                            "pass_rate": 1.0,
                        },
                    }
                )
            )
            (baseline_run / "grading.json").write_text(
                json.dumps(
                    {
                        "expectations": [
                            {
                                "text": "mentions benchmark",
                                "passed": False,
                                "evidence": "missing",
                            }
                        ],
                        "summary": {
                            "passed": 0,
                            "failed": 1,
                            "total": 1,
                            "pass_rate": 0.0,
                        },
                    }
                )
            )
            (candidate_run / "timing.json").write_text(
                json.dumps({"total_duration_seconds": 2.5, "total_tokens": 120})
            )
            (baseline_run / "timing.json").write_text(
                json.dumps({"total_duration_seconds": 1.0, "total_tokens": 80})
            )
            (candidate_run / "outputs").mkdir()
            (baseline_run / "outputs").mkdir()
            (candidate_run / "outputs" / "metrics.json").write_text(
                json.dumps(
                    {
                        "tool_calls": {"Read": 2, "Bash": 1},
                        "total_tool_calls": 3,
                        "errors_encountered": 0,
                    }
                )
            )
            (baseline_run / "outputs" / "metrics.json").write_text(
                json.dumps(
                    {
                        "tool_calls": {"Read": 1},
                        "total_tool_calls": 1,
                        "errors_encountered": 1,
                    }
                )
            )

            benchmark = generate_benchmark_for_iteration(
                iteration_dir=iteration_dir,
                skill_name="sample-skill",
                skill_path="/tmp/sample-skill",
            )

            self.assertEqual(benchmark["skill_name"], "sample-skill")
            self.assertEqual(benchmark["metadata"]["skill_name"], "sample-skill")
            self.assertEqual(benchmark["metadata"]["evals_run"], [1])
            self.assertEqual(benchmark["metadata"]["runs_per_configuration"], 1)
            self.assertEqual(
                benchmark["run_summary"]["candidate"]["pass_rate"]["mean"], 1.0
            )
            self.assertEqual(
                benchmark["run_summary"]["baseline"]["pass_rate"]["mean"], 0.0
            )
            self.assertEqual(benchmark["run_summary"]["delta"]["pass_rate"], "+1.00")
            self.assertEqual(
                benchmark["run_summary"]["candidate"]["tool_calls"]["mean"], 3.0
            )
            self.assertEqual(
                benchmark["run_summary"]["baseline"]["errors"]["mean"], 1.0
            )
            candidate_result = next(
                run for run in benchmark["runs"] if run["configuration"] == "candidate"
            )
            self.assertEqual(candidate_result["result"]["tool_calls"], 3)
            self.assertEqual(candidate_result["result"]["errors"], 0)
            self.assertTrue(benchmark["notes"])
            self.assertIn("quality_gates", benchmark)
            self.assertTrue(benchmark["quality_gates"]["correctness"]["passed"])
            self.assertTrue(benchmark["quality_gates"]["stability"]["passed"])
            self.assertTrue(benchmark["quality_gates"]["performance"]["passed"])
            self.assertTrue(benchmark["quality_gates"]["overall"]["passed"])
            self.assertTrue((iteration_dir / "analysis.json").exists())
            self.assertTrue((iteration_dir / "benchmark.json").exists())

    def test_generate_benchmark_for_iteration_analyzes_assertions_evals_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            iteration_dir = Path(d) / "iteration-1"

            self._write_eval_metadata(
                iteration_dir,
                eval_id=1,
                eval_name="workflow-basics",
                prompt="Handle the standard workflow",
                assertions=[
                    {"text": "common formatting"},
                    {"text": "uses specialized workflow"},
                    {"text": "mentions exact id"},
                ],
            )
            self._write_eval_metadata(
                iteration_dir,
                eval_id=2,
                eval_name="edge-case-handling",
                prompt="Handle the edge case cleanly",
                assertions=[
                    {"text": "captures edge case"},
                    {"text": "returns summary"},
                ],
            )

            self._write_run(
                iteration_dir,
                eval_id=1,
                configuration="candidate",
                run_number=1,
                expectations=[
                    {"text": "common formatting", "passed": True, "evidence": "ok"},
                    {
                        "text": "uses specialized workflow",
                        "passed": True,
                        "evidence": "ok",
                    },
                    {"text": "mentions exact id", "passed": True, "evidence": "ok"},
                ],
                time_seconds=14.0,
                tokens=2600,
                tool_calls=4,
            )
            self._write_run(
                iteration_dir,
                eval_id=1,
                configuration="candidate",
                run_number=2,
                expectations=[
                    {"text": "common formatting", "passed": True, "evidence": "ok"},
                    {
                        "text": "uses specialized workflow",
                        "passed": True,
                        "evidence": "ok",
                    },
                    {
                        "text": "mentions exact id",
                        "passed": False,
                        "evidence": "missing id",
                    },
                ],
                time_seconds=6.0,
                tokens=1100,
                tool_calls=2,
            )
            self._write_run(
                iteration_dir,
                eval_id=1,
                configuration="baseline",
                run_number=1,
                expectations=[
                    {"text": "common formatting", "passed": True, "evidence": "ok"},
                    {
                        "text": "uses specialized workflow",
                        "passed": False,
                        "evidence": "missing workflow",
                    },
                    {
                        "text": "mentions exact id",
                        "passed": False,
                        "evidence": "missing id",
                    },
                ],
                time_seconds=2.0,
                tokens=420,
                tool_calls=1,
            )
            self._write_run(
                iteration_dir,
                eval_id=1,
                configuration="baseline",
                run_number=2,
                expectations=[
                    {"text": "common formatting", "passed": True, "evidence": "ok"},
                    {
                        "text": "uses specialized workflow",
                        "passed": False,
                        "evidence": "missing workflow",
                    },
                    {
                        "text": "mentions exact id",
                        "passed": False,
                        "evidence": "missing id",
                    },
                ],
                time_seconds=2.0,
                tokens=430,
                tool_calls=1,
            )

            self._write_run(
                iteration_dir,
                eval_id=2,
                configuration="candidate",
                run_number=1,
                expectations=[
                    {"text": "captures edge case", "passed": True, "evidence": "ok"},
                    {"text": "returns summary", "passed": True, "evidence": "ok"},
                ],
                time_seconds=18.0,
                tokens=3200,
                tool_calls=5,
            )
            self._write_run(
                iteration_dir,
                eval_id=2,
                configuration="candidate",
                run_number=2,
                expectations=[
                    {
                        "text": "captures edge case",
                        "passed": False,
                        "evidence": "missed branch",
                    },
                    {"text": "returns summary", "passed": True, "evidence": "ok"},
                ],
                time_seconds=4.0,
                tokens=900,
                tool_calls=1,
            )
            self._write_run(
                iteration_dir,
                eval_id=2,
                configuration="baseline",
                run_number=1,
                expectations=[
                    {
                        "text": "captures edge case",
                        "passed": False,
                        "evidence": "missed branch",
                    },
                    {"text": "returns summary", "passed": True, "evidence": "ok"},
                ],
                time_seconds=2.0,
                tokens=410,
                tool_calls=1,
            )
            self._write_run(
                iteration_dir,
                eval_id=2,
                configuration="baseline",
                run_number=2,
                expectations=[
                    {
                        "text": "captures edge case",
                        "passed": False,
                        "evidence": "missed branch",
                    },
                    {"text": "returns summary", "passed": True, "evidence": "ok"},
                ],
                time_seconds=2.0,
                tokens=415,
                tool_calls=1,
            )

            benchmark = generate_benchmark_for_iteration(
                iteration_dir=iteration_dir,
                skill_name="sample-skill",
                skill_path="/tmp/sample-skill",
            )

            analysis = json.loads((iteration_dir / "analysis.json").read_text())
            self.assertIn("assertions", analysis)
            self.assertIn("evals", analysis)
            self.assertIn("metrics", analysis)
            self.assertIn("notes", analysis)

            assertion_patterns = {item["pattern"] for item in analysis["assertions"]}
            self.assertIn("non_discriminating", assertion_patterns)
            self.assertIn("skill_value", assertion_patterns)
            self.assertIn("high_variance", assertion_patterns)

            eval_patterns = {item["pattern"] for item in analysis["evals"]}
            self.assertIn("high_variance", eval_patterns)

            metric_patterns = {item["pattern"] for item in analysis["metrics"]}
            self.assertIn("time_tradeoff", metric_patterns)
            self.assertIn("resource_variance", metric_patterns)

            quality_gates = benchmark["quality_gates"]
            self.assertFalse(quality_gates["correctness"]["passed"])
            self.assertFalse(quality_gates["stability"]["passed"])
            self.assertFalse(quality_gates["performance"]["passed"])
            self.assertFalse(quality_gates["overall"]["passed"])
            self.assertFalse(
                quality_gates["stability"]["checks"]["assertion_variance"]["passed"]
            )
            self.assertFalse(
                quality_gates["performance"]["checks"]["time_budget"]["passed"]
            )

            notes = benchmark["notes"]
            self.assertTrue(
                any(
                    "common formatting" in note
                    and "differentiate skill value" in note
                    for note in notes
                )
            )
            self.assertTrue(
                any(
                    "uses specialized workflow" in note
                    and "clearly adds value" in note
                    for note in notes
                )
            )
            self.assertTrue(
                any(
                    "edge-case-handling" in note and "high variance" in note
                    for note in notes
                )
            )
            self.assertTrue(
                any(
                    "average execution time" in note
                    and "improving pass rate" in note
                    for note in notes
                )
            )


if __name__ == "__main__":
    unittest.main()
