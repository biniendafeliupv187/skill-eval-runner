"""Tests for automated review feedback generation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skill_eval_runner.review import generate_auto_feedback


class TestAutoReview(unittest.TestCase):
    def test_generate_auto_feedback_creates_actionable_feedback_from_analysis(self):
        with tempfile.TemporaryDirectory() as d:
            iteration_dir = Path(d) / "iteration-1"
            iteration_dir.mkdir(parents=True)

            benchmark = {
                "analysis": {
                    "configurations": {"primary": "candidate", "baseline": "baseline"},
                    "assertions": [
                        {
                            "expectation": "uses specialized workflow",
                            "pattern": "skill_regression",
                            "note": "candidate regressed",
                        },
                        {
                            "expectation": "mentions exact id",
                            "pattern": "high_variance",
                            "note": "candidate is inconsistent",
                        },
                    ],
                    "evals": [
                        {
                            "eval_id": 2,
                            "eval_name": "edge-case-handling",
                            "configuration": "candidate",
                            "pattern": "high_variance",
                            "note": "edge case is flaky",
                        }
                    ],
                    "metrics": [
                        {
                            "metric": "time_seconds",
                            "pattern": "time_tradeoff",
                            "note": "candidate is slower but more accurate",
                        }
                    ],
                    "notes": ["summary note"],
                }
            }

            feedback = generate_auto_feedback(
                iteration_dir=iteration_dir,
                benchmark=benchmark,
            )

            self.assertTrue(
                any(
                    "uses specialized workflow" in item
                    and "regression" in item.lower()
                    for item in feedback
                )
            )
            self.assertTrue(
                any(
                    "mentions exact id" in item
                    and "stabilize" in item.lower()
                    for item in feedback
                )
            )
            self.assertTrue(
                any(
                    "edge-case-handling" in item
                    and "deterministic" in item.lower()
                    for item in feedback
                )
            )
            self.assertTrue(
                any(
                    "time" in item.lower()
                    and "overhead" in item.lower()
                    for item in feedback
                )
            )

            saved = json.loads((iteration_dir / "auto_feedback.json").read_text())
            self.assertEqual(saved["feedback"], feedback)


if __name__ == "__main__":
    unittest.main()
