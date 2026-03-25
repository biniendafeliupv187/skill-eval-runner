"""CLI argument parsing for skill-eval-runner."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from skill_eval_runner.loop import run_loop
from skill_eval_runner.reporter import print_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="skill-eval-runner",
        description="Automatically evaluate and improve skill content via eval → grade → improve loops.",
    )
    parser.add_argument(
        "--eval-set",
        required=True,
        type=Path,
        help="Path to evals.json file containing eval prompts and assertions.",
    )
    parser.add_argument(
        "--skill-path",
        required=True,
        type=Path,
        help="Path to the skill directory (containing SKILL.md).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model to use for claude -p calls (e.g. claude-sonnet-4-6).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum number of improvement iterations (default: 10).",
    )
    parser.add_argument(
        "--holdout",
        type=float,
        default=0.4,
        help="Fraction of evals to hold out for testing (default: 0.4).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Stop after N iterations with no test score improvement (default: 3).",
    )
    parser.add_argument(
        "--pass-rate-threshold",
        type=float,
        default=1.0,
        help="Stop when test pass rate reaches this threshold (default: 1.0).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=3,
        help="Number of parallel eval workers (default: 3).",
    )
    parser.add_argument(
        "--runs-per-eval",
        type=int,
        default=1,
        help="Number of repeated runs to execute for each eval/config pair (default: 1).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Timeout in seconds for each claude -p call (default: 180).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory to save iteration artifacts. If not set, no artifacts are saved.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full loop but do not write the best content back to SKILL.md.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print progress to stderr.",
    )

    args = parser.parse_args(argv)

    # Load evals
    if not args.eval_set.exists():
        print(f"Error: eval set not found: {args.eval_set}", file=sys.stderr)
        sys.exit(1)

    if not (args.skill_path / "SKILL.md").exists():
        print(f"Error: SKILL.md not found in {args.skill_path}", file=sys.stderr)
        sys.exit(1)

    with open(args.eval_set) as f:
        eval_data = json.load(f)

    evals = eval_data.get("evals", eval_data) if isinstance(eval_data, dict) else eval_data

    # Run the loop
    result = run_loop(
        evals=evals,
        skill_path=args.skill_path,
        provider="claude",
        model=args.model,
        max_iterations=args.max_iterations,
        holdout=args.holdout,
        patience=args.patience,
        pass_rate_threshold=args.pass_rate_threshold,
        num_workers=args.num_workers,
        runs_per_eval=args.runs_per_eval,
        dry_run=args.dry_run,
        timeout=args.timeout,
        verbose=args.verbose,
        results_dir=args.results_dir,
    )

    # Print report
    print_report(result, verbose=args.verbose)
