"""Generate human-readable reports from loop results."""
from __future__ import annotations

import sys
from typing import Any


def print_report(result: dict[str, Any], verbose: bool = False) -> None:
    """Print a summary report of the optimization run."""
    print("\n" + "=" * 60)
    print("  skill-eval-runner — Results")
    print("=" * 60)

    print(f"\n  Exit reason:    {result['exit_reason']}")
    print(f"  Iterations run: {result['iterations_run']}")
    print(f"  Best test score: {result['best_test_score']:.0%}")

    history = result.get("history", [])
    if history:
        print(f"\n  {'Iter':>4}  {'Train':>7}  {'Test':>7}")
        print(f"  {'----':>4}  {'-----':>7}  {'----':>7}")
        for h in history:
            train = f"{h['train_score']:.0%}"
            test = f"{h['test_score']:.0%}"
            print(f"  {h['iteration']:>4}  {train:>7}  {test:>7}")

    print("\n" + "=" * 60)
