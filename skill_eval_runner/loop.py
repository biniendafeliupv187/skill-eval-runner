"""Main optimization loop: eval -> grade -> improve -> repeat."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

from skill_eval_runner.eval_runner import run_all_evals
from skill_eval_runner.grader import grade_response
from skill_eval_runner.improver import improve_content
from skill_eval_runner.utils import parse_skill_md


def split_eval_set(
    evals: list[dict[str, Any]], holdout: float, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split evals into train and test sets by eval ID."""
    if holdout <= 0 or len(evals) < 2:
        return evals, []

    rng = random.Random(seed)
    shuffled = list(evals)
    rng.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * holdout))
    return shuffled[n_test:], shuffled[:n_test]


def _score_results(results: list[dict[str, Any]]) -> float:
    """Calculate overall pass rate from grading results."""
    total_passed = sum(r["grading"]["summary"]["passed"] for r in results)
    total_assertions = sum(r["grading"]["summary"]["total"] for r in results)
    return total_passed / total_assertions if total_assertions > 0 else 0.0


def _save_iteration(
    results_dir: Path,
    iteration: int,
    content: str,
    responses: dict[int, str],
    gradings: list[dict[str, Any]],
    improve_log: dict[str, Any] | None = None,
) -> None:
    """Save all iteration artifacts to disk."""
    it_dir = results_dir / f"iteration-{iteration}"
    (it_dir / "responses").mkdir(parents=True, exist_ok=True)
    (it_dir / "gradings").mkdir(parents=True, exist_ok=True)

    (it_dir / "skill_content.md").write_text(content)

    for eval_id, response in responses.items():
        (it_dir / "responses" / f"eval-{eval_id}.txt").write_text(response)

    for g in gradings:
        eid = g.get("eval_id", 0)
        (it_dir / "gradings" / f"eval-{eid}.json").write_text(
            json.dumps(g["grading"], ensure_ascii=False, indent=2)
        )

    if improve_log:
        (it_dir / "improve_log.json").write_text(
            json.dumps(improve_log, ensure_ascii=False, indent=2)
        )


def run_loop(
    evals: list[dict[str, Any]],
    skill_path: Path,
    provider: str = "claude",
    model: str | None = None,
    max_iterations: int = 10,
    holdout: float = 0.4,
    patience: int = 3,
    pass_rate_threshold: float = 1.0,
    num_workers: int = 3,
    timeout: int = 120,
    verbose: bool = False,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the full eval -> grade -> improve loop.

    Returns a dict with best_content, best_test_score, history, exit_reason.
    """
    name, description, current_content = parse_skill_md(skill_path)
    original_content = current_content

    train_set, test_set = split_eval_set(evals, holdout)
    all_evals = train_set + test_set
    train_ids = {e["id"] for e in train_set}
    test_ids = {e["id"] for e in test_set}

    if verbose:
        print(
            f"Split: {len(train_set)} train, {len(test_set)} test "
            f"(holdout={holdout})",
            file=sys.stderr,
        )

    history: list[dict[str, Any]] = []
    best_content = current_content
    best_test_score = -1.0
    no_improve_count = 0
    exit_reason = "max_iterations"

    for iteration in range(1, max_iterations + 1):
        if verbose:
            print(f"\n{'='*60}", file=sys.stderr)
            print(f"Iteration {iteration}/{max_iterations}", file=sys.stderr)
            print(f"{'='*60}", file=sys.stderr)

        # ── Step 1: Run all evals ──
        if verbose:
            print("  Running evals...", file=sys.stderr)

        responses = run_all_evals(
            skill_content=current_content,
            evals=all_evals,
            provider=provider,
            model=model,
            timeout=timeout,
            num_workers=num_workers,
            verbose=verbose,
        )

        # ── Step 2: Grade all responses ──
        if verbose:
            print("  Grading responses...", file=sys.stderr)

        all_gradings: list[dict[str, Any]] = []
        for e in all_evals:
            eid = e["id"]
            response = responses.get(eid, "")
            if not response:
                grading = {
                    "expectations": [
                        {"text": a["text"], "passed": False, "evidence": "no response"}
                        for a in e.get("assertions", [])
                    ],
                    "summary": {
                        "passed": 0,
                        "failed": len(e.get("assertions", [])),
                        "total": len(e.get("assertions", [])),
                        "pass_rate": 0.0,
                    },
                }
            else:
                grading = grade_response(
                    response=response,
                    assertions=e.get("assertions", []),
                    eval_prompt=e["prompt"],
                    provider=provider,
                    model=model,
                )
            all_gradings.append(
                {
                    "eval_id": eid,
                    "prompt": e["prompt"],
                    "grading": grading,
                    "response_excerpt": response[:500] if response else "",
                }
            )

        # ── Step 3: Split scores ──
        train_results = [g for g in all_gradings if g["eval_id"] in train_ids]
        test_results = [g for g in all_gradings if g["eval_id"] in test_ids]

        train_score = _score_results(train_results) if train_results else 0.0
        test_score = _score_results(test_results) if test_results else train_score

        if verbose:
            print(
                f"  Scores: train={train_score:.0%}, test={test_score:.0%}",
                file=sys.stderr,
            )

        # ── Step 4: Record history ──
        iteration_record = {
            "iteration": iteration,
            "train_score": train_score,
            "test_score": test_score,
            "content_hash": hashlib.sha256(
                current_content.encode()
            ).hexdigest()[:12],
        }
        history.append(iteration_record)

        # ── Step 5: Keep/discard decision ──
        if test_score > best_test_score:
            best_content = current_content
            best_test_score = test_score
            no_improve_count = 0
            if verbose:
                print(
                    f"  >> New best! test_score={test_score:.0%}",
                    file=sys.stderr,
                )
        else:
            no_improve_count += 1
            if verbose:
                print(
                    f"  -- No improvement ({no_improve_count}/{patience})",
                    file=sys.stderr,
                )

        # ── Step 6: Save iteration artifacts ──
        if results_dir:
            _save_iteration(
                results_dir, iteration, current_content, responses, all_gradings
            )

        # ── Step 7: Check stopping criteria ──
        if test_score >= pass_rate_threshold:
            exit_reason = f"threshold_reached ({test_score:.0%})"
            if verbose:
                print(f"  !! Stopping: {exit_reason}", file=sys.stderr)
            break

        if no_improve_count >= patience:
            exit_reason = f"no_improvement_for_{patience}_rounds"
            current_content = best_content  # revert to best
            if verbose:
                print(f"  !! Stopping: {exit_reason}", file=sys.stderr)
            break

        if iteration == max_iterations:
            exit_reason = "max_iterations"
            break

        # ── Step 8: Improve content based on train failures ──
        if verbose:
            print("  Improving skill content...", file=sys.stderr)

        # Only pass blinded history (no test scores) to prevent overfitting
        blinded_history = [
            {"iteration": h["iteration"], "train_score": h["train_score"]}
            for h in history
        ]

        try:
            new_content = improve_content(
                skill_name=name,
                current_content=current_content,
                train_results=train_results,
                history=blinded_history,
                provider=provider,
                model=model,
            )
            current_content = new_content

            if results_dir:
                improve_log = {
                    "iteration": iteration,
                    "train_failures": [
                        {
                            "eval_id": r["eval_id"],
                            "failed": [
                                e
                                for e in r["grading"]["expectations"]
                                if not e["passed"]
                            ],
                        }
                        for r in train_results
                        if r["grading"]["summary"]["failed"] > 0
                    ],
                }
                log_path = results_dir / f"iteration-{iteration}" / "improve_log.json"
                log_path.write_text(
                    json.dumps(improve_log, ensure_ascii=False, indent=2)
                )

        except Exception as e:
            if verbose:
                print(f"  [WARN] Improvement failed: {e}", file=sys.stderr)
            # Continue with current content

    # ── Final output ──
    result = {
        "exit_reason": exit_reason,
        "best_content": best_content,
        "best_test_score": best_test_score,
        "iterations_run": len(history),
        "history": history,
    }

    if results_dir:
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str)
        )
        (results_dir / "best_skill_content.md").write_text(best_content)

    # Auto-apply: write back to SKILL.md if content improved
    if best_content != original_content:
        skill_md = skill_path / "SKILL.md"
        skill_md.write_text(best_content)
        if verbose:
            print(f"  >> Applied best content to {skill_md}", file=sys.stderr)

    return result
