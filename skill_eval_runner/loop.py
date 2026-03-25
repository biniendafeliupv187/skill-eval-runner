"""Main optimization loop: eval -> grade -> improve -> repeat."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

from skill_eval_runner.benchmark import generate_benchmark_for_iteration
from skill_eval_runner.execution import run_iteration_evals
from skill_eval_runner.grader import grade_response
from skill_eval_runner.improver import improve_content
from skill_eval_runner.review import (
    generate_auto_feedback,
    generate_static_review,
    load_feedback_summary,
)
from skill_eval_runner.utils import parse_skill_md


def split_eval_set(
    evals: list[dict[str, Any]], holdout: float, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split evals into train and test sets, stratified by should_trigger when present."""
    if holdout <= 0 or len(evals) < 2:
        return evals, []

    if all(isinstance(e.get("should_trigger"), bool) for e in evals):
        rng = random.Random(seed)
        trigger_evals = [e for e in evals if e["should_trigger"]]
        no_trigger_evals = [e for e in evals if not e["should_trigger"]]
        rng.shuffle(trigger_evals)
        rng.shuffle(no_trigger_evals)

        def _split_group(group: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            if not group:
                return [], []
            n_test = max(1, int(len(group) * holdout))
            return group[n_test:], group[:n_test]

        trigger_train, trigger_test = _split_group(trigger_evals)
        no_trigger_train, no_trigger_test = _split_group(no_trigger_evals)
        return trigger_train + no_trigger_train, trigger_test + no_trigger_test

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


def _write_grading(run_dir: Path, grading: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "grading.json").write_text(
        json.dumps(grading, ensure_ascii=False, indent=2)
    )


def _normalize_runs(
    run_entry: Any,
) -> list[Any]:
    if isinstance(run_entry, list):
        return run_entry
    return [run_entry]


def _with_trigger_expectation(
    grading: dict[str, Any],
    *,
    should_trigger: bool | None,
    triggered: bool,
) -> dict[str, Any]:
    if should_trigger is None:
        return grading

    expectations = list(grading.get("expectations", []))
    passed = triggered == should_trigger
    expectations.append(
        {
            "text": (
                "Skill trigger matched expectation"
                if should_trigger
                else "Skill did not trigger as expected"
            ),
            "passed": passed,
            "evidence": f"triggered={triggered}, expected={should_trigger}",
        }
    )

    passed_count = sum(1 for item in expectations if item["passed"])
    total = len(expectations)
    return {
        **grading,
        "expectations": expectations,
        "summary": {
            "passed": passed_count,
            "failed": total - passed_count,
            "total": total,
            "pass_rate": passed_count / total if total > 0 else 0.0,
        },
    }


def _is_valid_skill_content(expected_name: str, content: str) -> bool:
    if not content.strip().startswith("---"):
        return False

    lines = content.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return False

    found_name = None
    found_description = None
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if stripped.startswith("name:"):
            found_name = stripped.split(":", 1)[1].strip().strip('"').strip("'")
        if stripped.startswith("description:"):
            found_description = stripped.split(":", 1)[1].strip()

    return found_name == expected_name and bool(found_description)


def _quality_gate_passed(quality_gates: dict[str, Any], gate_name: str) -> bool:
    return bool(quality_gates.get(gate_name, {}).get("passed", False))


def _quality_gate_rank(
    quality_gates: dict[str, Any],
    test_score: float,
) -> tuple[int, int, int, int, float]:
    return (
        int(_quality_gate_passed(quality_gates, "overall")),
        int(_quality_gate_passed(quality_gates, "correctness")),
        int(_quality_gate_passed(quality_gates, "stability")),
        int(_quality_gate_passed(quality_gates, "performance")),
        test_score,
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
    runs_per_eval: int = 1,
    dry_run: bool = False,
    timeout: int = 180,
    verbose: bool = False,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the full eval -> grade -> improve loop.

    Returns a dict with best_content, best_test_score, history, exit_reason.
    """
    if provider != "claude":
        raise ValueError("Only the claude provider is supported")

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
    best_quality_gates: dict[str, Any] = {}
    best_rank = _quality_gate_rank(best_quality_gates, best_test_score)
    no_improve_count = 0
    exit_reason = "max_iterations"

    for iteration in range(1, max_iterations + 1):
        if verbose:
            print(f"\n{'=' * 60}", file=sys.stderr)
            print(f"Iteration {iteration}/{max_iterations}", file=sys.stderr)
            print(f"{'=' * 60}", file=sys.stderr)

        temp_iteration_dir: tempfile.TemporaryDirectory[str] | None = None
        if results_dir:
            iteration_dir = results_dir / f"iteration-{iteration}"
            iteration_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_iteration_dir = tempfile.TemporaryDirectory(
                prefix="skill-eval-runner-iteration-"
            )
            iteration_dir = Path(temp_iteration_dir.name)

        if verbose:
            print("  Running evals...", file=sys.stderr)

        try:
            iteration_results = run_iteration_evals(
                skill_name=name,
                skill_source_dir=skill_path,
                candidate_content=current_content,
                baseline_content=original_content,
                evals=all_evals,
                iteration_dir=iteration_dir,
                provider=provider,
                model=model,
                timeout=timeout,
                num_workers=num_workers,
                runs_per_eval=runs_per_eval,
                verbose=verbose,
            )

            candidate_runs = iteration_results["candidate"]
            baseline_runs = iteration_results["baseline"]

            if verbose:
                print("  Grading responses...", file=sys.stderr)

            candidate_gradings: list[dict[str, Any]] = []
            baseline_gradings: list[dict[str, Any]] = []
            for e in all_evals:
                eid = e["id"]
                expected_trigger = e.get("should_trigger")
                for run_index, candidate_run in enumerate(
                    _normalize_runs(candidate_runs[eid]), start=1
                ):
                    candidate_response = candidate_run.response_text
                    candidate_grading = grade_response(
                        response=candidate_response,
                        assertions=e.get("assertions", []),
                        eval_prompt=e["prompt"],
                        provider=provider,
                        model=model,
                    )
                    candidate_grading = _with_trigger_expectation(
                        candidate_grading,
                        should_trigger=expected_trigger,
                        triggered=getattr(candidate_run, "triggered", False),
                    )
                    _write_grading(candidate_run.run_dir, candidate_grading)
                    candidate_gradings.append(
                        {
                            "eval_id": eid,
                            "run_number": run_index,
                            "prompt": e["prompt"],
                            "grading": candidate_grading,
                            "response_excerpt": candidate_response[:500],
                        }
                    )

                for run_index, baseline_run in enumerate(
                    _normalize_runs(baseline_runs[eid]), start=1
                ):
                    baseline_response = baseline_run.response_text
                    baseline_grading = grade_response(
                        response=baseline_response,
                        assertions=e.get("assertions", []),
                        eval_prompt=e["prompt"],
                        provider=provider,
                        model=model,
                    )
                    baseline_grading = _with_trigger_expectation(
                        baseline_grading,
                        should_trigger=expected_trigger,
                        triggered=getattr(baseline_run, "triggered", False),
                    )
                    _write_grading(baseline_run.run_dir, baseline_grading)
                    baseline_gradings.append(
                        {
                            "eval_id": eid,
                            "run_number": run_index,
                            "prompt": e["prompt"],
                            "grading": baseline_grading,
                            "response_excerpt": baseline_response[:500],
                        }
                    )

            train_results = [g for g in candidate_gradings if g["eval_id"] in train_ids]
            test_results = [g for g in candidate_gradings if g["eval_id"] in test_ids]
            train_score = _score_results(train_results) if train_results else 0.0
            test_score = _score_results(test_results) if test_results else train_score

            if verbose:
                print(
                    f"  Scores: train={train_score:.0%}, test={test_score:.0%}",
                    file=sys.stderr,
                )

            history.append(
                {
                    "iteration": iteration,
                    "train_score": train_score,
                    "test_score": test_score,
                    "content_hash": hashlib.sha256(
                        current_content.encode()
                    ).hexdigest()[:12],
                }
            )

            benchmark_notes: list[str] = []
            review_feedback: list[str] = []

            benchmark = generate_benchmark_for_iteration(
                iteration_dir=iteration_dir,
                skill_name=name,
                skill_path=str(skill_path),
                correctness_threshold=pass_rate_threshold,
            )
            benchmark_notes = list(benchmark.get("notes", []))
            quality_gates = benchmark.get("quality_gates", {})
            review_feedback = generate_auto_feedback(
                iteration_dir=iteration_dir,
                benchmark=benchmark,
            )

            current_rank = _quality_gate_rank(quality_gates, test_score)
            if current_rank > best_rank:
                best_content = current_content
                best_test_score = test_score
                best_quality_gates = quality_gates
                best_rank = current_rank
                no_improve_count = 0
                if verbose:
                    print(
                        "  >> New best! "
                        f"test_score={test_score:.0%}, "
                        f"overall_gate={_quality_gate_passed(quality_gates, 'overall')}",
                        file=sys.stderr,
                    )
            else:
                no_improve_count += 1
                if verbose:
                    print(
                        f"  -- No improvement ({no_improve_count}/{patience})",
                        file=sys.stderr,
                    )

            if results_dir:
                previous_workspace = (
                    results_dir / f"iteration-{iteration - 1}"
                    if iteration > 1
                    else None
                )
                try:
                    generate_static_review(
                        iteration_dir=iteration_dir,
                        skill_name=name,
                        benchmark_path=iteration_dir / "benchmark.json",
                        previous_workspace=previous_workspace,
                    )
                except Exception as exc:
                    if verbose:
                        print(
                            f"  [WARN] Review generation failed: {exc}",
                            file=sys.stderr,
                        )

                manual_feedback = load_feedback_summary(iteration_dir)
                for item in manual_feedback:
                    if item not in review_feedback:
                        review_feedback.append(item)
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
                    "baseline_summary": baseline_gradings,
                    "benchmark_summary": benchmark.get("run_summary", {}),
                    "quality_gates": quality_gates,
                    "benchmark_notes": benchmark_notes,
                    "review_feedback": review_feedback,
                }
                (iteration_dir / "improve_log.json").write_text(
                    json.dumps(improve_log, ensure_ascii=False, indent=2)
                )

            if _quality_gate_passed(quality_gates, "overall"):
                exit_reason = "quality_gates_passed"
                if verbose:
                    print(f"  !! Stopping: {exit_reason}", file=sys.stderr)
                break

            if no_improve_count >= patience:
                exit_reason = f"no_improvement_for_{patience}_rounds"
                current_content = best_content
                if verbose:
                    print(f"  !! Stopping: {exit_reason}", file=sys.stderr)
                break

            if iteration == max_iterations:
                exit_reason = "max_iterations"
                break

            if verbose:
                print("  Improving skill content...", file=sys.stderr)

            blinded_history = [
                {"iteration": h["iteration"], "train_score": h["train_score"]}
                for h in history
            ]

            try:
                proposed_content = improve_content(
                    skill_name=name,
                    current_content=current_content,
                    train_results=train_results,
                    history=blinded_history,
                    benchmark_notes=benchmark_notes,
                    review_feedback=review_feedback,
                    provider=provider,
                    model=model,
                )
                if _is_valid_skill_content(name, proposed_content):
                    current_content = proposed_content
                elif verbose:
                    print(
                        "  [WARN] Rejected invalid improved content; keeping current skill",
                        file=sys.stderr,
                    )
            except Exception as exc:
                if verbose:
                    print(f"  [WARN] Improvement failed: {exc}", file=sys.stderr)
        finally:
            if temp_iteration_dir is not None:
                temp_iteration_dir.cleanup()

    result = {
        "exit_reason": exit_reason,
        "best_content": best_content,
        "best_test_score": best_test_score,
        "best_quality_gates": best_quality_gates,
        "iterations_run": len(history),
        "history": history,
    }

    applied_best_content = False
    writeback_reason = "no_change"
    if best_content == original_content:
        writeback_reason = "no_change"
    elif dry_run:
        writeback_reason = "dry_run"
    elif not _quality_gate_passed(best_quality_gates, "correctness"):
        writeback_reason = "threshold_not_met"
    elif not _quality_gate_passed(best_quality_gates, "overall"):
        writeback_reason = "quality_gates_not_met"
    elif not _is_valid_skill_content(name, best_content):
        writeback_reason = "invalid_best_content"
    else:
        skill_md = skill_path / "SKILL.md"
        skill_md.write_text(best_content)
        applied_best_content = True
        writeback_reason = "applied"
        if verbose:
            print(f"  >> Applied best content to {skill_md}", file=sys.stderr)

    result["applied_best_content"] = applied_best_content
    result["writeback_reason"] = writeback_reason

    if results_dir:
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str)
        )
        (results_dir / "best_skill_content.md").write_text(best_content)

    return result
