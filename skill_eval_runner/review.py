"""Review page generation helpers."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _find_review_generator() -> Path | None:
    """Find skill-creator's generate_review.py if available locally."""
    candidates = []
    env_path = os.environ.get("SKILL_CREATOR_PATH")
    if env_path:
        candidates.append(Path(env_path) / "eval-viewer" / "generate_review.py")

    candidates.extend(
        [
            Path.home()
            / ".agents"
            / "skills"
            / "skill-creator"
            / "eval-viewer"
            / "generate_review.py",
            Path.home()
            / ".codex"
            / "skills"
            / ".system"
            / "skill-creator"
            / "eval-viewer"
            / "generate_review.py",
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def generate_static_review(
    *,
    iteration_dir: Path,
    skill_name: str,
    benchmark_path: Path | None = None,
    previous_workspace: Path | None = None,
) -> Path | None:
    """Generate a standalone review HTML page when the viewer script exists."""
    script_path = _find_review_generator()
    if script_path is None:
        return None

    output_path = iteration_dir / "review.html"
    cmd = [
        "python3",
        str(script_path),
        str(iteration_dir),
        "--skill-name",
        skill_name,
        "--static",
        str(output_path),
    ]
    if benchmark_path is not None:
        cmd.extend(["--benchmark", str(benchmark_path)])
    if previous_workspace is not None:
        cmd.extend(["--previous-workspace", str(previous_workspace)])

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_path


def _append_unique_feedback(feedback: list[str], seen: set[str], item: str) -> None:
    normalized = item.strip()
    if not normalized or normalized in seen:
        return
    seen.add(normalized)
    feedback.append(normalized)


def generate_auto_feedback(
    *,
    iteration_dir: Path,
    benchmark: dict[str, Any] | None = None,
) -> list[str]:
    """Generate actionable auto-review feedback from benchmark analysis."""
    if benchmark is None:
        benchmark_path = iteration_dir / "benchmark.json"
        if benchmark_path.exists():
            try:
                benchmark = json.loads(benchmark_path.read_text())
            except (json.JSONDecodeError, OSError):
                benchmark = {}
        else:
            benchmark = {}

    analysis = benchmark.get("analysis", {}) if isinstance(benchmark, dict) else {}
    primary = analysis.get("configurations", {}).get("primary", "candidate")
    feedback: list[str] = []
    seen: set[str] = set()

    for item in analysis.get("assertions", []):
        expectation = str(item.get("expectation", "")).strip()
        pattern = str(item.get("pattern", "")).strip()
        if not expectation:
            continue
        if pattern == "skill_regression":
            _append_unique_feedback(
                feedback,
                seen,
                f"Fix the regression on '{expectation}'. The current skill underperforms the baseline here, so add clearer instructions or examples that make this behavior reliable.",
            )
        elif pattern == "high_variance":
            _append_unique_feedback(
                feedback,
                seen,
                f"Stabilize '{expectation}'. {primary.capitalize()} is inconsistent on this requirement, so add deterministic decision rules and tighter examples.",
            )
        elif pattern == "always_failing":
            _append_unique_feedback(
                feedback,
                seen,
                f"Address the always-failing requirement '{expectation}'. Add explicit guidance so the skill can satisfy this expectation instead of improvising.",
            )
        elif pattern == "skill_value":
            _append_unique_feedback(
                feedback,
                seen,
                f"Preserve the guidance that makes '{expectation}' a strength. Keep this behavior reliable while fixing other issues.",
            )

    for item in analysis.get("evals", []):
        eval_name = str(item.get("eval_name", item.get("eval_id", "unknown-eval"))).strip()
        pattern = str(item.get("pattern", "")).strip()
        config = str(item.get("configuration", "")).strip()
        if pattern == "high_variance" and eval_name and config == primary:
            _append_unique_feedback(
                feedback,
                seen,
                f"Make eval '{eval_name}' deterministic. The current skill is flaky on this scenario, so add explicit branching, tie-breakers, or examples for this case.",
            )

    for item in analysis.get("metrics", []):
        pattern = str(item.get("pattern", "")).strip()
        metric = str(item.get("metric", "")).strip().replace("_", " ")
        config = str(item.get("configuration", primary)).strip()
        if pattern == "time_tradeoff":
            _append_unique_feedback(
                feedback,
                seen,
                "Reduce time overhead from the new instructions. Keep any extra reasoning targeted so accuracy gains do not depend on unnecessary work.",
            )
        elif pattern == "resource_variance" and metric:
            _append_unique_feedback(
                feedback,
                seen,
                f"Reduce {metric} variance for {config}. Make tool usage and execution order more deterministic to avoid noisy behavior across runs.",
            )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feedback": feedback,
    }
    (iteration_dir / "auto_feedback.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return feedback


def load_feedback_summary(iteration_dir: Path) -> list[str]:
    """Load non-empty review feedback strings from feedback.json when present."""
    feedback_path = iteration_dir / "feedback.json"
    if not feedback_path.exists():
        return []

    try:
        data = json.loads(feedback_path.read_text())
    except (json.JSONDecodeError, OSError):
        return []

    summaries: list[str] = []
    for review in data.get("reviews", []):
        feedback = str(review.get("feedback", "")).strip()
        if feedback:
            run_id = review.get("run_id", "unknown-run")
            summaries.append(f"{run_id}: {feedback}")
    return summaries
