"""Benchmark aggregation for skill-eval-runner iteration workspaces."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CORRECTNESS_THRESHOLD = 1.0
DEFAULT_PASS_RATE_STDDEV_LIMIT = 0.0
DEFAULT_TIME_RATIO_LIMIT = 1.25
DEFAULT_TIME_ADDITIVE_LIMIT = 2.0
DEFAULT_TOKENS_RATIO_LIMIT = 1.30
DEFAULT_TOKENS_ADDITIVE_LIMIT = 500.0
DEFAULT_TOOL_CALLS_ADDITIVE_LIMIT = 2.0


def _calculate_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "stddev": 0.0, "min": 0.0, "max": 0.0}

    n = len(values)
    mean = sum(values) / n
    if n > 1:
        variance = sum((x - mean) ** 2 for x in values) / (n - 1)
        stddev = math.sqrt(variance)
    else:
        stddev = 0.0

    return {
        "mean": round(mean, 4),
        "stddev": round(stddev, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _load_iteration_results(iteration_dir: Path) -> dict[str, list[dict[str, Any]]]:
    results: dict[str, list[dict[str, Any]]] = {}
    for eval_dir in sorted(iteration_dir.glob("eval-*")):
        metadata_path = eval_dir / "eval_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            eval_id = metadata.get("eval_id", eval_dir.name)
            eval_name = metadata.get("eval_name", eval_dir.name)
            prompt = metadata.get("prompt", "")
        else:
            eval_id = eval_dir.name
            eval_name = eval_dir.name
            prompt = ""

        for config_dir in sorted(eval_dir.iterdir()):
            if not config_dir.is_dir():
                continue
            for run_dir in sorted(config_dir.glob("run-*")):
                grading_path = run_dir / "grading.json"
                if not grading_path.exists():
                    continue
                grading = json.loads(grading_path.read_text())
                timing_path = run_dir / "timing.json"
                timing = (
                    json.loads(timing_path.read_text()) if timing_path.exists() else {}
                )
                metrics_path = run_dir / "outputs" / "metrics.json"
                metrics = (
                    json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
                )
                results.setdefault(config_dir.name, []).append(
                    {
                        "eval_id": eval_id,
                        "eval_name": eval_name,
                        "prompt": prompt,
                        "run_number": int(run_dir.name.split("-")[1]),
                        "pass_rate": grading.get("summary", {}).get("pass_rate", 0.0),
                        "passed": grading.get("summary", {}).get("passed", 0),
                        "failed": grading.get("summary", {}).get("failed", 0),
                        "total": grading.get("summary", {}).get("total", 0),
                        "time_seconds": timing.get("total_duration_seconds", 0.0),
                        "tokens": timing.get("total_tokens", 0),
                        "tool_calls": metrics.get("total_tool_calls", 0),
                        "errors": metrics.get("errors_encountered", 0),
                        "expectations": grading.get("expectations", []),
                    }
                )
    return results


def _select_configuration_names(configs: list[str]) -> tuple[str, str]:
    primary_name = (
        "candidate"
        if "candidate" in configs
        else ("with_skill" if "with_skill" in configs else (configs[0] if configs else ""))
    )
    baseline_name = (
        "baseline"
        if "baseline" in configs
        else ("without_skill" if "without_skill" in configs else (configs[1] if len(configs) >= 2 else ""))
    )
    return primary_name, baseline_name


def _build_run_summary(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for config, runs in results.items():
        summary[config] = {
            "pass_rate": _calculate_stats([r["pass_rate"] for r in runs]),
            "time_seconds": _calculate_stats([r["time_seconds"] for r in runs]),
            "tokens": _calculate_stats([float(r.get("tokens", 0)) for r in runs]),
            "tool_calls": _calculate_stats(
                [float(r.get("tool_calls", 0)) for r in runs]
            ),
            "errors": _calculate_stats([float(r.get("errors", 0)) for r in runs]),
        }

    configs = list(results.keys())
    primary_name, baseline_name = _select_configuration_names(configs)
    if primary_name and baseline_name and primary_name != baseline_name:
        primary = summary.get(primary_name, {})
        baseline = summary.get(baseline_name, {})
        delta_pass = primary.get("pass_rate", {}).get("mean", 0.0) - baseline.get(
            "pass_rate", {}
        ).get("mean", 0.0)
        delta_time = primary.get("time_seconds", {}).get(
            "mean", 0.0
        ) - baseline.get("time_seconds", {}).get("mean", 0.0)
        delta_tokens = primary.get("tokens", {}).get("mean", 0.0) - baseline.get(
            "tokens", {}
        ).get("mean", 0.0)
        delta_tool_calls = primary.get("tool_calls", {}).get(
            "mean", 0.0
        ) - baseline.get("tool_calls", {}).get("mean", 0.0)
        delta_errors = primary.get("errors", {}).get("mean", 0.0) - baseline.get(
            "errors", {}
        ).get("mean", 0.0)
    else:
        delta_pass = 0.0
        delta_time = 0.0
        delta_tokens = 0.0
        delta_tool_calls = 0.0
        delta_errors = 0.0

    summary["delta"] = {
        "pass_rate": f"{delta_pass:+.2f}",
        "time_seconds": f"{delta_time:+.1f}",
        "tokens": f"{delta_tokens:+.0f}",
        "tool_calls": f"{delta_tool_calls:+.0f}",
        "errors": f"{delta_errors:+.0f}",
    }
    return summary


def _build_metadata(
    *,
    skill_name: str,
    skill_path: str,
    results: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    evals_run = sorted(
        {
            int(run["eval_id"])
            for config_runs in results.values()
            for run in config_runs
            if str(run["eval_id"]).isdigit()
        }
    )
    runs_per_configuration = max(
        (len(config_runs) for config_runs in results.values()),
        default=0,
    )
    if evals_run:
        runs_per_configuration = max(1, runs_per_configuration // len(evals_run))

    return {
        "skill_name": skill_name,
        "skill_path": skill_path,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evals_run": evals_run,
        "runs_per_configuration": runs_per_configuration,
    }


def _format_percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _analyze_assertions(
    results: dict[str, list[dict[str, Any]]],
    *,
    primary_name: str,
    baseline_name: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[bool]]] = {}
    for config, runs in results.items():
        for run in runs:
            for expectation in run.get("expectations", []):
                text = str(expectation.get("text", "")).strip()
                if not text:
                    continue
                grouped.setdefault(text, {}).setdefault(config, []).append(
                    bool(expectation.get("passed"))
                )

    analysis: list[dict[str, Any]] = []
    for text, config_results in sorted(grouped.items()):
        config_rates = {
            config: (
                sum(1 for passed in passes if passed) / len(passes) if passes else 0.0
            )
            for config, passes in config_results.items()
        }

        note = ""
        pattern = ""
        rates = list(config_rates.values())
        if rates and all(rate == 1.0 for rate in rates):
            pattern = "non_discriminating"
            note = (
                f"Assertion '{text}' passes 100% in both {primary_name} and "
                f"{baseline_name} - may not differentiate skill value."
            )
        elif rates and all(rate == 0.0 for rate in rates):
            pattern = "always_failing"
            note = (
                f"Assertion '{text}' fails 100% in both {primary_name} and "
                f"{baseline_name} - may be broken or beyond current capability."
            )
        elif (
            primary_name
            and baseline_name
            and primary_name in config_rates
            and baseline_name in config_rates
        ):
            primary_rate = config_rates[primary_name]
            baseline_rate = config_rates[baseline_name]
            if primary_rate == 1.0 and baseline_rate == 0.0:
                pattern = "skill_value"
                note = (
                    f"Assertion '{text}' passes 100% in {primary_name} and fails "
                    f"100% in {baseline_name} - {primary_name} clearly adds value here."
                )
            elif primary_rate == 0.0 and baseline_rate == 1.0:
                pattern = "skill_regression"
                note = (
                    f"Assertion '{text}' fails 100% in {primary_name} and passes "
                    f"100% in {baseline_name} - {primary_name} may be hurting this behavior."
                )

        if not pattern:
            variable_configs = [
                config for config, rate in config_rates.items() if 0.0 < rate < 1.0
            ]
            if variable_configs:
                pattern = "high_variance"
                rates_summary = ", ".join(
                    f"{config}={_format_percent(config_rates[config])}"
                    for config in sorted(config_rates)
                )
                note = (
                    f"Assertion '{text}' is highly variable across runs "
                    f"({rates_summary}) - may be flaky or prompt-sensitive."
                )

        if pattern:
            analysis.append(
                {
                    "expectation": text,
                    "pattern": pattern,
                    "config_rates": config_rates,
                    "note": note,
                }
            )

    return analysis


def _analyze_evals(results: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, str], dict[str, list[float]]] = {}
    for config, runs in results.items():
        for run in runs:
            eval_key = (run.get("eval_id"), run.get("eval_name", str(run.get("eval_id"))))
            grouped.setdefault(eval_key, {}).setdefault(config, []).append(
                float(run.get("pass_rate", 0.0))
            )

    analysis: list[dict[str, Any]] = []
    for (eval_id, eval_name), config_results in sorted(grouped.items(), key=lambda item: str(item[0][0])):
        for config, pass_rates in sorted(config_results.items()):
            stats = _calculate_stats(pass_rates)
            if len(pass_rates) > 1 and stats["stddev"] >= 0.25:
                note = (
                    f"Eval {eval_id} ({eval_name}) shows high variance for {config} "
                    f"({_format_percent(stats['mean'])} +/- {_format_percent(stats['stddev'])}) "
                    f"- may be flaky or prompt-sensitive."
                )
                analysis.append(
                    {
                        "eval_id": eval_id,
                        "eval_name": eval_name,
                        "configuration": config,
                        "pattern": "high_variance",
                        "stats": stats,
                        "note": note,
                    }
                )

    return analysis


def _analyze_metrics(
    run_summary: dict[str, Any],
    *,
    primary_name: str,
    baseline_name: str,
) -> list[dict[str, Any]]:
    analysis: list[dict[str, Any]] = []
    delta = run_summary.get("delta", {})
    pass_delta = float(delta.get("pass_rate", "+0.00"))
    time_delta = float(delta.get("time_seconds", "+0.0"))
    tokens_delta = float(delta.get("tokens", "+0"))

    if pass_delta > 0 and time_delta > 0:
        analysis.append(
            {
                "metric": "time_seconds",
                "pattern": "time_tradeoff",
                "note": (
                    f"{primary_name.capitalize()} adds {time_delta:.1f}s average execution time "
                    f"while improving pass rate by {pass_delta * 100:.0f} points."
                ),
                "delta": {
                    "pass_rate": pass_delta,
                    "time_seconds": time_delta,
                },
            }
        )
    elif pass_delta < 0 and time_delta > 0:
        analysis.append(
            {
                "metric": "time_seconds",
                "pattern": "time_regression",
                "note": (
                    f"{primary_name.capitalize()} is slower by {time_delta:.1f}s on average "
                    f"while underperforming {baseline_name} by {abs(pass_delta) * 100:.0f} points."
                ),
                "delta": {
                    "pass_rate": pass_delta,
                    "time_seconds": time_delta,
                },
            }
        )

    if pass_delta > 0 and tokens_delta > 0:
        analysis.append(
            {
                "metric": "tokens",
                "pattern": "token_tradeoff",
                "note": (
                    f"{primary_name.capitalize()} uses {tokens_delta:.0f} more tokens on average "
                    f"while improving pass rate by {pass_delta * 100:.0f} points."
                ),
                "delta": {
                    "pass_rate": pass_delta,
                    "tokens": tokens_delta,
                },
            }
        )

    for config, stats in run_summary.items():
        if config == "delta":
            continue
        for metric_name in ("time_seconds", "tokens", "tool_calls"):
            metric_stats = stats.get(metric_name, {})
            mean = float(metric_stats.get("mean", 0.0))
            stddev = float(metric_stats.get("stddev", 0.0))
            if mean <= 0 or stddev <= 0:
                continue
            if stddev / mean >= 0.3:
                label = metric_name.replace("_", " ")
                analysis.append(
                    {
                        "metric": metric_name,
                        "configuration": config,
                        "pattern": "resource_variance",
                        "note": (
                            f"{config} shows high {label} variance "
                            f"({mean:.1f} +/- {stddev:.1f}) across runs - check for outliers or flaky execution paths."
                        ),
                        "stats": metric_stats,
                    }
                )

    return analysis


def _build_analysis(
    results: dict[str, list[dict[str, Any]]],
    run_summary: dict[str, Any],
) -> dict[str, Any]:
    primary_name, baseline_name = _select_configuration_names(list(results.keys()))
    assertion_analysis = _analyze_assertions(
        results,
        primary_name=primary_name,
        baseline_name=baseline_name,
    )
    eval_analysis = _analyze_evals(results)
    metric_analysis = _analyze_metrics(
        run_summary,
        primary_name=primary_name,
        baseline_name=baseline_name,
    )
    notes = [
        *[item["note"] for item in assertion_analysis],
        *[item["note"] for item in eval_analysis],
        *[item["note"] for item in metric_analysis],
    ]
    return {
        "configurations": {
            "primary": primary_name,
            "baseline": baseline_name,
        },
        "assertions": assertion_analysis,
        "evals": eval_analysis,
        "metrics": metric_analysis,
        "notes": notes,
    }


def _budget_limit(baseline_mean: float, ratio_limit: float, additive_limit: float) -> float:
    if baseline_mean <= 0:
        return additive_limit
    return (baseline_mean * ratio_limit) + additive_limit


def _build_quality_gates(
    run_summary: dict[str, Any],
    analysis: dict[str, Any],
    *,
    correctness_threshold: float = DEFAULT_CORRECTNESS_THRESHOLD,
    pass_rate_stddev_limit: float = DEFAULT_PASS_RATE_STDDEV_LIMIT,
    time_ratio_limit: float = DEFAULT_TIME_RATIO_LIMIT,
    time_additive_limit: float = DEFAULT_TIME_ADDITIVE_LIMIT,
    tokens_ratio_limit: float = DEFAULT_TOKENS_RATIO_LIMIT,
    tokens_additive_limit: float = DEFAULT_TOKENS_ADDITIVE_LIMIT,
    tool_calls_additive_limit: float = DEFAULT_TOOL_CALLS_ADDITIVE_LIMIT,
) -> dict[str, Any]:
    configurations = analysis.get("configurations", {})
    primary_name = str(configurations.get("primary", "candidate"))
    baseline_name = str(configurations.get("baseline", "baseline"))
    primary_summary = run_summary.get(primary_name, {})
    baseline_summary = (
        run_summary.get(baseline_name, {})
        if baseline_name and baseline_name != primary_name
        else {}
    )

    primary_pass_rate = primary_summary.get("pass_rate", {})
    primary_pass_mean = float(primary_pass_rate.get("mean", 0.0))
    primary_pass_min = float(primary_pass_rate.get("min", 0.0))
    primary_pass_stddev = float(primary_pass_rate.get("stddev", 0.0))

    assertion_variance_failures = [
        item.get("expectation", "")
        for item in analysis.get("assertions", [])
        if item.get("pattern") == "high_variance"
        and 0.0 < float(item.get("config_rates", {}).get(primary_name, 0.0)) < 1.0
    ]
    eval_variance_failures = [
        f"{item.get('eval_id')}: {item.get('eval_name', item.get('eval_id'))}"
        for item in analysis.get("evals", [])
        if item.get("pattern") == "high_variance"
        and item.get("configuration") == primary_name
    ]
    resource_variance_failures = [
        str(item.get("metric", "unknown"))
        for item in analysis.get("metrics", [])
        if item.get("pattern") == "resource_variance"
        and item.get("configuration") == primary_name
    ]

    correctness_checks = {
        "pass_rate_mean": {
            "passed": primary_pass_mean >= correctness_threshold,
            "candidate": primary_pass_mean,
            "threshold": correctness_threshold,
        },
        "pass_rate_min": {
            "passed": primary_pass_min >= correctness_threshold,
            "candidate": primary_pass_min,
            "threshold": correctness_threshold,
        },
    }
    correctness_passed = all(
        check["passed"] for check in correctness_checks.values()
    )

    stability_checks = {
        "pass_rate_stddev": {
            "passed": primary_pass_stddev <= pass_rate_stddev_limit,
            "candidate": primary_pass_stddev,
            "threshold": pass_rate_stddev_limit,
        },
        "assertion_variance": {
            "passed": not assertion_variance_failures,
            "failures": assertion_variance_failures,
        },
        "eval_variance": {
            "passed": not eval_variance_failures,
            "failures": eval_variance_failures,
        },
        "resource_variance": {
            "passed": not resource_variance_failures,
            "failures": resource_variance_failures,
        },
    }
    stability_passed = all(check["passed"] for check in stability_checks.values())

    primary_time = float(primary_summary.get("time_seconds", {}).get("mean", 0.0))
    baseline_time = float(baseline_summary.get("time_seconds", {}).get("mean", 0.0))
    time_limit = _budget_limit(baseline_time, time_ratio_limit, time_additive_limit)

    primary_tokens = float(primary_summary.get("tokens", {}).get("mean", 0.0))
    baseline_tokens = float(baseline_summary.get("tokens", {}).get("mean", 0.0))
    tokens_limit = _budget_limit(
        baseline_tokens,
        tokens_ratio_limit,
        tokens_additive_limit,
    )

    primary_tool_calls = float(primary_summary.get("tool_calls", {}).get("mean", 0.0))
    baseline_tool_calls = float(
        baseline_summary.get("tool_calls", {}).get("mean", 0.0)
    )
    tool_calls_limit = baseline_tool_calls + tool_calls_additive_limit

    primary_errors = float(primary_summary.get("errors", {}).get("mean", 0.0))

    performance_checks = {
        "time_budget": {
            "passed": primary_time <= time_limit,
            "candidate": primary_time,
            "baseline": baseline_time,
            "limit": round(time_limit, 4),
        },
        "token_budget": {
            "passed": primary_tokens <= tokens_limit,
            "candidate": primary_tokens,
            "baseline": baseline_tokens,
            "limit": round(tokens_limit, 4),
        },
        "tool_call_budget": {
            "passed": primary_tool_calls <= tool_calls_limit,
            "candidate": primary_tool_calls,
            "baseline": baseline_tool_calls,
            "limit": round(tool_calls_limit, 4),
        },
        "zero_errors": {
            "passed": primary_errors == 0.0,
            "candidate": primary_errors,
        },
    }
    performance_passed = all(
        check["passed"] for check in performance_checks.values()
    )

    return {
        "thresholds": {
            "correctness_threshold": correctness_threshold,
            "pass_rate_stddev_limit": pass_rate_stddev_limit,
            "time_ratio_limit": time_ratio_limit,
            "time_additive_limit": time_additive_limit,
            "tokens_ratio_limit": tokens_ratio_limit,
            "tokens_additive_limit": tokens_additive_limit,
            "tool_calls_additive_limit": tool_calls_additive_limit,
        },
        "correctness": {
            "passed": correctness_passed,
            "checks": correctness_checks,
        },
        "stability": {
            "passed": stability_passed,
            "checks": stability_checks,
        },
        "performance": {
            "passed": performance_passed,
            "checks": performance_checks,
        },
        "overall": {
            "passed": correctness_passed and stability_passed and performance_passed,
        },
    }


def generate_benchmark_for_iteration(
    *,
    iteration_dir: Path,
    skill_name: str,
    skill_path: str,
    correctness_threshold: float = DEFAULT_CORRECTNESS_THRESHOLD,
) -> dict[str, Any]:
    """Aggregate run results and persist benchmark.json / benchmark.md."""
    results = _load_iteration_results(iteration_dir)
    run_summary = _build_run_summary(results)
    metadata = _build_metadata(
        skill_name=skill_name,
        skill_path=skill_path,
        results=results,
    )
    analysis = _build_analysis(results, run_summary)
    quality_gates = _build_quality_gates(
        run_summary,
        analysis,
        correctness_threshold=correctness_threshold,
    )
    notes = list(analysis.get("notes", []))

    runs = []
    for config, config_runs in results.items():
        for run in config_runs:
            runs.append(
                {
                    "eval_id": run["eval_id"],
                    "configuration": config,
                    "run_number": run["run_number"],
                    "result": {
                        "pass_rate": run["pass_rate"],
                        "passed": run["passed"],
                        "failed": run["failed"],
                        "total": run["total"],
                        "time_seconds": run["time_seconds"],
                        "tokens": run["tokens"],
                        "tool_calls": run["tool_calls"],
                        "errors": run["errors"],
                    },
                    "expectations": run["expectations"],
                    "notes": [],
                }
            )

    benchmark = {
        "skill_name": skill_name,
        "skill_path": skill_path,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "run_summary": run_summary,
        "analysis": analysis,
        "quality_gates": quality_gates,
        "notes": notes,
        "runs": runs,
    }

    (iteration_dir / "benchmark.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2)
    )
    (iteration_dir / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2)
    )

    lines = [f"# Benchmark for {skill_name}", ""]
    for config, stats in run_summary.items():
        if config == "delta":
            continue
        lines.append(
            f"- {config}: pass_rate={stats['pass_rate']['mean']:.2f}, "
            f"time={stats['time_seconds']['mean']:.2f}s, "
            f"tokens={stats['tokens']['mean']:.0f}, "
            f"tool_calls={stats['tool_calls']['mean']:.0f}, "
            f"errors={stats['errors']['mean']:.0f}"
        )
    lines.append("")
    lines.append(
        "- delta: "
        f"pass_rate={run_summary['delta']['pass_rate']}, "
        f"time={run_summary['delta']['time_seconds']}, "
        f"tokens={run_summary['delta']['tokens']}, "
        f"tool_calls={run_summary['delta']['tool_calls']}, "
        f"errors={run_summary['delta']['errors']}"
    )
    (iteration_dir / "benchmark.md").write_text("\n".join(lines) + "\n")

    return benchmark
