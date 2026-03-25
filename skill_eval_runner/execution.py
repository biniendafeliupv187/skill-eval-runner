"""Execution helpers for Claude-based real eval runs."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skill_eval_runner.utils import (
    _base_subprocess_env,
    _format_process_error,
    _format_timeout_error,
)

REAL_TASK_PROMPT_TEMPLATE = """\
You are running inside an isolated evaluation workspace.

Complete the user's request as you normally would.
If you create user-facing files, save them under ./outputs.
Do not write outside this workspace.
Keep the final user-facing reply concise.

Available input files:
{input_files_section}

User request:
<request>
{eval_prompt}
</request>
"""


@dataclass
class ExecutionResult:
    """Structured metadata for a single eval configuration run."""

    eval_id: int
    prompt: str
    config_name: str
    response_text: str
    run_dir: Path
    duration_seconds: float
    total_tokens: int | None = None
    triggered: bool = False
    error: str | None = None


def materialize_skill_bundle(
    source_skill_dir: Path,
    destination_skill_dir: Path,
    skill_content: str,
) -> None:
    """Copy a skill bundle and overwrite SKILL.md with candidate content."""
    if destination_skill_dir.exists():
        shutil.rmtree(destination_skill_dir)
    shutil.copytree(source_skill_dir, destination_skill_dir)
    (destination_skill_dir / "SKILL.md").write_text(skill_content)


def _copy_eval_input_files(
    *,
    skill_source_dir: Path,
    run_dir: Path,
    files: list[str] | None,
) -> list[str]:
    copied_files: list[str] = []
    for relative_path_text in files or []:
        relative_path = Path(relative_path_text)
        source_path = skill_source_dir / relative_path
        if not source_path.exists():
            raise FileNotFoundError(f"Eval input file not found: {source_path}")

        destination_path = run_dir / relative_path
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)
        copied_files.append(relative_path.as_posix())
    return copied_files


def _build_input_files_section(copied_files: list[str]) -> str:
    if not copied_files:
        return "- none"
    return "\n".join(f"- {path}" for path in copied_files)


def _format_tool_call(tool_name: str, tool_input: Any) -> str:
    if isinstance(tool_input, dict):
        rendered_args = ", ".join(
            f"{key}: {json.dumps(value, ensure_ascii=False)}"
            for key, value in sorted(tool_input.items())
        )
    elif tool_input is None:
        rendered_args = ""
    else:
        rendered_args = json.dumps(tool_input, ensure_ascii=False)
    return f"[TOOL_CALL] {tool_name}({rendered_args})"


def parse_claude_stream_output(
    *,
    stream_output: str,
    skill_name: str,
    installed_skill_dir: Path | None,
) -> dict[str, Any]:
    """Parse Claude stream-json output into tool calls, text, and trigger info."""
    tool_lines: list[str] = []
    text_parts: list[str] = []
    tool_counts: dict[str, int] = {}
    total_tokens: int | None = None
    triggered = False
    installed_skill_dir_text = str(installed_skill_dir) if installed_skill_dir else ""
    saw_stream_content = False
    assistant_messages: list[dict[str, Any]] = []
    block_states: dict[int, dict[str, Any]] = {}

    def _record_tool_use(tool_name: str, tool_input: Any) -> None:
        nonlocal triggered
        if not tool_name:
            return
        tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
        tool_lines.append(_format_tool_call(tool_name, tool_input))

        payload_text = json.dumps(tool_input, ensure_ascii=False)
        if tool_name == "Skill" and skill_name and skill_name in payload_text:
            triggered = True
        if tool_name == "Read":
            file_path = ""
            if isinstance(tool_input, dict):
                file_path = str(tool_input.get("file_path", ""))
            if skill_name and skill_name in file_path:
                triggered = True
            if installed_skill_dir_text and installed_skill_dir_text in file_path:
                triggered = True

    def _parse_tool_input(raw_json: str) -> Any:
        text = raw_json.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"_raw": text}

    def _finalize_block(state: dict[str, Any] | None) -> None:
        if not state:
            return

        block_type = state.get("type")
        if block_type == "tool_use":
            _record_tool_use(
                str(state.get("name", "")),
                _parse_tool_input("".join(state.get("input_parts", []))),
            )
        elif block_type == "text":
            text = "".join(state.get("text_parts", [])).strip()
            if text:
                text_parts.append(text)

    for raw_line in stream_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        event_type = event.get("type")
        if event_type == "assistant":
            assistant_messages.append(event.get("message", {}))
        elif event_type == "stream_event":
            stream_event = event.get("event", {})
            stream_type = stream_event.get("type")
            if stream_type == "content_block_start":
                saw_stream_content = True
                block = stream_event.get("content_block", {})
                block_type = block.get("type")
                index = int(stream_event.get("index", len(block_states)))
                block_state = {
                    "type": block_type,
                    "name": block.get("name", ""),
                    "input_parts": [],
                    "text_parts": [],
                }
                if block_type == "tool_use" and "input" in block:
                    block_state["input_parts"].append(
                        json.dumps(block.get("input", {}), ensure_ascii=False)
                    )
                if block_type == "text" and block.get("text"):
                    block_state["text_parts"].append(str(block.get("text", "")))
                block_states[index] = block_state
            elif stream_type == "content_block_delta":
                saw_stream_content = True
                index = int(stream_event.get("index", -1))
                state = block_states.get(index)
                if not state:
                    continue
                delta = stream_event.get("delta", {})
                delta_type = delta.get("type")
                if delta_type == "input_json_delta":
                    state["input_parts"].append(delta.get("partial_json", ""))
                elif delta_type == "text_delta":
                    state["text_parts"].append(delta.get("text", ""))
            elif stream_type == "content_block_stop":
                saw_stream_content = True
                index = int(stream_event.get("index", -1))
                _finalize_block(block_states.pop(index, None))
            elif stream_type == "message_stop":
                for index in sorted(list(block_states)):
                    _finalize_block(block_states.pop(index, None))
        elif event_type == "result":
            total_tokens = event.get("total_tokens")
            usage = event.get("usage")
            if total_tokens is None and isinstance(usage, dict):
                total_tokens = usage.get("total_tokens")

    if block_states:
        for index in sorted(list(block_states)):
            _finalize_block(block_states.pop(index, None))

    if not saw_stream_content:
        for message in assistant_messages:
            for content_item in message.get("content", []):
                content_type = content_item.get("type")
                if content_type == "text":
                    text = content_item.get("text", "").strip()
                    if text:
                        text_parts.append(text)
                    continue
                if content_type == "tool_use":
                    _record_tool_use(
                        content_item.get("name", ""),
                        content_item.get("input", {}),
                    )

    final_response = "\n\n".join(part for part in text_parts if part).strip()
    response_parts = list(tool_lines)
    if final_response:
        response_parts.append(final_response)
    response_text = "\n".join(response_parts).strip() or stream_output.strip()

    return {
        "final_response": final_response,
        "response_text": response_text,
        "tool_lines": tool_lines,
        "tool_counts": tool_counts,
        "total_tokens": total_tokens,
        "triggered": triggered,
    }


def _write_transcript(
    run_dir: Path,
    *,
    provider: str,
    eval_prompt: str,
    response_text: str,
    tool_lines: list[str],
    triggered: bool,
    stdout: str = "",
    stderr: str = "",
) -> None:
    transcript = (
        f"# Eval Transcript\n\n"
        f"## Provider\n\n{provider}\n\n"
        f"## Eval Prompt\n\n{eval_prompt}\n\n"
        f"## Skill Triggered\n\n{'yes' if triggered else 'no'}\n\n"
    )
    if tool_lines:
        transcript += "## Tool Calls\n\n" + "\n".join(tool_lines) + "\n\n"
    transcript += f"## Final Response\n\n{response_text}\n"
    if stdout.strip():
        transcript += f"\n## Raw Stdout\n\n```\n{stdout.strip()}\n```\n"
    if stderr.strip():
        transcript += f"\n## Stderr\n\n```\n{stderr.strip()}\n```\n"
    (run_dir / "transcript.md").write_text(transcript)


def _write_timing(
    run_dir: Path,
    *,
    duration_seconds: float,
    total_tokens: int | None = None,
) -> None:
    payload = {
        "duration_ms": int(duration_seconds * 1000),
        "total_duration_seconds": round(duration_seconds, 4),
    }
    if total_tokens is not None:
        payload["total_tokens"] = total_tokens
    (run_dir / "timing.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _write_metrics(
    run_dir: Path,
    *,
    tool_counts: dict[str, int],
    response_text: str,
    transcript_text: str,
) -> None:
    outputs_dir = run_dir / "outputs"
    files_created = [
        path.relative_to(outputs_dir).as_posix()
        for path in sorted(outputs_dir.rglob("*"))
        if path.is_file()
    ]
    payload = {
        "tool_calls": tool_counts,
        "total_tool_calls": sum(tool_counts.values()),
        "total_steps": sum(tool_counts.values()),
        "files_created": files_created,
        "errors_encountered": 0,
        "output_chars": len(response_text),
        "transcript_chars": len(transcript_text),
    }
    (outputs_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _run_claude_real_eval(
    *,
    skill_name: str,
    skill_source_dir: Path,
    skill_content: str,
    eval_item: dict[str, Any],
    run_dir: Path,
    model: str | None,
    timeout: int,
    install_skill: bool,
) -> dict[str, Any]:
    outputs_dir = run_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    installed_skill_dir: Path | None = None
    if install_skill:
        installed_skill_dir = run_dir / ".claude" / "skills" / skill_name
        installed_skill_dir.parent.mkdir(parents=True, exist_ok=True)
        materialize_skill_bundle(
            source_skill_dir=skill_source_dir,
            destination_skill_dir=installed_skill_dir,
            skill_content=skill_content,
        )

    copied_files = _copy_eval_input_files(
        skill_source_dir=skill_source_dir,
        run_dir=run_dir,
        files=eval_item.get("files"),
    )
    prompt = REAL_TASK_PROMPT_TEMPLATE.format(
        input_files_section=_build_input_files_section(copied_files),
        eval_prompt=eval_item["prompt"],
    )

    cmd = [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
    ]
    if model:
        cmd.extend(["--model", model])

    started = time.monotonic()
    try:
        result = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            env=_base_subprocess_env(),
            cwd=run_dir,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            _format_timeout_error("claude -p", timeout, exc.stdout, exc.stderr)
        ) from exc

    duration = time.monotonic() - started
    if result.returncode != 0:
        raise RuntimeError(_format_process_error("claude -p", result))

    parsed = parse_claude_stream_output(
        stream_output=result.stdout,
        skill_name=skill_name,
        installed_skill_dir=installed_skill_dir,
    )
    final_response = parsed["final_response"]
    (outputs_dir / "final_response.txt").write_text(final_response)

    transcript_text = "\n".join(parsed["tool_lines"] + ([final_response] if final_response else []))
    _write_metrics(
        run_dir,
        tool_counts=parsed["tool_counts"],
        response_text=final_response,
        transcript_text=transcript_text,
    )
    _write_timing(
        run_dir,
        duration_seconds=duration,
        total_tokens=parsed["total_tokens"],
    )
    _write_transcript(
        run_dir,
        provider="claude",
        eval_prompt=eval_item["prompt"],
        response_text=final_response,
        tool_lines=parsed["tool_lines"],
        triggered=parsed["triggered"],
        stdout=result.stdout,
        stderr=result.stderr,
    )

    return {
        "response_text": parsed["response_text"],
        "triggered": parsed["triggered"],
        "duration_seconds": duration,
        "total_tokens": parsed["total_tokens"],
    }


def run_single_config_eval(
    *,
    skill_name: str,
    skill_source_dir: Path,
    skill_content: str,
    eval_item: dict[str, Any],
    run_dir: Path,
    provider: str = "claude",
    model: str | None = None,
    timeout: int = 120,
    install_skill: bool = True,
    config_name: str = "candidate",
) -> ExecutionResult:
    """Execute one eval for a single configuration and persist run artifacts."""
    if provider != "claude":
        raise ValueError("Only the claude provider is supported")

    run_dir.mkdir(parents=True, exist_ok=True)
    result = _run_claude_real_eval(
        skill_name=skill_name,
        skill_source_dir=skill_source_dir,
        skill_content=skill_content,
        eval_item=eval_item,
        run_dir=run_dir,
        model=model,
        timeout=timeout,
        install_skill=install_skill,
    )

    return ExecutionResult(
        eval_id=eval_item["id"],
        prompt=eval_item["prompt"],
        config_name=config_name,
        response_text=result["response_text"],
        run_dir=run_dir,
        duration_seconds=result["duration_seconds"],
        total_tokens=result["total_tokens"],
        triggered=result["triggered"],
    )


def _run_single_wrapper(args: tuple[Any, ...]) -> tuple[str, int, ExecutionResult]:
    config_name, kwargs = args
    result = run_single_config_eval(config_name=config_name, **kwargs)
    return config_name, result.eval_id, result


def run_iteration_evals(
    *,
    skill_name: str,
    skill_source_dir: Path,
    candidate_content: str,
    baseline_content: str,
    evals: list[dict[str, Any]],
    iteration_dir: Path,
    provider: str = "claude",
    model: str | None = None,
    timeout: int = 120,
    num_workers: int = 3,
    runs_per_eval: int = 1,
    verbose: bool = False,
) -> dict[str, dict[int, list[ExecutionResult]]]:
    """Run candidate and baseline configurations for one iteration."""
    if provider != "claude":
        raise ValueError("Only the claude provider is supported")

    iteration_dir.mkdir(parents=True, exist_ok=True)
    for eval_item in evals:
        eval_dir = iteration_dir / f"eval-{eval_item['id']}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "eval_id": eval_item["id"],
            "eval_name": eval_item.get("name", f"eval-{eval_item['id']}"),
            "prompt": eval_item["prompt"],
            "assertions": eval_item.get("assertions", []),
            "files": eval_item.get("files", []),
        }
        (eval_dir / "eval_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2)
        )

    tasks: list[tuple[str, dict[str, Any]]] = []
    results: dict[str, dict[int, list[ExecutionResult]]] = {
        "candidate": {},
        "baseline": {},
    }
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for eval_item in evals:
            eval_dir = iteration_dir / f"eval-{eval_item['id']}"
            for run_index in range(1, runs_per_eval + 1):
                tasks.append(
                    (
                        "candidate",
                        {
                            "skill_name": skill_name,
                            "skill_source_dir": skill_source_dir,
                            "skill_content": candidate_content,
                            "eval_item": eval_item,
                            "run_dir": eval_dir / "candidate" / f"run-{run_index}",
                            "provider": provider,
                            "model": model,
                            "timeout": timeout,
                            "install_skill": True,
                        },
                    )
                )
                tasks.append(
                    (
                        "baseline",
                        {
                            "skill_name": skill_name,
                            "skill_source_dir": skill_source_dir,
                            "skill_content": baseline_content,
                            "eval_item": eval_item,
                            "run_dir": eval_dir / "baseline" / f"run-{run_index}",
                            "provider": provider,
                            "model": model,
                            "timeout": timeout,
                            "install_skill": True,
                        },
                    )
                )

        futures = [pool.submit(_run_single_wrapper, task) for task in tasks]
        for future in as_completed(futures):
            config_name, eval_id, result = future.result()
            results[config_name].setdefault(eval_id, []).append(result)
            if verbose:
                print(f"  [OK] {config_name} eval-{eval_id} completed", flush=True)

    for config_runs in results.values():
        for eval_id, run_list in config_runs.items():
            run_list.sort(key=lambda item: item.run_dir.name)
    return results
