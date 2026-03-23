"""Shared utilities for skill-eval-runner."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _base_subprocess_env() -> dict[str, str]:
    """Build a clean subprocess environment for model CLIs."""
    return {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

def _format_process_error(command_name: str, result: subprocess.CompletedProcess) -> str:
    """Format a readable subprocess failure message."""
    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    details = []
    if stdout:
        details.append(f"stdout: {stdout}")
    if stderr:
        details.append(f"stderr: {stderr}")
    detail_text = "\n".join(details) if details else "no output captured"
    return f"{command_name} exited {result.returncode}\n{detail_text}"


def _format_timeout_error(
    command_name: str,
    timeout: int,
    stdout: str | bytes | None,
    stderr: str | bytes | None,
) -> str:
    """Format a readable timeout error message."""
    parts = [f"{command_name} timed out after {timeout} seconds"]
    if stdout:
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        parts.append(f"stdout: {stdout.strip()}")
    if stderr:
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        parts.append(f"stderr: {stderr.strip()}")
    return "\n".join(parts)


def _extract_codex_response(
    output_path: Path,
    stdout: str | bytes | None,
    stderr: str | bytes | None,
) -> str | None:
    """Recover the final Codex response from file output or transcript logs."""
    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path.read_text()

    text_parts: list[str] = []
    for value in (stdout, stderr):
        if not value:
            continue
        if isinstance(value, bytes):
            value = value.decode(errors="replace")
        text_parts.append(value)

    combined = "\n".join(part.strip() for part in text_parts if part.strip())
    if not combined:
        return None

    marker = "\ncodex\n"
    idx = combined.rfind(marker)
    if idx >= 0:
        return combined[idx + len(marker):].strip()
    return combined.strip()

def _call_claude(prompt: str, model: str | None = None, timeout: int = 300) -> str:
    """Run `claude -p` with the prompt on stdin and return the text response."""
    cmd = ["claude", "-p", "--output-format", "text"]
    if model:
        cmd.extend(["--model", model])

    # Remove CLAUDECODE env var to allow nesting claude -p inside a
    # Claude Code session. The guard is for interactive terminal conflicts;
    # programmatic subprocess usage is safe.
    env = _base_subprocess_env()

    result = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(_format_process_error("claude -p", result))
    return result.stdout


def _call_codex(prompt: str, model: str | None = None, timeout: int = 300) -> str:
    """Run `codex exec` non-interactively and return the final message text."""
    source_codex_home = Path(
        os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))
    ).expanduser()

    with tempfile.TemporaryDirectory(prefix="skill-eval-codex-") as tmpdir:
        isolated_codex_home = Path(tmpdir) / ".codex"
        isolated_codex_home.mkdir(parents=True, exist_ok=True)

        auth_file = source_codex_home / "auth.json"
        if auth_file.exists():
            shutil.copy2(auth_file, isolated_codex_home / "auth.json")

        # Keep the config empty so per-user MCP servers and local preferences
        # do not leak into the evaluation loop.
        (isolated_codex_home / "config.toml").write_text("")

        output_path = Path(tmpdir) / "last-message.txt"
        effective_model = model or "gpt-5.4-mini"
        cmd = [
            "codex",
            "exec",
            "-",
            "--skip-git-repo-check",
            "--color",
            "never",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--model",
            effective_model,
            "-o",
            str(output_path),
        ]
        if model is None:
            # Favor a cheaper, lower-latency default for loop smoke tests.
            cmd.extend(["-c", 'model_reasoning_effort="low"'])

        env = _base_subprocess_env()
        env["CODEX_HOME"] = str(isolated_codex_home)

        try:
            result = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            recovered = _extract_codex_response(output_path, exc.stdout, exc.stderr)
            if recovered:
                return recovered
            raise RuntimeError(
                _format_timeout_error("codex exec", timeout, exc.stdout, exc.stderr)
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(_format_process_error("codex exec", result))
        recovered = _extract_codex_response(output_path, result.stdout, result.stderr)
        if recovered:
            return recovered
        if not output_path.exists():
            raise RuntimeError(
                "codex exec completed without writing a final message\n"
                f"{_format_process_error('codex exec', result)}"
            )
        return output_path.read_text()


def call_model(
    prompt: str,
    provider: str = "claude",
    model: str | None = None,
    timeout: int = 300,
) -> str:
    """Run a prompt through the configured model provider and return text."""
    if provider == "claude":
        return _call_claude(prompt, model=model, timeout=timeout)
    if provider == "codex":
        return _call_codex(prompt, model=model, timeout=timeout)
    raise ValueError(f"Unsupported provider: {provider}")


def call_claude(prompt: str, model: str | None = None, timeout: int = 300) -> str:
    """Backward-compatible wrapper for the default Claude provider."""
    return call_model(prompt, provider="claude", model=model, timeout=timeout)


def parse_skill_md(skill_path: Path) -> tuple[str, str, str]:
    """Parse a SKILL.md file, returning (name, description, full_content).

    Handles YAML multiline indicators (>, |, >-, |-) in the description field.
    """
    content = (skill_path / "SKILL.md").read_text()
    lines = content.split("\n")

    if lines[0].strip() != "---":
        raise ValueError("SKILL.md missing frontmatter (no opening ---)")

    end_idx = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_idx = i
            break

    if end_idx is None:
        raise ValueError("SKILL.md missing frontmatter (no closing ---)")

    name = ""
    description = ""
    frontmatter_lines = lines[1:end_idx]
    i = 0
    while i < len(frontmatter_lines):
        line = frontmatter_lines[i]
        if line.startswith("name:"):
            name = line[len("name:"):].strip().strip('"').strip("'")
        elif line.startswith("description:"):
            value = line[len("description:"):].strip()
            if value in (">", "|", ">-", "|-"):
                continuation_lines: list[str] = []
                i += 1
                while i < len(frontmatter_lines) and (
                    frontmatter_lines[i].startswith("  ")
                    or frontmatter_lines[i].startswith("\t")
                ):
                    continuation_lines.append(frontmatter_lines[i].strip())
                    i += 1
                description = " ".join(continuation_lines)
                continue
            else:
                description = value.strip('"').strip("'")
        i += 1

    return name, description, content


def rebuild_skill_md(original_content: str, new_body: str) -> str:
    """Replace the body of a SKILL.md while preserving the YAML frontmatter."""
    lines = original_content.split("\n")
    end_idx = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return new_body

    frontmatter = "\n".join(lines[: end_idx + 1])
    return frontmatter + "\n\n" + new_body.strip() + "\n"
