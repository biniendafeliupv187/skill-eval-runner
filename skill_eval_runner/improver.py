"""Propose improvements to SKILL.md content based on failed assertions."""
from __future__ import annotations

import json
import re
from typing import Any

from skill_eval_runner.utils import call_model

_IMPROVE_PROMPT = """\
You are improving a skill's content (the body of SKILL.md, not the description/frontmatter).
The skill's instructions are causing incorrect or suboptimal responses in some cases.

<current_skill>
{current_content}
</current_skill>

## Failed assertions (these MUST be fixed)

{failures_section}

## Passed assertions (do NOT regress on these)

{successes_section}

## Previous improvement attempts

{history_section}

## Benchmark analyst notes

{benchmark_notes_section}

## Review feedback

{review_feedback_section}

## Guidelines

- Make targeted improvements to fix the failures without breaking what already works
- Focus on making instructions clearer and more explicit
- Add examples for edge cases that caused failures
- Do NOT add overly specific rules that only match these exact prompts — generalize
- Keep the content under 500 lines
- PRESERVE the YAML frontmatter exactly as-is (the --- block with name and description)
- Explain the "why" behind routing decisions, not just the "what"
- If a parameter name is wrong, add a table or explicit example showing the correct form

Return the complete new SKILL.md content (including the original frontmatter) \
inside <new_content> tags.
"""


def _format_failures(results: list[dict[str, Any]]) -> str:
    """Format failed assertions with context for the improvement prompt."""
    sections = []
    for r in results:
        failed = [e for e in r.get("expectations", []) if not e.get("passed")]
        if not failed:
            continue
        section = f"### Eval: {r['prompt']}\n"
        for f in failed:
            section += f"- FAILED: {f['text']}\n  Evidence: {f.get('evidence', 'none')}\n"
        if r.get("response_excerpt"):
            section += f"\nModel response excerpt:\n```\n{r['response_excerpt'][:500]}\n```\n"
        sections.append(section)
    return "\n".join(sections) if sections else "None"


def _format_successes(results: list[dict[str, Any]]) -> str:
    """Format passed assertions as a reminder not to regress."""
    items = []
    for r in results:
        passed = [e for e in r.get("expectations", []) if e.get("passed")]
        for p in passed:
            items.append(f"- {p['text']} (eval: {r.get('prompt', '?')[:50]}...)")
    return "\n".join(items) if items else "None"


def _format_history(history: list[dict[str, Any]]) -> str:
    """Format previous attempts (blinded — no test scores)."""
    if not history:
        return "This is the first improvement attempt."
    sections = []
    for h in history:
        section = f"Iteration {h['iteration']}: train_score={h['train_score']:.0%}"
        if h.get("changes_summary"):
            section += f"\n  Changes: {h['changes_summary']}"
        sections.append(section)
    return "\n".join(sections)


def _format_benchmark_notes(notes: list[str] | None) -> str:
    if not notes:
        return "None"
    return "\n".join(f"- {note}" for note in notes)


def _format_review_feedback(feedback: list[str] | None) -> str:
    if not feedback:
        return "None"
    return "\n".join(f"- {item}" for item in feedback)


def improve_content(
    skill_name: str,
    current_content: str,
    train_results: list[dict[str, Any]],
    history: list[dict[str, Any]],
    benchmark_notes: list[str] | None = None,
    review_feedback: list[str] | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    """Propose an improved SKILL.md based on train failures.

    Returns the full new SKILL.md content (including frontmatter).
    """
    prompt = _IMPROVE_PROMPT.format(
        current_content=current_content,
        failures_section=_format_failures(train_results),
        successes_section=_format_successes(train_results),
        history_section=_format_history(history),
        benchmark_notes_section=_format_benchmark_notes(benchmark_notes),
        review_feedback_section=_format_review_feedback(review_feedback),
    )

    raw = call_model(
        prompt,
        provider=provider or "claude",
        model=model,
        timeout=300,
    )

    # Extract content from <new_content> tags
    m = re.search(r"<new_content>(.*?)</new_content>", raw, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Fallback: if the response contains frontmatter, use the whole thing
    if raw.strip().startswith("---"):
        return raw.strip()

    # Last resort: return as-is (caller should validate)
    return raw.strip()
