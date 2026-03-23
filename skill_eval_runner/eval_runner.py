"""Execute routing-decision evals against a skill using claude -p."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

from skill_eval_runner.utils import call_claude

# Default prompt template — skill-agnostic, works for any skill type
EVAL_PROMPT_TEMPLATE = """\
You have the following skill loaded that guides your behavior:

<skill>
{skill_content}
</skill>

A user sends you this request:
<request>
{eval_prompt}
</request>

Respond to the user's request in plain text — explain what you would do and include specific commands, steps, or examples. Do NOT attempt to execute any commands or use any tools. This is a text-only conversation.

If the skill involves tool calls, represent them inline as:
[TOOL_CALL] tool_name(param1: value1, param2: value2)

Be specific and concrete. Include actual command examples with placeholder paths where needed.\
"""


def run_single_eval(
    skill_content: str,
    eval_prompt: str,
    model: str | None = None,
    timeout: int = 120,
) -> str:
    """Run a single eval prompt against a skill and return the response text."""
    prompt = EVAL_PROMPT_TEMPLATE.format(
        skill_content=skill_content,
        eval_prompt=eval_prompt,
    )
    return call_claude(prompt, model=model, timeout=timeout)


def _run_single_wrapper(args: tuple) -> tuple[int, str | None, str | None]:
    """Wrapper for ProcessPoolExecutor — unpacks args tuple."""
    eval_id, skill_content, eval_prompt, model, timeout = args
    try:
        response = run_single_eval(skill_content, eval_prompt, model, timeout)
        return (eval_id, response, None)
    except Exception as e:
        return (eval_id, None, str(e))


def run_all_evals(
    skill_content: str,
    evals: list[dict[str, Any]],
    model: str | None = None,
    timeout: int = 120,
    num_workers: int = 3,
    verbose: bool = False,
) -> dict[int, str]:
    """Run all evals in parallel and return {eval_id: response_text}.

    Failed evals are logged and excluded from the result.
    """
    tasks = [
        (e["id"], skill_content, e["prompt"], model, timeout) for e in evals
    ]
    results: dict[int, str] = {}

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_run_single_wrapper, t): t[0] for t in tasks}
        for future in as_completed(futures):
            eval_id, response, error = future.result()
            if error:
                if verbose:
                    print(
                        f"  [WARN] eval-{eval_id} failed: {error}",
                        file=sys.stderr,
                    )
            else:
                results[eval_id] = response
                if verbose:
                    print(
                        f"  [OK] eval-{eval_id} completed ({len(response)} chars)",
                        file=sys.stderr,
                    )

    return results
