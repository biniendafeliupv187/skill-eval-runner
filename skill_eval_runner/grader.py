"""Grade eval responses against assertions using regex + LLM fallback."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from skill_eval_runner.utils import call_claude

# ── Regex pre-grading helpers ────────────────────────────────────────────────

_TOOL_CALL_RE = re.compile(r"\[TOOL_CALL\]\s*(\w+)\s*\(", re.IGNORECASE)


def _extract_tool_calls(response: str) -> list[str]:
    """Extract ordered list of tool names from [TOOL_CALL] markers."""
    return _TOOL_CALL_RE.findall(response)


def _try_regex_grade(response: str, assertion_text: str) -> bool | None:
    """Try grading with regex. Returns None if uncertain (needs LLM)."""
    text = assertion_text.lower()
    response_lower = response.lower()
    tool_calls = _extract_tool_calls(response)
    tool_calls_lower = [t.lower() for t in tool_calls]

    # Pattern: "调用了 X tool" or "调用了 X"
    m = re.search(r"调用了\s*(\w+)", text)
    if m:
        target = m.group(1).lower()
        return target in response_lower

    # Pattern: "第一个.*tool.*是 X" or "第一个.*调用.*X"
    m = re.search(r"第一个.*(?:tool|调用).*(?:是|为)\s*(\w+)", text)
    if m:
        target = m.group(1).lower()
        return bool(tool_calls_lower) and tool_calls_lower[0] == target

    # Pattern: "没有.*调用 X" or "没有先调用 X"
    m = re.search(r"没有.*调用\s*(\w+)", text)
    if m:
        target = m.group(1).lower()
        # "没有先调用 X" means X should not be the first call
        if "先" in text:
            return not tool_calls_lower or tool_calls_lower[0] != target
        # "没有调用 X" means X should not appear at all
        return target not in response_lower

    # Pattern: "使用了 X: Y" — check that parameter X has value Y in the response
    m = re.search(r"使用了\s+(\w+)\s*:\s*[\"']?(\w+)[\"']?", text)
    if m:
        param, value = m.group(1).lower(), m.group(2).lower()
        return bool(re.search(rf'{param}[:\s]*["\']?{re.escape(value)}["\']?', response_lower))

    # Pattern: "传入的是 X" or "用 X" or "使用 X" — check that parameter name X appears in the response
    m = re.search(r"(?:传入的是|传入|用|使用)\s+(\w+)", text)
    if m:
        param = m.group(1).lower()
        return param in response_lower

    # Pattern: "提到了 X" 或 "包含 X" — check that string X appears in the response
    m = re.search(r"(?:提到了|包含)\s+(\S+)", text)
    if m:
        target = m.group(1).lower()
        return target in response_lower

    return None  # Can't determine — needs LLM


# ── LLM grading ─────────────────────────────────────────────────────────────

_GRADER_PROMPT = """\
You are grading a response against a set of assertions.

<response>
{response}
</response>

<eval_prompt>
{eval_prompt}
</eval_prompt>

<assertions>
{assertions_json}
</assertions>

For each assertion, determine:
- PASS: The response clearly demonstrates the assertion is true
- FAIL: The response contradicts the assertion or lacks evidence

Return ONLY valid JSON (no markdown fences, no extra text):
{{
  "expectations": [
    {{"text": "assertion text", "passed": true, "evidence": "brief quote from response"}}
  ]
}}
"""


def _llm_grade(
    response: str,
    assertions: list[dict[str, Any]],
    eval_prompt: str,
    model: str | None,
) -> list[dict[str, Any]]:
    """Grade assertions via LLM-as-judge. Retries once on failure."""
    prompt = _GRADER_PROMPT.format(
        response=response,
        eval_prompt=eval_prompt,
        assertions_json=json.dumps(assertions, ensure_ascii=False, indent=2),
    )

    last_exc: Exception | None = None
    for attempt in range(2):  # 1 retry
        try:
            raw = call_claude(prompt, model=model, timeout=180)

            # Try to extract JSON from response
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
                if m:
                    data = json.loads(m.group(1))
                else:
                    start = raw.find("{")
                    end = raw.rfind("}") + 1
                    if start >= 0 and end > start:
                        data = json.loads(raw[start:end])
                    else:
                        raise

            return data.get("expectations", [])

        except Exception as e:
            last_exc = e
            if attempt == 0:
                time.sleep(5)

    raise last_exc  # type: ignore[misc]


# ── Public API ───────────────────────────────────────────────────────────────


def grade_response(
    response: str,
    assertions: list[dict[str, Any]],
    eval_prompt: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Grade a response against assertions. Returns grading.json structure.

    Uses regex for simple assertions and falls back to LLM for complex ones.
    """
    expectations: list[dict[str, Any]] = []
    needs_llm: list[dict[str, Any]] = []

    # Phase 1: regex pre-grading
    for assertion in assertions:
        text = assertion.get("text", assertion.get("id", ""))
        result = _try_regex_grade(response, text)
        if result is not None:
            expectations.append(
                {
                    "text": text,
                    "passed": result,
                    "evidence": "regex match" if result else "regex no match",
                }
            )
        else:
            needs_llm.append(assertion)

    # Phase 2: LLM grading for remaining
    if needs_llm:
        try:
            llm_results = _llm_grade(response, needs_llm, eval_prompt, model)
            expectations.extend(llm_results)
        except Exception:
            # Conservative: mark all as failed
            for assertion in needs_llm:
                text = assertion.get("text", assertion.get("id", ""))
                expectations.append(
                    {"text": text, "passed": False, "evidence": "grading error"}
                )

    passed = sum(1 for e in expectations if e["passed"])
    total = len(expectations)

    return {
        "expectations": expectations,
        "summary": {
            "passed": passed,
            "failed": total - passed,
            "total": total,
            "pass_rate": passed / total if total > 0 else 0.0,
        },
    }
