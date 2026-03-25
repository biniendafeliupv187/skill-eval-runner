"""Grade eval responses against assertions using regex + LLM fallback."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from skill_eval_runner.utils import call_model

# ── Regex pre-grading helpers ────────────────────────────────────────────────

_TOOL_CALL_RE = re.compile(r"\[TOOL_CALL\]\s*(\w+)\s*\(", re.IGNORECASE)


def _find_matching_paren(text: str, open_paren_index: int) -> int:
    depth = 0
    quote: str | None = None
    escape = False
    for index in range(open_paren_index, len(text)):
        char = text[index]
        if quote:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == quote:
                quote = None
            continue
        if char in ('"', "'"):
            quote = char
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_top_level(text: str, delimiter: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escape = False
    paren_depth = 0
    brace_depth = 0
    bracket_depth = 0

    for char in text:
        if quote:
            current.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == quote:
                quote = None
            continue

        if char in ('"', "'"):
            quote = char
            current.append(char)
            continue

        if char == "(":
            paren_depth += 1
        elif char == ")":
            paren_depth -= 1
        elif char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
        elif char == "[":
            bracket_depth += 1
        elif char == "]":
            bracket_depth -= 1

        if (
            char == delimiter
            and paren_depth == 0
            and brace_depth == 0
            and bracket_depth == 0
        ):
            parts.append("".join(current).strip())
            current = []
            continue

        current.append(char)

    if current:
        parts.append("".join(current).strip())
    return [part for part in parts if part]


def _parse_tool_value(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    if text.startswith('"') and text.endswith('"'):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text[1:-1]
    if text.startswith("'") and text.endswith("'"):
        return text[1:-1]
    if text in {"true", "false", "null"}:
        return json.loads(text)
    if text.startswith("{") or text.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def _parse_tool_args(args_text: str) -> dict[str, Any]:
    args: dict[str, Any] = {}
    for part in _split_top_level(args_text, ","):
        if not part:
            continue
        key_value = _split_top_level(part, ":")
        if len(key_value) < 2:
            continue
        key = key_value[0].strip()
        value = ":".join(key_value[1:]).strip()
        if key:
            args[key] = _parse_tool_value(value)
    return args


def _parse_tool_calls(response: str) -> list[dict[str, Any]]:
    """Extract structured tool calls from [TOOL_CALL] markers."""
    tool_calls: list[dict[str, Any]] = []
    start = 0
    while True:
        match = _TOOL_CALL_RE.search(response, start)
        if not match:
            break
        tool_name = match.group(1)
        args_start = match.end() - 1
        args_end = _find_matching_paren(response, args_start)
        if args_end < 0:
            break
        args_text = response[args_start + 1:args_end]
        tool_calls.append(
            {
                "name": tool_name,
                "args": _parse_tool_args(args_text),
            }
        )
        start = args_end + 1
    return tool_calls


def _extract_tool_calls(response: str) -> list[str]:
    """Extract ordered list of tool names from [TOOL_CALL] markers."""
    return [call["name"] for call in _parse_tool_calls(response)]


def _normalize_tool_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip().strip('"').strip("'").lower()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True).lower()
    if value is None:
        return "null"
    return str(value).lower()


def _try_regex_grade(response: str, assertion_text: str) -> bool | None:
    """Try grading with regex. Returns None if uncertain (needs LLM)."""
    text = assertion_text.lower()
    response_lower = response.lower()
    tool_call_entries = _parse_tool_calls(response)
    tool_calls = [call["name"] for call in tool_call_entries]
    tool_calls_lower = [t.lower() for t in tool_calls]

    # Pattern: "调用了 X tool" or "调用了 X"
    m = re.search(r"调用了\s*(\w+)", text)
    if m:
        target = m.group(1).lower()
        return target in tool_calls_lower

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
        return target not in tool_calls_lower

    # Pattern: "使用了 X: Y" — check that parameter X has value Y in the response
    m = re.search(r"使用了\s+(\w+)\s*:\s*[\"']?(\w+)[\"']?", text)
    if m:
        param, value = m.group(1).lower(), m.group(2).lower()
        return any(
            param in {key.lower(): key for key in call["args"]}.keys()
            and _normalize_tool_value(
                next(
                    arg_value
                    for arg_key, arg_value in call["args"].items()
                    if arg_key.lower() == param
                )
            )
            == value
            for call in tool_call_entries
        )

    # Pattern: "传入的是 X" or "用 X" or "使用 X" — check that parameter name X appears in the response
    m = re.search(r"(?:传入的是|传入|用|使用)\s+(\w+)", text)
    if m:
        param = m.group(1).lower()
        return any(
            any(arg_key.lower() == param for arg_key in call["args"])
            for call in tool_call_entries
        )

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
    provider: str | None,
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
            raw = call_model(
                prompt,
                provider=provider or "claude",
                model=model,
                timeout=180,
            )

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
    provider: str | None = None,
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
            llm_results = _llm_grade(
                response,
                needs_llm,
                eval_prompt,
                provider,
                model,
            )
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
