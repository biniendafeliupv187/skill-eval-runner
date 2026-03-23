"""Grade eval responses against assertions using regex + LLM fallback."""
from __future__ import annotations

import json
import re
from typing import Any

from skill_eval_runner.utils import call_model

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

    # Pattern: command presence for self-dogfooding evals
    if "python3 -m skill_eval_runner" in text:
        return "python3 -m skill_eval_runner" in response_lower

    # Pattern: "建议用 --max-iterations 1" / "只运行一轮"
    if "--max-iterations 1" in text or "只运行一轮" in text:
        return "--max-iterations 1" in response_lower

    # Pattern: "命令中包含 --eval-set 参数" / "--skill-path 参数"
    m = re.search(r"命令中包含\s*(--[\w-]+)", text)
    if m:
        return m.group(1).lower() in response_lower

    # Pattern: "给出了包含 --eval-set 和 --skill-path 的完整命令"
    if "--eval-set" in text and "--skill-path" in text and "完整命令" in text:
        return (
            "python3 -m skill_eval_runner" in response_lower
            and "--eval-set" in response_lower
            and "--skill-path" in response_lower
        )

    # Pattern: "自动写回 SKILL.md"
    if "skill.md" in text and "写回" in text:
        auto_markers = ("自动", "automatically", "write back")
        return "skill.md" in response_lower and any(
            marker in response_lower for marker in auto_markers
        )

    # Pattern: "过拟合 / overfitting"
    if "过拟合" in text or "overfitting" in text:
        return "过拟合" in response or "overfitting" in response_lower

    # Pattern: "更多样化的 eval 用例 / 泛化"
    if ("更多样化" in text or "diverse" in text) and ("eval" in text or "泛化" in text):
        return (
            ("更多样化" in response or "diverse" in response_lower)
            and ("eval" in response_lower or "泛化" in response)
        )

    # Pattern: "没有建议把 holdout 降为 0"
    if "没有建议把 holdout 降为 0" in text:
        if re.search(r"(不要|别|not)\s*.*holdout.*0", response_lower):
            return True
        return not bool(re.search(r"holdout.*0", response_lower))

    # Pattern: negative assertion examples such as "没有先调用"
    if "否定模式" in text:
        return "没有先调用" in response or "没有调用" in response

    # Pattern: "regex 自动判断，不需要 LLM"
    if "regex" in text and "llm" in text:
        return (
            "regex" in response_lower
            and any(marker in response_lower for marker in ("不需要 llm", "无需 llm", "不用 llm"))
        )

    # Pattern: "创建 evals.json，需要写 prompt 和 assertions"
    if "evals.json" in text and "prompt" in text and "assertion" in text:
        return (
            "evals.json" in response_lower
            and "prompt" in response_lower
            and "assertion" in response_lower
        )

    # Pattern: "给出了 evals.json 的 JSON 格式示例或说明"
    if "evals.json" in text and "json 格式" in text:
        return (
            "evals.json" in response_lower
            and '"evals"' in response_lower
            and '"prompt"' in response_lower
            and '"assertions"' in response_lower
        )

    # Pattern: "真实用户会说的话"
    if "真实用户" in text:
        return "真实用户" in response or "realistic" in response_lower

    # Pattern: "路径与用户提供的路径一致（skill-path 和 eval-set）"
    if "路径与用户提供的路径一致" in text:
        return bool(
            re.search(r"--skill-path\s+/Users/test/my-skill/?\b", response)
            and re.search(
                r"--eval-set\s+/Users/test/my-skill/evals/evals\.json\b",
                response,
            )
        )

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
    provider: str,
    model: str | None,
) -> list[dict[str, Any]]:
    """Grade assertions via LLM-as-judge."""
    prompt = _GRADER_PROMPT.format(
        response=response,
        eval_prompt=eval_prompt,
        assertions_json=json.dumps(assertions, ensure_ascii=False, indent=2),
    )
    raw = call_model(prompt, provider=provider, model=model, timeout=120)

    # Try to extract JSON from response
    try:
        # Try direct parse first
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try extracting JSON from markdown code block
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if m:
            data = json.loads(m.group(1))
        else:
            # Last resort: find first { to last }
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(raw[start:end])
            else:
                raise

    return data.get("expectations", [])


# ── Public API ───────────────────────────────────────────────────────────────


def grade_response(
    response: str,
    assertions: list[dict[str, Any]],
    eval_prompt: str,
    provider: str = "claude",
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
