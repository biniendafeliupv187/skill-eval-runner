# Assertion Writing Guide

Assertions describe what should be true about the model's response when guided by the skill. They are graded in two phases.

## Regex-graded assertions (fast, no LLM cost)

Use these Chinese-language patterns for automatic regex grading. English assertions fall through to the slower LLM grader.

| Pattern | Meaning | Example |
|---------|---------|---------|
| `调用了 X tool` | Tool X was called | `调用了 search tool` |
| `第一个 tool 调用是 X` | X was the first tool call | `第一个 tool 调用是 search` |
| `没有先调用 X` | X was not called first (but may appear later) | `没有先调用 status` |
| `没有调用 X` | X was never called | `没有调用 modify_view` |
| `使用了 X: Y` | Parameter X has value Y | `使用了 format: json` |
| `传入的是 X` | Parameter named X appears | `传入的是 query` |

## LLM-graded assertions (flexible, for reasoning)

For anything regex can't handle, write natural-language assertions. The LLM-as-judge evaluates them:

- "明确说明了 A 和 B 的区别" — model explained a distinction
- "建议用户先做 X 再做 Y" — model gave multi-step guidance
- "没有直接执行，而是询问用户确认" — model asked for confirmation
- "给出了包含 --flag 的完整命令" — response includes a specific CLI command
- "说明了为什么需要先获取 X" — model explained the reasoning

## Tips for good assertions

- **One assertion per behavior** — don't bundle multiple checks into one assertion
- **Match the skill's specificity** — if the skill says "use format: text", assert exactly that
- **Include positive and negative** — both "should do X" and "should NOT do Y"
- **At least one non-obvious assertion per eval** — something the model would likely fail without the skill
- **Avoid trivially true assertions** — assertions that pass regardless of skill content provide no signal

## Example: Tool-routing skill

```json
{
  "id": 1,
  "prompt": "帮我看下界面层级，给我一个精简树",
  "assertions": [
    { "id": "calls-get-hierarchy", "text": "调用了 get_hierarchy tool" },
    { "id": "uses-text-format", "text": "使用了 format: text" },
    { "id": "no-status-first", "text": "没有先调用 status" }
  ]
}
```

## Example: Guidance-quality skill

```json
{
  "id": 1,
  "prompt": "我想运行一轮评估，不需要优化",
  "assertions": [
    { "id": "gives-cli-command", "text": "给出了具体的 python3 -m skill_eval_runner 命令" },
    { "id": "uses-max-iterations-1", "text": "建议用 --max-iterations 1 只运行一轮" },
    { "id": "includes-required-flags", "text": "命令中包含 --eval-set 和 --skill-path 参数" }
  ]
}
```
