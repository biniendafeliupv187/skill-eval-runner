---
name: skill-eval-runner
description: >-
  Automatically evaluate and improve any Claude Code skill through
  eval-grade-improve loops. Use this skill when the user wants to optimize
  a skill, run evals against a skill, test whether a skill works correctly,
  write assertions to benchmark skill behavior, or auto-improve skill content.
  Trigger on: "优化skill", "改进skill", "评估skill", "skill评分",
  "eval loop", "skill optimization", "run evals", "evals.json",
  "test my skill", "improve my skill", or any request to make a skill better.
---

# skill-eval-runner

Automatically evaluate and improve skill content through iterative eval → grade → improve loops.

## Workflow

### Step 1: Determine the skill path

Identify the skill directory from the user's message. The directory must contain a `SKILL.md` file.

- If the user provides a path, verify `SKILL.md` exists there
- If the user says "this skill" or "current skill", look for `SKILL.md` in the working directory
- If unclear, ask the user for the skill path

### Step 2: Check for evals

Look for `<skill-dir>/evals/evals.json`. If it exists, go to Step 4.

### Step 3: Create evals.json (if missing)

Read the skill's `SKILL.md` to understand what it does, then generate evals.

1. Write 5-8 realistic user prompts that exercise the skill's key decisions
2. For each prompt, write 2-4 assertions (read `references/assertion-guide.md` for patterns)
3. Save to `<skill-dir>/evals/evals.json` using **exactly** the JSON format shown below — the eval runner parses the JSON structure, not comments, so the format must be valid JSON:

```json
{
  "skill_name": "my-skill",
  "evals": [
    {
      "id": 1,
      "prompt": "Realistic user message",
      "assertions": [
        { "id": "descriptive-id", "text": "What should be true about the response" }
      ]
    }
  ]
}
```

Field requirements:
- `evals[].id` — unique **integer**
- `assertions[].id` — unique **string**

### Step 4: Run the optimization loop

Before running, save a copy of the current SKILL.md so you can diff afterward:
```bash
cp <skill-dir>/SKILL.md <skill-dir>/SKILL.md.backup
```

Then run:

```bash
python3 -m skill_eval_runner \
  --eval-set <skill-dir>/evals/evals.json \
  --skill-path <skill-dir>/ \
  --model claude-sonnet-4-6 \
  --runs-per-eval 3 \
  --max-iterations 5 \
  --verbose \
  --results-dir <skill-dir>/results/
```

The loop will:
- Split evals into 60% train / 40% test, stratified by `should_trigger` when available
- Run both candidate and baseline configurations for each eval in isolated Claude workspaces
- Install each skill version under `.claude/skills/` inside the run directory
- Repeat each eval/config pair `--runs-per-eval` times when requested
- Grade responses with regex (fast) + LLM fallback
- Treat `should_trigger` as a scored expectation when it is present in an eval
- Write benchmark and review artifacts into each iteration workspace
- Capture timing, tool-call counts, and error counts for benchmark/review
- Include benchmark analyst notes and any available `feedback.json` comments in the improvement prompt
- Improve skill content based on train failures
- Stop when test pass rate reaches 100%, patience exhausted, or max iterations reached
- **Automatically write the best content back to SKILL.md only if it stays valid and meets the configured threshold**

No manual intervention required between iterations.

### Step 5: Report results

After the loop finishes:

1. Show the score table (train/test per iteration)
2. Run `diff <skill-dir>/SKILL.md.backup <skill-dir>/SKILL.md` to show what changed
3. If test score is stuck, suggest adding more diverse evals

## CLI flags

| Flag | Default | Purpose |
|------|---------|---------|
| `--eval-set` | required | Path to `evals.json` file |
| `--skill-path` | required | Directory containing `SKILL.md` |
| `--model` | none | Claude model for execution and grading |
| `--max-iterations` | 10 | Max improvement cycles (3-5 for quick runs) |
| `--holdout` | 0.4 | Fraction held out as test set (lower for small eval sets) |
| `--patience` | 3 | Stop after N rounds without improvement |
| `--pass-rate-threshold` | 1.0 | Target pass rate |
| `--num-workers` | 3 | Parallel eval workers |
| `--runs-per-eval` | 1 | Repeated runs per eval/config pair |
| `--timeout` | 180 | Timeout per Claude run |
| `--results-dir` | none | Directory for iteration artifacts |
| `--dry-run` | off | Skip writing best content back to `SKILL.md` |
| `--verbose` | off | Print progress |

## Reading results

```
  Iter   Train    Test
  ----   -----    ----
     1     67%     50%    <- baseline
     2     83%     75%    <- improving
     3    100%    100%    <- done
```

Diagnose patterns:
- **Train high, test low** — overfitting; add more diverse evals (phrasing variations, edge cases)
- **Both stuck** — assertions may be contradictory or too easy
- **Score drops** — check `results/iteration-N/improve_log.json`

## Writing assertions

**Regex-graded assertions (fast, no LLM cost):**

Negation patterns and positive tool-call patterns are auto-graded by regex — do NOT describe these as needing LLM fallback:

| Pattern | Meaning | Example |
|---------|---------|---------|
| `调用了 X` | Tool X was called | `调用了 search tool` |
| `没有先调用 X` | X was not called first | `没有先调用 status` |
| `没有调用 X` | X was never called | `没有调用 modify_view` |
| `使用了 X: Y` | Parameter X has value Y | `使用了 format: json` |

**LLM-graded assertions (flexible, for reasoning):**

Everything else — explainers, guidance quality, command presence — falls through to the LLM grader. Write natural-language assertions describing what the response should contain.

**Key rule:** If you are unsure whether an assertion will be regex- or LLM-graded, default to writing it as natural language (LLM-graded). The assertion text should describe what should be true about the response.

For additional patterns and examples, read `references/assertion-guide.md`.

## How this differs from skill-creator

| | skill-eval-runner | skill-creator's `run_loop.py` |
|---|---|---|
| **What it optimizes** | Skill body — the instructions, routing rules, and content quality inside SKILL.md | Skill description — the triggering conditions that determine when Claude invokes the skill |
| **Eval mode** | Real Claude task execution inside an isolated run directory. Tool calls are extracted from the real transcript and exposed as `[TOOL_CALL]` markers for grading. | Trigger test: verifies Claude decides to invoke the skill at the right moments. The eval itself runs the model and checks the routing decision without executing the skill's real tools |
| **Standalone** | Yes — this is an independent Python package (`skill_eval_runner`), not part of skill-creator | Part of the skill-creator plugin |

When to use which:
- Use **skill-eval-runner** when the skill already triggers correctly but the body content needs to be more accurate or complete
- Use **skill-creator's loop** when the skill isn't triggering on the right prompts at all
