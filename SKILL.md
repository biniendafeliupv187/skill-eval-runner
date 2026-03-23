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
**Show the user the following format and fill it in:**

1. Write 5-8 realistic user prompts that exercise the skill's key decisions
2. For each prompt, write 2-4 assertions (read `references/assertion-guide.md` for patterns)
3. Save to `<skill-dir>/evals/evals.json` in this format:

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

```bash
python3 -m skill_eval_runner \
  --eval-set <skill-dir>/evals/evals.json \
  --skill-path <skill-dir>/ \
  --model claude-sonnet-4-6 \
  --max-iterations 5 \
  --verbose \
  --results-dir <skill-dir>/results/
```

The loop will:
- Split evals into 60% train / 40% test
- Grade responses with regex (fast) + LLM fallback
- Improve skill content based on train failures
- Stop when test pass rate reaches 100%, patience exhausted, or max iterations reached
- **Automatically write the best content back to SKILL.md if improved — no extra flags needed**

No manual intervention required between iterations.

### Step 5: Report results

After the loop finishes:

1. Show the score table (train/test per iteration)
2. Run `diff` between the original and optimized SKILL.md to show what changed
3. If test score is stuck, suggest adding more diverse evals

## CLI flags

| Flag | Default | Purpose |
|------|---------|---------|
| `--eval-set` | required | Path to `evals.json` file |
| `--skill-path` | required | Directory containing `SKILL.md` |
| `--model` | none | Model for `claude -p` calls |
| `--max-iterations` | 10 | Max improvement cycles (3-5 for quick runs) |
| `--holdout` | 0.4 | Fraction held out as test set (lower for small eval sets) |
| `--patience` | 3 | Stop after N rounds without improvement |
| `--pass-rate-threshold` | 1.0 | Target pass rate |
| `--num-workers` | 3 | Parallel eval workers |
| `--results-dir` | none | Directory for iteration artifacts |
| `--verbose` | off | Print progress |

## Reading results

```
  Iter   Train    Test
  ----   -----    ----
     1     67%     50%    <- baseline
     2     83%     75%    <- improving
     3    100%    100%    <- done
```

- **Train high, test low** — overfitting; add more diverse evals
- **Both stuck** — assertions may be contradictory or too easy
- **Score drops** — check `results/iteration-N/improve_log.json`

## Writing assertions

For detailed assertion patterns (regex-graded vs LLM-graded), read `references/assertion-guide.md`.

## How this differs from skill-creator

| | skill-eval-runner | skill-creator's `run_loop.py` |
|---|---|---|
| **What it optimizes** | Skill body (instructions, routing rules, content) | Skill description (triggering accuracy) |
| **Eval mode** | Routing decision: model *describes* what tools it would call using `[TOOL_CALL]` markers — no real execution | Trigger test: checks whether Claude decides to invoke the skill at all |
| **Standalone?** | Yes — independent Python package, no dependency on skill-creator | Part of the skill-creator plugin |

Use skill-eval-runner when the skill already triggers correctly but you want the *content* to be more accurate or complete. Use skill-creator's loop when the skill isn't triggering on the right prompts.
