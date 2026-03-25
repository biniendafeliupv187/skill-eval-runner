# skill-eval-runner

Automatically evaluate and improve Claude Code skill content through iterative eval → grade → improve loops.

Given a set of eval prompts with assertions (`evals.json`) and a skill directory, this tool:
1. Runs each eval prompt against both a candidate skill and a baseline skill
2. Materializes each skill version into an isolated run workspace under `.claude/skills/`
3. Executes the eval with real `claude -p --output-format stream-json` runs
4. Grades responses against assertions (regex + LLM hybrid)
5. Aggregates benchmark artifacts and can generate a review page per iteration
6. Tracks timing, tool-call counts, and error counts for benchmark/review
7. Improves the skill content based on failures until the pass rate stabilizes
8. **Automatically writes the best content back to SKILL.md**

## Requirements

- Python 3.9+
- [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code) (`claude` command available)

## Install

```bash
cd skill-eval-runner
pip install -e .
```

## Quick Start

```bash
python3 -m skill_eval_runner \
  --eval-set /path/to/evals.json \
  --skill-path /path/to/skill/ \
  --model claude-sonnet-4-6 \
  --runs-per-eval 3 \
  --max-iterations 5 \
  --verbose \
  --results-dir ./results/
```

The best content is automatically written back to `SKILL.md` only when the best candidate is valid and meets the configured pass threshold. Use `--dry-run` to skip writeback entirely.

## Project Structure

This repo is itself a standard Claude Code skill:

```
skill-eval-runner/
├── SKILL.md                   # Skill definition (workflow + triggers)
├── references/                # Progressive disclosure docs
│   └── assertion-guide.md     # Detailed assertion writing guide
├── evals/                     # Self-dogfooding eval set
│   └── evals.json
├── examples/                  # Example eval sets for other skills
│   └── lookin-mcp-router/
│       └── evals.json
├── skill_eval_runner/         # Python CLI package
├── tests/
├── pyproject.toml
└── README.md
```

## Self-Dogfooding

This tool can optimize its own SKILL.md — demonstrating the eval-grade-improve loop works on any skill type:

```bash
python3 -m skill_eval_runner \
  --eval-set evals/evals.json \
  --skill-path . \
  --model claude-sonnet-4-6 \
  --max-iterations 5 \
  --verbose \
  --results-dir ./results/self-dogfood/
```

Since SKILL.md is at the project root, `--skill-path .` treats the project itself as the skill directory.

## evals.json Format

```json
{
  "skill_name": "my-skill",
  "evals": [
    {
      "id": 1,
      "prompt": "User's task prompt",
      "files": ["evals/files/sample.txt"],
      "should_trigger": true,
      "assertions": [
        { "id": "assertion-id", "text": "Human-readable assertion to verify" }
      ]
    }
  ]
}
```

### Writing Assertions

See `references/assertion-guide.md` for the full guide. Summary:

1. **Regex pre-grading** — fast pattern matching for Chinese-language assertions:
   - `调用了 X tool` — checks if tool X was called
   - `没有调用 X` / `没有先调用 X` — negative checks
   - `使用了 X: Y` — parameter value checks

2. **LLM fallback** — for complex or English assertions, an LLM-as-judge evaluates them.

## CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--eval-set` | required | Path to evals.json |
| `--skill-path` | required | Path to skill directory (containing SKILL.md) |
| `--model` | none | Claude model for both execution and LLM grading |
| `--max-iterations` | 10 | Maximum improvement iterations |
| `--holdout` | 0.4 | Fraction of evals held out for testing |
| `--patience` | 3 | Stop after N rounds without improvement |
| `--pass-rate-threshold` | 1.0 | Target pass rate to stop early |
| `--num-workers` | 3 | Parallel eval workers |
| `--runs-per-eval` | 1 | Repeated runs for each eval/config pair |
| `--timeout` | 180 | Timeout per Claude run (seconds) |
| `--results-dir` | none | Directory for iteration artifacts |
| `--dry-run` | false | Evaluate and improve, but do not modify `SKILL.md` |
| `--verbose` | false | Print progress to stderr |

## How It Works

### Train/Test Split

Evals are split into train (60%) and test (40%) sets. When `should_trigger` is present, the split is stratified so both sets preserve trigger / no-trigger coverage. Only train failures drive improvements; test scores select the best version, preventing overfitting.

### Stable Scoring

`should_trigger` is treated as a first-class expectation when present, so trigger misses reduce the same pass rate used for stopping and best-version selection. With `--runs-per-eval > 1`, every repeated run contributes to the aggregate score, which means a skill must pass consistently, not just once.

### Keep/Discard Pattern

Each iteration's content is only kept if its test score exceeds the previous best. If patience rounds pass without improvement, the loop reverts to the best-known version and stops. Invalid improved content is rejected before it can become the next candidate, and writeback is skipped when the best score stays below the configured threshold.

### Real Execution

Each run directory is also the Claude project root for that eval. The runner:
- installs the candidate or baseline skill into `<run-dir>/.claude/skills/<skill-name>/`
- copies any `evals[].files` into the same run directory with their relative paths preserved
- asks Claude to work inside that run directory and save user-facing files under `./outputs`
- parses `stream-json` output into tool-call markers, final response text, transcript, timing, and metrics
- records whether the skill actually triggered, then folds that into grading when `should_trigger` is specified

### Review Loop

Each iteration can produce a static review page plus benchmark metadata that the `skill-creator` viewer understands:
- `benchmark.json` now includes `metadata.runs_per_configuration` and analyst `notes`
- `analysis.json` stores the same analyst notes as a standalone artifact
- if `feedback.json` exists in the iteration workspace, its comments are summarized and fed into the next improvement prompt

### Output Structure

```
results-dir/
├── iteration-1/
│   ├── eval-1/
│   │   ├── eval_metadata.json
│   │   ├── candidate/run-1/
│   │   │   ├── outputs/final_response.txt
│   │   │   ├── transcript.md
│   │   │   ├── timing.json
│   │   │   └── grading.json
│   │   └── baseline/run-1/...
│   ├── benchmark.json
│   ├── benchmark.md
│   ├── review.html
│   └── improve_log.json
├── iteration-2/ ...
├── results.json
└── best_skill_content.md
```

## Difference from skill-creator

| | skill-creator run_loop | skill-eval-runner |
|---|---|---|
| Optimizes | `description:` field (trigger phrase) | Skill body (routing rules, parameters, guidance) |
| Eval method | Does the skill trigger or not trigger? | Runs real Claude task evals with installed candidate/baseline skills, then grades the transcript and final response |
| Grading | Claude checks if skill was invoked | Regex + LLM-as-judge checks assertions, with tool calls extracted from the real transcript |
| Dependency | Requires skill-creator installed | Independent repo, standalone |

## Examples

See `examples/lookin-mcp-router/` for a sample eval set testing an iOS debugging skill.

## License

MIT
