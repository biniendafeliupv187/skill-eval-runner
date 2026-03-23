# skill-eval-runner

Automatically evaluate and improve Claude Code skill content through iterative eval → grade → improve loops.

Given a set of eval prompts with assertions (`evals.json`) and a skill directory, this tool:
1. Runs each eval prompt against the skill using the configured model provider
2. Grades responses against assertions (regex + LLM hybrid)
3. Improves the skill content based on failures
4. Repeats until pass rate reaches threshold or no further improvement
5. **Automatically writes the best content back to SKILL.md**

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
  --provider claude \
  --model claude-sonnet-4-6 \
  --max-iterations 5 \
  --verbose \
  --results-dir ./results/
```

The best content is automatically written back to `SKILL.md` when the loop finishes and an improvement was found. No separate flag needed.

`--provider` currently supports:
- `claude` — Anthropic CLI via `claude -p`
- `codex` — OpenAI Codex CLI via `codex exec`

Recommended Codex smoke-test command:

```bash
python3 -m skill_eval_runner \
  --eval-set /path/to/evals.json \
  --skill-path /path/to/skill/ \
  --provider codex \
  --max-iterations 1 \
  --holdout 0 \
  --num-workers 1 \
  --timeout 120 \
  --verbose
```

If you omit `--model`, the Codex provider defaults to a lighter `gpt-5.4-mini` configuration tuned for loop stability.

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
  --provider claude \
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
| `--provider` | `claude` | Model provider (`claude`, `codex`) |
| `--model` | none | Model name for the selected provider |
| `--max-iterations` | 10 | Maximum improvement iterations |
| `--holdout` | 0.4 | Fraction of evals held out for testing |
| `--patience` | 3 | Stop after N rounds without improvement |
| `--pass-rate-threshold` | 1.0 | Target pass rate to stop early |
| `--num-workers` | 3 | Parallel eval workers |
| `--timeout` | 120 | Timeout per provider call (seconds) |
| `--results-dir` | none | Directory for iteration artifacts |
| `--verbose` | false | Print progress to stderr |

## How It Works

### Train/Test Split

Evals are split into train (60%) and test (40%) sets. Only train failures drive improvements; test scores select the best version, preventing overfitting.

### Keep/Discard Pattern

Each iteration's content is only kept if its test score exceeds the previous best. If patience rounds pass without improvement, the loop reverts to the best-known version and stops.

### Output Structure

```
results-dir/
├── iteration-1/
│   ├── skill_content.md          # Skill content used
│   ├── responses/eval-1.txt      # Raw model responses
│   ├── gradings/eval-1.json      # Assertion grading results
│   └── improve_log.json          # Improvement context
├── iteration-2/ ...
├── results.json                  # Final summary
└── best_skill_content.md         # Best version found
```

## Difference from skill-creator

| | skill-creator run_loop | skill-eval-runner |
|---|---|---|
| Optimizes | `description:` field (trigger phrase) | Skill body (routing rules, parameters, guidance) |
| Eval method | Does the skill trigger or not trigger? | Are the responses correct? (assertions) |
| Grading | Claude checks if skill was invoked | Regex + LLM-as-judge checks assertions |
| Dependency | Requires skill-creator installed | Independent repo, standalone |

## Examples

See `examples/lookin-mcp-router/` for a sample eval set testing an iOS debugging skill.

## License

MIT
