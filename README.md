# Multi-Agent AutoML Team

> 📋 **Reviewing this submission?** See the [Reviewer Guide](REVIEW_GUIDE.md) — it maps each assignment checklist item to the exact file to check.

Sequential three-agent AutoML demo:

```bash
python main.py --data samples/sample_classification.csv --target target
```

Environment variables:

- `OPENAI_API_KEY`: enables OpenAI-powered agent decisions and training-code generation.
- `OPENAI_MODEL`: optional, defaults to `gpt-5-mini`.
- `MAX_TRAINING_ATTEMPTS`: optional, defaults to `3`.

You can copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

Generated artifacts are written to `outputs/`, including cleaned data, engineered data, training attempts, metrics, an execution log, and the final report.

If `OPENAI_API_KEY` is not set, the project uses deterministic fallback choices so the local pipeline can still run for demonstration and testing.

## Design notes

**Agent / tool pattern.** Agents 1 and 2 use a *plan-then-execute* pattern rather than an
open-ended tool-calling loop: the LLM inspects the data (`inspect_metadata`, `get_column_stats`,
the inspection summary) and returns a structured plan, which is then executed by the named tools
(`impute_missing`, `drop_column`, `create_interaction`, `encode_categorical`,
`correlation_analysis`, `select_top_features`). This keeps every action validated and reproducible
while leaving the *decisions* (which columns, which imputation strategy, which features to keep) to
the model. The heuristic `proposed_supported_actions` are passed to the LLM as suggestions, not a
fixed menu. Agent 3 (the Model Trainer) has full creative control: it writes the training Python
itself and reacts to execution results in a feedback loop.

**Feature selection.** The Feature Engineer can set `select_top_k` to drop redundant/collinear
columns, keeping only the k most predictive features (plus the target) via `select_top_features`.

**Code execution safety.** `tools/code_runner.py` runs LLM-generated training code in a subprocess
with a lightweight regex blocklist (`validate_code`). This is a best-effort guard, **not** a real
sandbox — the code runs with normal user/filesystem access. Only run against models you trust.
