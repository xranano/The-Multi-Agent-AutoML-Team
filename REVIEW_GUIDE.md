# 📋 Reviewer Guide — Multi-Agent AutoML Team

**Run it:** `python main.py --data samples/student_placement_career_success_dataset.csv --target placement_status`
(Set `OPENAI_API_KEY` in `.env` — see [.env.example](.env.example). Without a key it falls back to deterministic choices so it still runs.)

**Start here — the two deliverables:**
- 📄 [outputs/final_report.md](outputs/final_report.md) — Raw Data → Final Model Metrics summary
- 📜 [outputs/execution_log.md](outputs/execution_log.md) — the agents' decisions / "conversation"

**Architecture:** [main.py](main.py) orchestrates the sequential handoff (Cleaner → Feature Engineer → Model Trainer).

## Checklist → where to verify it

| Assignment checklist item | Code | Evidence (output) |
|---|---|---|
| ☑ Agent 1 cleans & passes to Agent 2 | [agents/cleaner.py](agents/cleaner.py) | [cleaner_summary.md](outputs/cleaner_summary.md), [clean_data.csv](outputs/clean_data.csv) — drops `student_id`, imputes 5 cols |
| ☑ Agent 2 adds ≥1 feature from logic | [agents/feature_engineer.py](agents/feature_engineer.py) | [feature_engineer_summary.md](outputs/feature_engineer_summary.md) — 6 interaction features + one-hot + **feature selection** |
| ☑ Agent 3 generates & executes code | [agents/model_trainer.py](agents/model_trainer.py), [tools/code_runner.py](tools/code_runner.py) | [generated_training_attempt_1.py](outputs/generated_training_attempt_1.py), [final_metrics.json](outputs/final_metrics.json) |
| ☑ Agent 3 reacts to results (feedback loop) | [agents/model_trainer.py](agents/model_trainer.py) (retry loop + LLM `is_good_enough` decision) | [model_trainer_summary.md](outputs/model_trainer_summary.md) — *attempt 1 detected & dropped leakage features* |

**Tools the agents use:** [tools/data_tools.py](tools/data_tools.py) (`impute_missing`, `drop_column`, `create_interaction`, `encode_categorical`, `correlation_analysis`, `select_top_features`) · LLM layer & structured schemas: [llm/client.py](llm/client.py), [llm/schemas.py](llm/schemas.py)

**Honest note:** This run accepted on attempt 1, and its metrics are inflated by residual target leakage — both documented under **Data Caveats** in [final_report.md](outputs/final_report.md). The feedback-loop *iteration* (reject → retry with new hyperparameters) is most visible in [model_trainer_summary.md](outputs/model_trainer_summary.md) / earlier multi-attempt runs.
