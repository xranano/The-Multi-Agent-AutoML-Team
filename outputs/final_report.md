# Multi-Agent AutoML Final Report

## Dataset Overview
- Source CSV: `samples/student_placement_career_success_dataset.csv`
- Target column: `placement_status`
- Raw shape: `(25000, 44)`
- Clean shape: `(25000, 43)`
- Engineered shape: `(25000, 31)`

## Data Cleaner Actions
- `drop_column` on `student_id`: High-cardinality unique identifier (25000 unique). Not predictive; will leak identity and harm modeling/generalization.
- `impute` on `GitHub_repos`: filled missing values using median
- `impute` on `mock_interview_score`: filled missing values using median
- `impute` on `sleep_hours`: filled missing values using median
- `impute` on `company_type`: filled missing values using mode
- `impute` on `work_mode`: filled missing values using mode

## Feature Engineer Strategy
- `numeric_interaction` on `DSA_problems_solved_ratio_study_hours_daily`: created from DSA_problems_solved and study_hours_daily via create_interaction
- `numeric_interaction` on `GitHub_repos_product_development_projects_count`: created from GitHub_repos and development_projects_count via create_interaction
- `numeric_interaction` on `aptitude_score_product_mock_interview_score`: created from aptitude_score and mock_interview_score via create_interaction
- `numeric_interaction` on `cgpa_ratio_college_tier`: created from cgpa and college_tier via create_interaction
- `numeric_interaction` on `resume_score_product_communication_skills`: created from resume_score and communication_skills via create_interaction
- `numeric_interaction` on `AI_tool_usage_frequency_ratio_prompt_engineering_skill`: created from AI_tool_usage_frequency and prompt_engineering_skill via create_interaction
- `one_hot_encode` on `gender`: one-hot encoded into 3 columns
- `one_hot_encode` on `state`: one-hot encoded into 8 columns
- `one_hot_encode` on `branch`: one-hot encoded into 6 columns
- `one_hot_encode` on `degree`: one-hot encoded into 3 columns
- `one_hot_encode` on `primary_language`: one-hot encoded into 6 columns
- `one_hot_encode` on `company_type`: one-hot encoded into 4 columns
- `one_hot_encode` on `work_mode`: one-hot encoded into 3 columns
- `select_top_features` on `placement_status`: kept top 30 of 74 features by predictive importance to reduce redundancy

## Model Trainer Attempts
- Attempt 1: return code `0`, metrics `{'accuracy': 0.9956, 'f1': 0.997766043866775, 'roc_auc': 0.9992872183696877, 'n_features': 26, 'dropped_features': ['GitHub_repos_product_development_projects_count', 'joining_delay_months', 'offer_count', 'salary_lpa'], 'label_classes': ['Not Placed', 'Placed']}`, good enough `True`, reason `Code executed successfully, metrics are present, and performance is excellent for a small AutoML demonstration (accuracy 0.9956, F1 0.9978, ROC AUC 0.9993). No runtime errors and sensible features were dropped. This result is acceptable to stop further automated attempts.`

## Outcome
- Model accepted by the trainer agent before exhausting the retry budget.

## Data Caveats
- Target distribution: `{'Placed': 24596, 'Not Placed': 404}`
- **Class imbalance:** the majority class is 98.4% of rows. Headline accuracy/ROC-AUC can look strong while minority-class recall stays weak, so interpret per-class precision/recall (not just the aggregate metrics) with care.
- **Residual target leakage:** the Model Trainer detected and dropped the most obvious post-outcome features (`offer_count`, `salary_lpa`, `joining_delay_months`), but several other post-placement fields remained in the selected set (`interview_rounds_cleared`, `company_type`, `work_mode`, `layoffs_risk_score`). These are only known *after* placement, so the near-perfect final metrics (accuracy 0.9956, ROC-AUC 0.9993) are still inflated by leakage. A genuinely leakage-free model on this dataset lands closer to ~0.85–0.92 ROC-AUC. The trainer accepted on its first attempt, so the reject→retry feedback loop is not exercised in this particular run (see earlier runs / `model_trainer_summary.md` for the multi-attempt behavior).

## Final Metrics
```json
{
  "accuracy": 0.9956,
  "f1": 0.997766043866775,
  "roc_auc": 0.9992872183696877,
  "n_features": 26,
  "dropped_features": [
    "GitHub_repos_product_development_projects_count",
    "joining_delay_months",
    "offer_count",
    "salary_lpa"
  ],
  "label_classes": [
    "Not Placed",
    "Placed"
  ]
}
```

## Artifact List
- `outputs/clean_data.csv`
- `outputs/cleaner_summary.md`
- `outputs/engineered_data.csv`
- `outputs/feature_engineer_summary.md`
- `outputs/model_trainer_summary.md`
- `outputs/final_metrics.json`
- `outputs/execution_log.md`
- `outputs/final_report.md`
- `outputs/generated_training_attempt_1.py`