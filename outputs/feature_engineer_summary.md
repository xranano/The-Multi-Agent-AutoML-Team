# Feature Engineer Summary

Input shape: `(25000, 43)`
Output shape: `(25000, 31)`

## Decision
Strategy and rationale:

1) Create high-signal engineered numerics that capture efficiency and interactions rather than repeating raw counts/scores.
   - DSA_problems_solved / study_hours_daily: problems solved per study hour (learning/efficiency metric).
   - GitHub_repos * development_projects_count: combined open-source/work footprint (volume × projects).
   - aptitude_score * mock_interview_score and resume_score * communication_skills: capture multiplicative synergy between test performance, interview readiness and resume/soft-skill strength.
   - cgpa / college_tier: normalizes academic performance by college tier to highlight over-/under-performance relative to institutional reputation.
   - AI_tool_usage_frequency / prompt_engineering_skill: measures whether tool usage matches prompt skill (overreliance vs. skillful use).

   These interactions are chosen because placement is driven by both absolute skill and how skills combine (technical ability × communication, applied experience × visible footprint, efficiency of practice).

2) One-hot encode categorical predictors with low-to-moderate cardinality to allow models to learn category-specific effects while limiting dimensionality (gender, state, branch, degree, primary_language, company_type, work_mode). max_categories=10 preserves all categories here while guarding against explosion.

3) Feature selection: set select_top_k = 30 to remove redundancy/collinearity introduced by many overlapping numeric scores (resume_score, aptitude_score, mock_interview_score, communication_skills, multiple project/experience counts, etc.). Keeping the top 30 predictive features (plus the target) balances model compactness and interpretability for downstream classifiers; this threshold is conservative for a 25k-row dataset and reduces risk of multicollinearity while retaining diverse signals (academic, technical, soft skills, socio-economic and behavioral features).

Notes / implementation guidance:
- After creating ratio features, clip/divide-by-zero protect (e.g., when study_hours_daily == 0) and consider log-transform for heavy-tailed products.
- select_top_k should be applied using a predictive metric (e.g., mutual information / tree-based feature importance / regularized logistic) computed on the training split to avoid leakage.
- The engineered features are complementary to existing raw features; final selection step will drop redundant ones automatically.

This plan produces targeted, domain-driven features and then reduces redundancy so downstream models get compact, informative inputs for predicting placement_status.

## Applied Actions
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

## Top Feature Importances
`{'offer_count': 0.084372, 'salary_lpa': 0.082712, 'interview_rounds_cleared': 0.050173, 'joining_delay_months': 0.029386, 'company_type_MNC': 0.02247, 'work_mode_Remote': 0.020475, 'layoffs_risk_score': 0.011859, 'internships_completed': 0.011358, 'cgpa': 0.010443, 'cgpa_ratio_college_tier': 0.008336}`