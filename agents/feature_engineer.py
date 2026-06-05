from __future__ import annotations

import json
from pathlib import Path

from llm.client import LLMClient
from llm.schemas import FeatureDecision
from tools.data_tools import (
    AppliedAction,
    apply_feature_actions,
    default_feature_actions,
    inspect_dataframe,
    load_csv,
    rank_feature_importance,
    save_csv,
    select_top_features,
)


def _llm_actions(
    llm: LLMClient, inspection: dict, proposed: list[dict], cleaner_summary: str
) -> tuple[list[dict], int | None, str]:
    system = (
        "You are the Feature Engineer agent (\"The Architect\"). Goal: maximize information density. "
        "Use domain logic to create informative features and then perform feature selection to remove "
        "redundancy/collinearity. Supported action types: date_parts, numeric_interaction, one_hot_encode. "
        "The proposed_supported_actions are heuristic SUGGESTIONS — adapt them to the data. "
        "Include at least one feature-creation action beyond simple encoding when feasible. "
        "Set select_top_k to keep only the k most predictive features (plus the target) when the dataset "
        "has redundant or collinear columns; leave it null to keep all features. "
        "Respond through the provided Pydantic schema and explain your strategy in the summary."
    )
    user = json.dumps(
        {
            "inspection": inspection,
            "cleaner_summary": cleaner_summary[:4000],
            "proposed_supported_actions": proposed,
        },
        default=str,
    )
    response = llm.complete_structured(system, user, FeatureDecision)
    actions = [action.model_dump(exclude_none=True) for action in response.actions]
    return actions, response.select_top_k, response.summary


def run_feature_engineer(clean_data_path: str, target: str, outputs_dir: str, llm: LLMClient) -> dict:
    outputs = Path(outputs_dir)
    df = load_csv(clean_data_path)
    cleaner_summary_path = outputs / "cleaner_summary.md"
    cleaner_summary = cleaner_summary_path.read_text(encoding="utf-8") if cleaner_summary_path.exists() else ""
    inspection = inspect_dataframe(df, target)
    proposed = default_feature_actions(df, target)

    select_top_k: int | None = None
    try:
        actions, select_top_k, decision_summary = _llm_actions(llm, inspection, proposed, cleaner_summary)
        if not isinstance(actions, list):
            raise ValueError("LLM actions must be a list")
    except Exception as exc:
        actions = proposed
        decision_summary = f"Used deterministic fallback feature actions because LLM selection was unavailable: {exc}"

    engineered, applied = apply_feature_actions(df, actions, target)

    # Feature selection: keep only the k most predictive features to remove redundancy/collinearity.
    # Target-aware: correlation for regression targets, mutual information for classification targets.
    if select_top_k:
        ranking = rank_feature_importance(engineered, target, limit=engineered.shape[1])
        if ranking and 1 <= select_top_k < len(ranking):
            before = engineered.shape[1] - 1
            engineered = select_top_features(engineered, target, select_top_k)
            applied.append(
                AppliedAction(
                    "select_top_features",
                    target,
                    f"kept top {select_top_k} of {before} features by predictive importance to reduce redundancy",
                )
            )

    engineered_path = outputs / "engineered_data.csv"
    save_csv(engineered, str(engineered_path))
    correlations = rank_feature_importance(engineered, target, limit=10)

    applied_lines = [f"- `{item.action}` on `{item.column}`: {item.detail}" for item in applied] or ["- No feature actions were applied."]
    summary = "\n".join(
        [
            "# Feature Engineer Summary",
            "",
            f"Input shape: `{df.shape}`",
            f"Output shape: `{engineered.shape}`",
            "",
            "## Decision",
            decision_summary,
            "",
            "## Applied Actions",
            *applied_lines,
            "",
            "## Top Feature Importances",
            f"`{correlations}`",
        ]
    )
    summary_path = outputs / "feature_engineer_summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    return {
        "artifact": str(engineered_path),
        "summary_path": str(summary_path),
        "inspection": inspection,
        "actions": [item.__dict__ for item in applied],
        "decision_summary": decision_summary,
        "shape": list(engineered.shape),
        "correlations": correlations,
    }
