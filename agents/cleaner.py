from __future__ import annotations

import json
from pathlib import Path

from llm.client import LLMClient
from llm.schemas import CleaningDecision
from tools.data_tools import (
    apply_cleaning_actions,
    get_column_stats,
    inspect_dataframe,
    inspect_metadata,
    load_csv,
    propose_cleaning_actions,
    save_csv,
)


def _llm_actions(llm: LLMClient, inspection: dict, proposed: list[dict], column_stats: dict) -> tuple[list[dict], str]:
    system = (
        "You are the Data Cleaner agent (\"The Auditor\"). Inspect the dataset and decide how to make it "
        "technically sound. Reason about each column from its stats: identify missing values, wrong data "
        "types, high-cardinality/identifier columns, and choose the most appropriate fix. "
        "The proposed_supported_actions are heuristic SUGGESTIONS, not a fixed menu — you may add, drop, "
        "or change them based on what the data actually shows. Pick the imputation strategy (mean/median/mode) "
        "that fits each column's distribution. Respond through the provided Pydantic schema using only the "
        "allowed action types, and explain your reasoning in the summary."
    )
    user = json.dumps(
        {
            "inspection": inspection,
            "column_stats": column_stats,
            "proposed_supported_actions": proposed,
            "allowed_actions": ["impute", "drop_column", "convert_numeric", "convert_date", "drop_missing_target"],
        },
        default=str,
    )
    response = llm.complete_structured(system, user, CleaningDecision)
    return [action.model_dump(exclude_none=True) for action in response.actions], response.summary


def run_cleaner(data_path: str, target: str, outputs_dir: str, llm: LLMClient) -> dict:
    outputs = Path(outputs_dir)
    df = load_csv(data_path)
    metadata = inspect_metadata(df)
    inspection = inspect_dataframe(df, target)
    proposed = propose_cleaning_actions(df, target)

    # Give the agent a closer look at the columns most likely to need attention
    # (missing values or very high cardinality) so its decisions are data-driven.
    row_count = max(len(df), 1)
    notable = [
        col for col in df.columns
        if df[col].isna().any() or df[col].nunique(dropna=True) > 0.5 * row_count
    ]
    column_stats = {col: get_column_stats(df, col) for col in notable[:8]}

    try:
        actions, decision_summary = _llm_actions(llm, inspection, proposed, column_stats)
        if not isinstance(actions, list):
            raise ValueError("LLM actions must be a list")
    except Exception as exc:
        actions = proposed
        decision_summary = f"Used deterministic fallback cleaning actions because LLM selection was unavailable: {exc}"

    cleaned, applied = apply_cleaning_actions(df, actions, target)
    clean_path = outputs / "clean_data.csv"
    save_csv(cleaned, str(clean_path))

    applied_lines = [f"- `{item.action}` on `{item.column}`: {item.detail}" for item in applied] or ["- No cleaning actions were applied."]
    summary = "\n".join(
        [
            "# Data Cleaner Summary",
            "",
            f"Input dataset: `{data_path}`",
            f"Initial shape: `{tuple(inspection['shape'])}`",
            f"Output shape: `{cleaned.shape}`",
            "",
            "## Decision",
            decision_summary,
            "",
            "## Applied Actions",
            *applied_lines,
            "",
            "## Metadata",
            f"- Raw dtypes: `{metadata['dtypes']}`",
            "",
            "## Inspection",
            f"- Null counts: `{inspection['null_counts']}`",
            f"- Unique counts: `{inspection['unique_counts']}`",
        ]
    )
    summary_path = outputs / "cleaner_summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    return {
        "artifact": str(clean_path),
        "summary_path": str(summary_path),
        "inspection": inspection,
        "actions": [item.__dict__ for item in applied],
        "decision_summary": decision_summary,
        "shape": list(cleaned.shape),
    }
