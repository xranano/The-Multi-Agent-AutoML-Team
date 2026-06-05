from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CleaningActionRequest(BaseModel):
    action: Literal["impute", "drop_column", "convert_numeric", "convert_date", "drop_missing_target"]
    column: str
    strategy: Literal["mean", "median", "mode", "constant"] | None = None
    value: str | int | float | None = None
    reason: str | None = None


class CleaningDecision(BaseModel):
    actions: list[CleaningActionRequest] = Field(default_factory=list)
    summary: str


class FeatureActionRequest(BaseModel):
    action: Literal["date_parts", "numeric_interaction", "one_hot_encode"]
    column: str | None = None
    columns: list[str] = Field(default_factory=list)
    operation: Literal["ratio", "product"] | None = None
    max_categories: int | None = None


class FeatureDecision(BaseModel):
    actions: list[FeatureActionRequest] = Field(default_factory=list)
    select_top_k: int | None = Field(
        default=None,
        description="If set, keep only the k most predictive features (plus the target) to remove redundancy.",
    )
    summary: str


class TrainingDecision(BaseModel):
    is_good_enough: bool
    reason: str
    requested_changes: list[str] = Field(default_factory=list)
