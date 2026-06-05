from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype


@dataclass
class AppliedAction:
    action: str
    column: str
    detail: str


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def inspect_dataframe(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    numeric = df.select_dtypes(include=[np.number])
    categorical = df.select_dtypes(exclude=[np.number])
    return {
        "shape": list(df.shape),
        "target": target,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": df.isna().sum().to_dict(),
        "unique_counts": df.nunique(dropna=True).to_dict(),
        "numeric_summary": numeric.describe().round(4).to_dict() if not numeric.empty else {},
        "categorical_cardinality": categorical.nunique(dropna=True).to_dict(),
    }


def inspect_metadata(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "shape": list(df.shape),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": df.isna().sum().to_dict(),
    }


def get_column_stats(df: pd.DataFrame, col: str) -> dict[str, Any]:
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")

    series = df[col]
    stats: dict[str, Any] = {
        "column": col,
        "dtype": str(series.dtype),
        "null_count": int(series.isna().sum()),
        "unique_count": int(series.nunique(dropna=True)),
    }
    if is_numeric_dtype(series):
        stats["distribution"] = series.describe().round(4).to_dict()
    else:
        stats["top_values"] = series.astype(str).value_counts(dropna=False).head(20).to_dict()
        if stats["unique_count"] <= 50:
            stats["unique_values"] = series.dropna().astype(str).unique().tolist()
    return stats


def impute_missing(df: pd.DataFrame, col: str, strategy: str) -> pd.DataFrame:
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    if strategy not in {"mean", "median", "mode"}:
        raise ValueError("strategy must be one of: mean, median, mode")
    if strategy in {"mean", "median"} and not is_numeric_dtype(df[col]):
        raise ValueError(f"{strategy} imputation requires a numeric column")

    result = df.copy()
    if strategy == "mean":
        value = result[col].mean()
    elif strategy == "median":
        value = result[col].median()
    else:
        mode = result[col].mode(dropna=True)
        value = mode.iloc[0] if not mode.empty else "missing"
    result[col] = result[col].fillna(value)
    return result


def drop_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    return df.drop(columns=[col])


def _safe_new_column_name(expression: str) -> str:
    if "=" in expression:
        left, _ = expression.split("=", 1)
        match = re.search(r"\[['\"]([^'\"]+)['\"]\]", left)
        if match:
            return match.group(1)
        return left.strip().replace("df.", "").strip()
    return "interaction_feature"


def _safe_expression_body(expression: str) -> str:
    if "=" in expression:
        return expression.split("=", 1)[1].strip()
    return expression.strip()


def _evaluate_numeric_expression(df: pd.DataFrame, node: ast.AST) -> pd.Series | float | int:
    if isinstance(node, ast.Expression):
        return _evaluate_numeric_expression(df, node.body)
    if isinstance(node, ast.BinOp):
        left = _evaluate_numeric_expression(df, node.left)
        right = _evaluate_numeric_expression(df, node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right.replace(0, np.nan) if isinstance(right, pd.Series) else left / right
        raise ValueError("Only +, -, *, and / operations are supported")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate_numeric_expression(df, node.operand)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "df":
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            col = key.value
            if col not in df.columns:
                raise KeyError(f"Column not found: {col}")
            if not is_numeric_dtype(df[col]):
                raise ValueError(f"Column must be numeric for interaction: {col}")
            return df[col]
    raise ValueError("Expression can only use numeric constants and df['column'] references")


def create_interaction(df: pd.DataFrame, expression: str) -> pd.DataFrame:
    result = df.copy()
    new_col = _safe_new_column_name(expression)
    body = _safe_expression_body(expression)
    parsed = ast.parse(body, mode="eval")
    values = _evaluate_numeric_expression(result, parsed)
    if not isinstance(values, pd.Series):
        values = pd.Series([values] * len(result), index=result.index)
    result[new_col] = values.replace([np.inf, -np.inf], np.nan).fillna(0)
    return result


def encode_categorical(df: pd.DataFrame, col: str, method: str = "one_hot") -> pd.DataFrame:
    if col not in df.columns:
        raise KeyError(f"Column not found: {col}")
    if method not in {"one_hot", "label"}:
        raise ValueError("method must be one of: one_hot, label")

    result = df.copy()
    if method == "label":
        result[col] = pd.factorize(result[col].astype(str))[0]
        return result

    dummies = pd.get_dummies(result[col].astype(str), prefix=col, dummy_na=False)
    return pd.concat([result.drop(columns=[col]), dummies.astype(int)], axis=1)


def correlation_analysis(df: pd.DataFrame, target: str) -> dict[str, float]:
    return top_correlations(df, target, limit=max(1, len(df.columns) - 1))


def rank_feature_importance(df: pd.DataFrame, target: str, limit: int | None = None) -> dict[str, float]:
    """Rank features by predictive relevance to the target.

    Works for either task type:
    - regression / continuous target -> absolute Pearson correlation
    - classification / categorical target -> mutual information (handles non-numeric labels)
    """
    if target not in df.columns:
        return {}
    feature_cols = [c for c in df.columns if c != target]
    numeric_features = df[feature_cols].select_dtypes(include=[np.number])
    if numeric_features.empty:
        return {}

    if infer_target_type(df, target) == "regression":
        scores = numeric_features.corrwith(df[target]).abs()
    else:
        from sklearn.feature_selection import mutual_info_classif

        y = df[target]
        y_encoded = pd.factorize(y.astype(str))[0] if not is_numeric_dtype(y) else y
        importances = mutual_info_classif(numeric_features.fillna(0), y_encoded, random_state=42)
        scores = pd.Series(importances, index=numeric_features.columns)

    scores = scores.replace([np.inf, -np.inf], np.nan).dropna().sort_values(ascending=False)
    if limit is not None:
        scores = scores.head(limit)
    return scores.round(6).to_dict()


def select_top_features(df: pd.DataFrame, target: str, k: int) -> pd.DataFrame:
    if target not in df.columns:
        raise KeyError(f"Target column not found: {target}")
    if k < 1:
        raise ValueError("k must be at least 1")

    ranking = rank_feature_importance(df, target)
    selected = list(ranking.keys())[:k]
    if not selected:
        return df.copy()
    columns = selected + [target]
    return df[columns].copy()


def infer_target_type(df: pd.DataFrame, target: str) -> str:
    series = df[target]
    unique = series.nunique(dropna=True)
    if not is_numeric_dtype(series):
        return "classification"
    if unique <= max(20, int(len(series) * 0.05)):
        return "classification"
    return "regression"


def propose_cleaning_actions(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    row_count = len(df)
    for col in df.columns:
        if col == target:
            if df[col].isna().any():
                actions.append({"action": "drop_missing_target", "column": col})
            continue

        unique = df[col].nunique(dropna=True)
        null_ratio = float(df[col].isna().mean())
        if is_string_dtype(df[col]):
            numeric_candidate = pd.to_numeric(df[col], errors="coerce")
            if numeric_candidate.notna().mean() > 0.9:
                actions.append({"action": "convert_numeric", "column": col})
            else:
                date_candidate = pd.to_datetime(df[col], errors="coerce", format="mixed")
                if date_candidate.notna().mean() > 0.85:
                    actions.append({"action": "convert_date", "column": col})
                    continue

        lower_col = col.lower()
        looks_like_id = lower_col == "id" or lower_col.endswith("_id") or lower_col.endswith("id")
        if unique == row_count and row_count > 20 and (looks_like_id or not is_numeric_dtype(df[col])):
            actions.append({"action": "drop_column", "column": col, "reason": "unique identifier"})
            continue
        if null_ratio > 0.6:
            actions.append({"action": "drop_column", "column": col, "reason": "too many missing values"})
            continue
        if df[col].isna().any():
            if is_numeric_dtype(df[col]):
                actions.append({"action": "impute", "column": col, "strategy": "median"})
            else:
                actions.append({"action": "impute", "column": col, "strategy": "mode"})
    return actions


def apply_cleaning_actions(df: pd.DataFrame, actions: list[dict[str, Any]], target: str) -> tuple[pd.DataFrame, list[AppliedAction]]:
    cleaned = df.copy()
    applied: list[AppliedAction] = []
    allowed = {"impute", "drop_column", "convert_numeric", "convert_date", "drop_missing_target"}

    for action in actions:
        name = action.get("action")
        col = action.get("column")
        if name not in allowed or col not in cleaned.columns:
            continue
        if col == target and name not in {"drop_missing_target"}:
            continue

        if name == "drop_missing_target":
            before = len(cleaned)
            cleaned = cleaned.dropna(subset=[col])
            applied.append(AppliedAction(name, col, f"dropped {before - len(cleaned)} rows with missing target"))
        elif name == "drop_column":
            cleaned = drop_column(cleaned, col)
            applied.append(AppliedAction(name, col, action.get("reason", "removed")))
        elif name == "convert_numeric":
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            applied.append(AppliedAction(name, col, "converted to numeric where parseable"))
        elif name == "convert_date":
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
            applied.append(AppliedAction(name, col, "converted to datetime where parseable"))
        elif name == "impute":
            strategy = action.get("strategy", "mode")
            if strategy == "constant":
                cleaned[col] = cleaned[col].fillna(action.get("value", "missing"))
            else:
                # mean/median only make sense on numeric columns; fall back to mode otherwise.
                if strategy in {"mean", "median"} and not is_numeric_dtype(cleaned[col]):
                    strategy = "mode"
                cleaned = impute_missing(cleaned, col, strategy)
            applied.append(AppliedAction(name, col, f"filled missing values using {strategy}"))
    return cleaned, applied


def find_date_columns(df: pd.DataFrame) -> list[str]:
    date_cols: list[str] = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
        elif is_string_dtype(df[col]):
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.85:
                date_cols.append(col)
    return date_cols


def default_feature_actions(df: pd.DataFrame, target: str) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    date_cols = [col for col in find_date_columns(df) if col != target]
    for col in date_cols[:2]:
        actions.append({"action": "date_parts", "column": col})

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
    if len(numeric_cols) >= 2:
        actions.append({"action": "numeric_interaction", "columns": numeric_cols[:2], "operation": "ratio"})

    categorical_cols = [
        c for c in df.select_dtypes(exclude=[np.number, "datetime"]).columns
        if c != target and df[c].nunique(dropna=True) <= 25
    ]
    for col in categorical_cols[:5]:
        actions.append({"action": "one_hot_encode", "column": col, "max_categories": 25})
    return actions


def apply_feature_actions(df: pd.DataFrame, actions: list[dict[str, Any]], target: str) -> tuple[pd.DataFrame, list[AppliedAction]]:
    engineered = df.copy()
    applied: list[AppliedAction] = []
    allowed = {"date_parts", "numeric_interaction", "one_hot_encode"}

    for action in actions:
        name = action.get("action")
        if name not in allowed:
            continue
        if name == "date_parts":
            col = action.get("column")
            if col not in engineered.columns or col == target:
                continue
            parsed = pd.to_datetime(engineered[col], errors="coerce", format="mixed")
            if parsed.notna().mean() < 0.5:
                continue
            engineered[f"{col}_year"] = parsed.dt.year.fillna(parsed.dt.year.median())
            engineered[f"{col}_month"] = parsed.dt.month.fillna(parsed.dt.month.median())
            engineered[f"{col}_dayofweek"] = parsed.dt.dayofweek.fillna(parsed.dt.dayofweek.median())
            engineered = engineered.drop(columns=[col])
            applied.append(AppliedAction(name, col, "created year, month, and day-of-week features"))
        elif name == "numeric_interaction":
            cols = action.get("columns", [])
            if len(cols) < 2 or any(c not in engineered.columns for c in cols) or target in cols:
                continue
            a, b = cols[:2]
            if not is_numeric_dtype(engineered[a]) or not is_numeric_dtype(engineered[b]):
                continue
            op = action.get("operation", "ratio")
            new_col = f"{a}_{op}_{b}"
            symbol = "*" if op == "product" else "/"
            expression = f"df['{new_col}'] = df['{a}'] {symbol} df['{b}']"
            engineered = create_interaction(engineered, expression)
            applied.append(AppliedAction(name, new_col, f"created from {a} and {b} via create_interaction"))
        elif name == "one_hot_encode":
            col = action.get("column")
            if col not in engineered.columns or col == target:
                continue
            max_categories = int(action.get("max_categories", 25))
            if engineered[col].nunique(dropna=True) > max_categories:
                continue
            before_cols = set(engineered.columns)
            engineered = encode_categorical(engineered, col, method="one_hot")
            new_cols = [c for c in engineered.columns if c not in before_cols]
            applied.append(AppliedAction(name, col, f"one-hot encoded into {len(new_cols)} columns"))

    for col in engineered.columns:
        if col == target:
            continue
        if is_string_dtype(engineered[col]):
            engineered[col] = pd.factorize(engineered[col].astype(str))[0]
        elif pd.api.types.is_datetime64_any_dtype(engineered[col]):
            engineered[col] = engineered[col].view("int64") // 10**9
    return engineered, applied


def top_correlations(df: pd.DataFrame, target: str, limit: int = 10) -> dict[str, float]:
    numeric = df.select_dtypes(include=[np.number])
    if target not in numeric.columns:
        return {}
    corr = numeric.corr(numeric_only=True)[target].drop(labels=[target], errors="ignore").abs()
    return corr.sort_values(ascending=False).head(limit).round(4).to_dict()
