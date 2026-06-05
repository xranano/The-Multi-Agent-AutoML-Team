from __future__ import annotations

import json
import os
from pathlib import Path

from llm.client import LLMClient
from llm.schemas import TrainingDecision
from tools.code_runner import execute_python_code
from tools.data_tools import infer_target_type, inspect_dataframe, load_csv


def _training_template(target: str, target_type: str, data_path: str, metrics_path: str) -> str:
    classifier = target_type == "classification"
    model_class = "XGBClassifier" if classifier else "XGBRegressor"
    objective = "binary:logistic" if classifier else "reg:squarederror"
    metrics_block = (
        """
metrics = {
    "task": "classification",
    "accuracy": float(accuracy_score(y_test, preds)),
    "f1_weighted": float(f1_score(y_test, preds, average="weighted")),
}
"""
        if classifier
        else """
metrics = {
    "task": "regression",
    "rmse": float(mean_squared_error(y_test, preds) ** 0.5),
    "r2": float(r2_score(y_test, preds)),
}
"""
    )
    label_block = (
        """
if y.dtype == "object":
    y, labels = pd.factorize(y.astype(str))
"""
        if classifier
        else ""
    )
    return f'''import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import {model_class}

data_path = Path(r"{data_path}")
metrics_path = Path(r"{metrics_path}")
df = pd.read_csv(data_path)
target = "{target}"
X = df.drop(columns=[target])
y = df[target]
{label_block}
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
stratify = y if "{target_type}" == "classification" and len(set(y)) > 1 and min(pd.Series(y).value_counts()) >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=stratify)
model = {model_class}(n_estimators=80, max_depth=3, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, objective="{objective}", random_state=42, eval_metric="logloss" if "{target_type}" == "classification" else "rmse")
model.fit(X_train, y_train)
preds = model.predict(X_test)
{metrics_block}
metrics["rows"] = int(len(df))
metrics["features"] = int(X.shape[1])
print(json.dumps(metrics, indent=2))
metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
'''


def _llm_code(
    llm: LLMClient,
    inspection: dict,
    target: str,
    target_type: str,
    previous: list[dict],
    data_path: str,
    metrics_path: str,
) -> str:
    try:
        import xgboost

        xgb_version = xgboost.__version__
    except Exception:
        xgb_version = "unknown"

    system = (
        "You generate safe, executable Python training code for tabular data. "
        "Use pandas, scikit-learn, and xgboost only. "
        f"Read the dataset from this exact absolute path: {data_path}. "
        f"Save the metrics JSON to this exact absolute path: {metrics_path}. "
        "Do not use open(..., 'w'); use pathlib.Path.write_text(...) when writing metrics. "
        f"The installed xgboost version is {xgb_version}. In xgboost >= 2.0, `early_stopping_rounds` and "
        "`eval_metric` are CONSTRUCTOR arguments of XGBClassifier/XGBRegressor, NOT keyword arguments to "
        ".fit(). Never pass them to .fit(); set them in the constructor and pass `eval_set` to .fit() only "
        "if you actually use early stopping. "
        "If evaluation metrics come out implausibly perfect (e.g. ~1.0 accuracy/F1/ROC-AUC), suspect TARGET "
        "LEAKAGE: identify features that are downstream consequences of the target (post-outcome columns) "
        "and drop them before retraining, rather than reporting the leaked result. "
        "If a previous attempt failed or underperformed, change the approach (hyperparameters, "
        "validation strategy, preprocessing, leakage removal) in response to the reported error/metrics. "
        "Return only Python code."
    )
    user = json.dumps(
        {
            "inspection": inspection,
            "target": target,
            "target_type": target_type,
            "data_path": data_path,
            "metrics_path": metrics_path,
            "previous_attempts": previous,
        },
        default=str,
    )
    code = llm.complete_text(system, user).strip()
    if code.startswith("```"):
        code = code.split("```", 2)[1]
        if code.startswith("python"):
            code = code[len("python") :].lstrip()
    return code


def _metrics_good(metrics: dict) -> bool:
    if metrics.get("task") == "classification":
        return float(metrics.get("accuracy", 0)) >= 0.5 or float(metrics.get("f1_weighted", 0)) >= 0.5
    return float(metrics.get("r2", -999)) > 0 or float(metrics.get("rmse", 999999)) < 999999


def _fallback_training_decision(result: dict, metrics: dict, attempt: int, max_attempts: int) -> TrainingDecision:
    if result["returncode"] != 0:
        return TrainingDecision(
            is_good_enough=False,
            reason="Training code failed during execution.",
            requested_changes=["Fix the runtime error shown in stderr."],
        )
    if not metrics:
        return TrainingDecision(
            is_good_enough=False,
            reason="Training completed without producing metrics.",
            requested_changes=["Save valid metrics JSON to ../final_metrics.json."],
        )
    if _metrics_good(metrics):
        return TrainingDecision(
            is_good_enough=True,
            reason="Metrics pass the local acceptance threshold.",
            requested_changes=[],
        )
    return TrainingDecision(
        is_good_enough=attempt >= max_attempts,
        reason="Metrics are weak, but retry budget is exhausted." if attempt >= max_attempts else "Metrics are weak and should be improved.",
        requested_changes=[] if attempt >= max_attempts else ["Tune model hyperparameters or adjust validation strategy."],
    )


def _llm_training_decision(
    llm: LLMClient,
    inspection: dict,
    target_type: str,
    result: dict,
    metrics: dict,
    attempt: int,
    max_attempts: int,
) -> tuple[TrainingDecision, str]:
    system = (
        "You are the Model Trainer Agent. After seeing execution results and metrics, "
        "decide whether this training attempt is good enough to stop or whether another "
        "attempt should be made. Respond through the provided Pydantic schema."
    )
    user = json.dumps(
        {
            "dataset_inspection": inspection,
            "target_type": target_type,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "returncode": result["returncode"],
            "stdout": result.get("stdout", "")[-4000:],
            "stderr": result.get("stderr", "")[-4000:],
            "metrics": metrics,
            "guidance": (
                "Set is_good_enough=true only if code executed successfully, metrics are present, "
                "and the result is acceptable for a small AutoML demonstration. If false, include "
                "specific requested_changes for the next code generation attempt."
            ),
        },
        default=str,
    )
    decision = llm.complete_structured(system, user, TrainingDecision)
    return decision, "llm"


def run_model_trainer(engineered_data_path: str, target: str, outputs_dir: str, llm: LLMClient) -> dict:
    outputs = Path(outputs_dir)
    df = load_csv(engineered_data_path)
    target_type = infer_target_type(df, target)
    inspection = inspect_dataframe(df, target)
    max_attempts = int(os.getenv("MAX_TRAINING_ATTEMPTS", "3"))

    data_abs = str(Path(engineered_data_path).resolve())
    metrics_abs = str((outputs / "final_metrics.json").resolve())

    attempts: list[dict] = []
    final_metrics: dict = {}
    for attempt in range(1, max_attempts + 1):
        try:
            code = _llm_code(llm, inspection, target, target_type, attempts, data_abs, metrics_abs)
        except Exception:
            code = _training_template(target, target_type, data_abs, metrics_abs)

        try:
            result = execute_python_code(code, outputs_dir, attempt)
        except Exception as exc:
            result = {
                "attempt": attempt,
                "returncode": 1,
                "stdout": "",
                "stderr": f"Generated code was rejected or failed before execution: {exc}",
                "script": str(outputs / f"generated_training_attempt_{attempt}.py"),
            }
        metrics_path = outputs / "final_metrics.json"
        metrics = {}
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                metrics = {}
        try:
            decision, decision_source = _llm_training_decision(
                llm=llm,
                inspection=inspection,
                target_type=target_type,
                result=result,
                metrics=metrics,
                attempt=attempt,
                max_attempts=max_attempts,
            )
        except Exception as exc:
            decision = _fallback_training_decision(result, metrics, attempt, max_attempts)
            decision_source = f"fallback: {exc}"

        attempt_record = {
            **result,
            "metrics": metrics,
            "decision": decision.model_dump(),
            "decision_source": decision_source,
        }
        attempts.append(attempt_record)
        final_metrics = metrics
        if decision.is_good_enough:
            break

    # Distinguish "the agent was satisfied" from "we simply ran out of retries".
    final_decision = attempts[-1]["decision"] if attempts else {}
    if final_decision.get("is_good_enough"):
        if len(attempts) < max_attempts:
            stop_reason = "Model accepted by the trainer agent before exhausting the retry budget."
        else:
            stop_reason = "Model accepted on the final allowed attempt."
    else:
        stop_reason = f"Stopped after exhausting the retry budget ({max_attempts} attempts) without acceptance."

    lines = ["# Model Trainer Summary", "", f"Target type: `{target_type}`", f"Stop reason: {stop_reason}", ""]
    for item in attempts:
        lines.extend(
            [
                f"## Attempt {item['attempt']}",
                f"- Return code: `{item['returncode']}`",
                f"- Script: `{item['script']}`",
                f"- Metrics: `{item.get('metrics', {})}`",
                f"- Decision source: `{item.get('decision_source', 'unknown')}`",
                f"- Good enough: `{item.get('decision', {}).get('is_good_enough')}`",
                f"- Decision reason: {item.get('decision', {}).get('reason', '')}",
                f"- Requested changes: `{item.get('decision', {}).get('requested_changes', [])}`",
                f"- Stdout: `{item.get('stdout', '').strip()[:1000]}`",
                f"- Stderr: `{item.get('stderr', '').strip()[:1000]}`",
                "",
            ]
        )
    summary_path = outputs / "model_trainer_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "summary_path": str(summary_path),
        "target_type": target_type,
        "attempts": attempts,
        "metrics": final_metrics,
        "metrics_path": str(outputs / "final_metrics.json"),
        "stop_reason": stop_reason,
    }
