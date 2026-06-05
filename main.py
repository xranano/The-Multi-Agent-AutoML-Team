from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from agents.cleaner import run_cleaner
from agents.feature_engineer import run_feature_engineer
from agents.model_trainer import run_model_trainer
from llm.client import LLMClient
from tools.data_tools import load_csv


def ensure_outputs(path: str = "outputs") -> Path:
    outputs = Path(path)
    outputs.mkdir(parents=True, exist_ok=True)
    runtime = outputs / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    for stale in [
        *outputs.glob("generated_training_attempt_*.py"),
        outputs / "final_metrics.json",
        *runtime.glob("generated_training_attempt_*.py"),
    ]:
        if stale.exists():
            stale.unlink()
    return outputs


def write_execution_log(outputs: Path, cleaner: dict, feature_engineer: dict, trainer: dict) -> None:
    lines = [
        "# Execution Log",
        "",
        "## Data Cleaner Agent",
        f"- Inspected shape: `{tuple(cleaner['inspection']['shape'])}`",
        f"- Decision: {cleaner['decision_summary']}",
        f"- Actions: `{cleaner['actions']}`",
        f"- Handoff artifact: `{cleaner['artifact']}`",
        "",
        "## Feature Engineer Agent",
        f"- Inspected shape: `{tuple(feature_engineer['inspection']['shape'])}`",
        f"- Decision: {feature_engineer['decision_summary']}",
        f"- Actions: `{feature_engineer['actions']}`",
        f"- Top feature importances: `{feature_engineer['correlations']}`",
        f"- Handoff artifact: `{feature_engineer['artifact']}`",
        "",
        "## Model Trainer Agent",
        f"- Target type: `{trainer['target_type']}`",
        f"- Stop reason: {trainer.get('stop_reason', 'n/a')}",
    ]
    for attempt in trainer["attempts"]:
        lines.append(
            f"- Attempt {attempt['attempt']}: return code `{attempt['returncode']}`, "
            f"metrics `{attempt.get('metrics', {})}`, "
            f"good enough `{attempt.get('decision', {}).get('is_good_enough')}`, "
            f"reason `{attempt.get('decision', {}).get('reason', '')}`"
        )
    (outputs / "execution_log.md").write_text("\n".join(lines), encoding="utf-8")


def build_data_caveats(target: str, feature_engineer: dict, trainer: dict) -> list[str]:
    """Report the target distribution and flag class imbalance for classification tasks."""
    lines: list[str] = []
    try:
        engineered = load_csv(feature_engineer["artifact"])
        if target not in engineered.columns:
            return lines
        counts = engineered[target].value_counts(dropna=False)
        total = int(counts.sum())
        lines.append(f"- Target distribution: `{ {str(k): int(v) for k, v in counts.items()} }`")
        if trainer.get("target_type") == "classification" and total:
            majority = counts.max() / total
            if majority >= 0.8:
                lines.append(
                    f"- **Class imbalance:** the majority class is {majority:.1%} of rows. "
                    "Headline accuracy/ROC-AUC can look strong while minority-class recall stays weak, "
                    "so interpret per-class precision/recall (not just the aggregate metrics) with care."
                )
    except Exception:
        return lines
    return lines


def write_final_report(data_path: str, target: str, outputs: Path, cleaner: dict, feature_engineer: dict, trainer: dict) -> None:
    artifacts = [
        "clean_data.csv",
        "cleaner_summary.md",
        "engineered_data.csv",
        "feature_engineer_summary.md",
        "model_trainer_summary.md",
        "final_metrics.json",
        "execution_log.md",
        "final_report.md",
    ]
    generated_scripts = sorted(outputs.glob("generated_training_attempt_*.py"))
    artifact_lines = [f"- `{outputs / name}`" for name in artifacts if (outputs / name).exists()]
    artifact_lines.extend(f"- `{path}`" for path in generated_scripts)
    metrics = trainer.get("metrics", {})

    report = "\n".join(
        [
            "# Multi-Agent AutoML Final Report",
            "",
            "## Dataset Overview",
            f"- Source CSV: `{data_path}`",
            f"- Target column: `{target}`",
            f"- Raw shape: `{tuple(cleaner['inspection']['shape'])}`",
            f"- Clean shape: `{tuple(cleaner['shape'])}`",
            f"- Engineered shape: `{tuple(feature_engineer['shape'])}`",
            "",
            "## Data Cleaner Actions",
            *(f"- `{a['action']}` on `{a['column']}`: {a['detail']}" for a in cleaner["actions"]),
            "",
            "## Feature Engineer Strategy",
            *(f"- `{a['action']}` on `{a['column']}`: {a['detail']}" for a in feature_engineer["actions"]),
            "",
            "## Model Trainer Attempts",
            *(
                f"- Attempt {a['attempt']}: return code `{a['returncode']}`, metrics `{a.get('metrics', {})}`, "
                f"good enough `{a.get('decision', {}).get('is_good_enough')}`, "
                f"reason `{a.get('decision', {}).get('reason', '')}`"
                for a in trainer["attempts"]
            ),
            "",
            "## Outcome",
            f"- {trainer.get('stop_reason', 'n/a')}",
            "",
            "## Data Caveats",
            *(build_data_caveats(target, feature_engineer, trainer) or ["- None flagged."]),
            "",
            "## Final Metrics",
            f"```json\n{json.dumps(metrics, indent=2)}\n```",
            "",
            "## Artifact List",
            *artifact_lines,
        ]
    )
    (outputs / "final_report.md").write_text(report, encoding="utf-8")


def run_pipeline(data_path: str, target: str, outputs_dir: str = "outputs") -> dict:
    outputs = ensure_outputs(outputs_dir)
    llm = LLMClient()

    cleaner = run_cleaner(data_path, target, str(outputs), llm)
    feature_engineer = run_feature_engineer(cleaner["artifact"], target, str(outputs), llm)
    trainer = run_model_trainer(feature_engineer["artifact"], target, str(outputs), llm)

    write_execution_log(outputs, cleaner, feature_engineer, trainer)
    write_final_report(data_path, target, outputs, cleaner, feature_engineer, trainer)
    return {"cleaner": cleaner, "feature_engineer": feature_engineer, "trainer": trainer}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a three-agent AutoML pipeline for a CSV dataset.")
    parser.add_argument("--data", required=True, help="Path to input CSV file.")
    parser.add_argument("--target", required=True, help="Target column name.")
    parser.add_argument("--outputs", default="outputs", help="Directory for generated artifacts.")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    result = run_pipeline(args.data, args.target, args.outputs)
    print(json.dumps({"final_metrics": result["trainer"]["metrics"], "outputs": args.outputs}, indent=2))


if __name__ == "__main__":
    main()
