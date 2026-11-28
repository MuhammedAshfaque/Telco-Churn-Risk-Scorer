"""Model comparison, Optuna hyperparameter tuning, and cost-based threshold selection.

Strictly uses only the training split (data/processed/train.csv). Never reads test.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data import SEED, TARGET_COL
from src.features import FeatureEngineer, build_feature_preprocessor

matplotlib.use("Agg")

COST_FP = 1.0  # Wasted retention offer cost unit
COST_FN = 5.0  # Missed churner cost (5x wasted offer)
N_OPTUNA_TRIALS = 40
USE_ENGINEERED_FEATURES = True

MODEL_COMPLEXITY_RANK = {
    "LogisticRegression": 1,
    "RandomForest": 2,
    "LightGBM": 3,
    "XGBoost": 4,
}


def build_estimator(
    model_name: str,
    imbalance_method: str,
    scale_pos_weight: float,
    params: dict[str, Any] | None = None,
) -> Any:
    """Instantiate a classifier with explicit class-imbalance configuration."""
    cfg = dict(params or {})
    use_weights = imbalance_method == "class_weight"

    if model_name == "LogisticRegression":
        return LogisticRegression(
            C=cfg.get("C", 1.0),
            l1_ratio=cfg.get("l1_ratio", 0.0),
            solver=cfg.get("solver", "lbfgs"),
            max_iter=cfg.get("max_iter", 2000),
            class_weight="balanced" if use_weights else None,
            random_state=SEED,
        )
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=cfg.get("n_estimators", 300),
            max_depth=cfg.get("max_depth", None),
            min_samples_leaf=cfg.get("min_samples_leaf", 1),
            max_features=cfg.get("max_features", "sqrt"),
            class_weight="balanced" if use_weights else None,
            random_state=SEED,
            n_jobs=-1,
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=cfg.get("n_estimators", 250),
            max_depth=cfg.get("max_depth", 4),
            learning_rate=cfg.get("learning_rate", 0.05),
            subsample=cfg.get("subsample", 0.8),
            colsample_bytree=cfg.get("colsample_bytree", 0.8),
            reg_alpha=cfg.get("reg_alpha", 0.0),
            reg_lambda=cfg.get("reg_lambda", 1.0),
            scale_pos_weight=scale_pos_weight if use_weights else 1.0,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=cfg.get("n_estimators", 250),
            max_depth=cfg.get("max_depth", 4),
            num_leaves=cfg.get("num_leaves", 31),
            learning_rate=cfg.get("learning_rate", 0.05),
            subsample=cfg.get("subsample", 0.8),
            colsample_bytree=cfg.get("colsample_bytree", 0.8),
            min_child_samples=cfg.get("min_child_samples", 20),
            reg_alpha=cfg.get("reg_alpha", 0.0),
            reg_lambda=cfg.get("reg_lambda", 0.0),
            scale_pos_weight=scale_pos_weight if use_weights else 1.0,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def build_training_pipeline(
    model_name: str,
    imbalance_method: str,
    scale_pos_weight: float,
    params: dict[str, Any] | None = None,
    use_engineered: bool = USE_ENGINEERED_FEATURES,
) -> Pipeline | ImbPipeline:
    """Build an unfitted leakage-free pipeline (FeatureEngineer -> Preprocessor -> [SMOTE] -> Model)."""
    steps: list[tuple[str, Any]] = []
    if use_engineered:
        steps.append(("features", FeatureEngineer()))
    steps.append(("preprocessor", build_feature_preprocessor(use_engineered=use_engineered)))

    estimator = build_estimator(
        model_name=model_name,
        imbalance_method=imbalance_method,
        scale_pos_weight=scale_pos_weight,
        params=params,
    )

    if imbalance_method == "smote":
        steps.append(("smote", SMOTE(random_state=SEED)))
        steps.append(("classifier", estimator))
        return ImbPipeline(steps=steps)

    steps.append(("classifier", estimator))
    return Pipeline(steps=steps)


def compare_models_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
    cv: StratifiedKFold,
) -> list[dict[str, Any]]:
    """Evaluate all model x imbalance-strategy combinations via 5-fold stratified CV."""
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
    }

    imbalance_descriptions = {
        "LogisticRegression": {"class_weight": "class_weight='balanced'", "smote": "SMOTE(random_state=42) in ImbPipeline"},
        "RandomForest": {"class_weight": "class_weight='balanced'", "smote": "SMOTE(random_state=42) in ImbPipeline"},
        "XGBoost": {"class_weight": f"scale_pos_weight={scale_pos_weight:.4f}", "smote": "SMOTE(random_state=42) in ImbPipeline"},
        "LightGBM": {"class_weight": f"scale_pos_weight={scale_pos_weight:.4f}", "smote": "SMOTE(random_state=42) in ImbPipeline"},
    }

    rows: list[dict[str, Any]] = []
    for model_name in MODEL_COMPLEXITY_RANK:
        for imb_method in ("class_weight", "smote"):
            pipe = build_training_pipeline(
                model_name=model_name,
                imbalance_method=imb_method,
                scale_pos_weight=scale_pos_weight,
            )
            scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
            entry: dict[str, Any] = {
                "model_name": model_name,
                "imbalance_method": imb_method,
                "imbalance_setting": imbalance_descriptions[model_name][imb_method],
                "complexity_rank": MODEL_COMPLEXITY_RANK[model_name],
            }
            for metric_name in scoring:
                vals = scores[f"test_{metric_name}"]
                entry[f"{metric_name}_mean"] = round(float(np.mean(vals)), 4)
                entry[f"{metric_name}_std"] = round(float(np.std(vals)), 4)
            rows.append(entry)

    return rows


def select_best_model_1sd(
    cv_rows: list[dict[str, Any]],
    primary_metric: str = "pr_auc",
) -> tuple[dict[str, Any], str]:
    """Select best model; if multiple models are within 1 SD of the top score, prefer simpler/more interpretable."""
    top_row = max(cv_rows, key=lambda r: r[f"{primary_metric}_mean"])
    top_score = top_row[f"{primary_metric}_mean"]
    top_std = top_row[f"{primary_metric}_std"]
    cutoff = top_score - top_std

    within_1sd = [r for r in cv_rows if r[f"{primary_metric}_mean"] >= cutoff]
    chosen = min(
        within_1sd,
        key=lambda r: (
            r["complexity_rank"],
            0 if r["imbalance_method"] == "class_weight" else 1,
            -r[f"{primary_metric}_mean"],
        ),
    )

    rationale = (
        f"Top {primary_metric} was {top_row['model_name']} ({top_row['imbalance_method']}) "
        f"at {top_score:.4f} +/- {top_std:.4f} (1-SD threshold: {cutoff:.4f}). "
        f"{len(within_1sd)} candidate(s) fell within 1 SD; selected {chosen['model_name']} "
        f"({chosen['imbalance_method']}, {primary_metric}={chosen[f'{primary_metric}_mean']:.4f}, "
        f"ROC-AUC={chosen['roc_auc_mean']:.4f}) as the simplest, most interpretable model within 1 SD."
    )
    return chosen, rationale


def _suggest_optuna_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Define Optuna hyperparameter search space for the chosen model family."""
    if model_name == "LogisticRegression":
        return {
            "C": trial.suggest_float("C", 1e-3, 50.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
            "solver": "saga",
            "max_iter": 3000,
        }
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "num_leaves": trial.suggest_int("num_leaves", 8, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
        }
    raise ValueError(f"Unsupported model_name: {model_name}")


def tune_with_optuna(
    model_name: str,
    imbalance_method: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
    cv: StratifiedKFold,
    n_trials: int = N_OPTUNA_TRIALS,
) -> tuple[dict[str, Any], float, optuna.Study]:
    """Tune the selected model via Optuna maximizing 5-fold CV PR-AUC on training data."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_optuna_params(trial, model_name)
        pipe = build_training_pipeline(
            model_name=model_name,
            imbalance_method=imbalance_method,
            scale_pos_weight=scale_pos_weight,
            params=params,
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            n_jobs=1,
        )
        trial.set_user_attr("roc_auc_mean", float(np.mean(scores["test_roc_auc"])))
        return float(np.mean(scores["test_pr_auc"]))

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    if model_name == "LogisticRegression":
        best_params["solver"] = "saga"
        best_params["max_iter"] = 3000

    return best_params, float(study.best_value), study


def select_threshold_oof(
    y_true: pd.Series | np.ndarray,
    oof_probs: np.ndarray,
    cost_fp: float = COST_FP,
    cost_fn: float = COST_FN,
) -> dict[str, Any]:
    """Choose the classification threshold minimizing expected retention cost on OOF predictions.

    Cost model:
    - False Positive (wasted retention offer): cost_fp = 1.0 unit
    - False Negative (missed churner): cost_fn = 5.0 units
    """
    y_arr = np.asarray(y_true, dtype=int)
    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    records = []

    for thresh in thresholds:
        preds = (oof_probs >= thresh).astype(int)
        fp = int(((preds == 1) & (y_arr == 0)).sum())
        fn = int(((preds == 0) & (y_arr == 1)).sum())
        total_cost = cost_fp * fp + cost_fn * fn
        avg_cost = total_cost / len(y_arr)
        records.append(
            {
                "threshold": float(thresh),
                "precision": float(precision_score(y_arr, preds, zero_division=0)),
                "recall": float(recall_score(y_arr, preds, zero_division=0)),
                "f1": float(f1_score(y_arr, preds, zero_division=0)),
                "fp": fp,
                "fn": fn,
                "total_cost": float(total_cost),
                "avg_cost_per_customer": float(avg_cost),
            }
        )

    curve_df = pd.DataFrame(records)
    best_row = curve_df.sort_values(
        by=["avg_cost_per_customer", "recall", "threshold"],
        ascending=[True, False, True],
    ).iloc[0]

    default_row = curve_df.loc[(curve_df["threshold"] - 0.5).abs().idxmin()]

    return {
        "chosen_threshold": round(float(best_row["threshold"]), 4),
        "cost_assumption": {
            "cost_fp": cost_fp,
            "cost_fn": cost_fn,
            "description": f"Missing a churner (FN) costs {cost_fn / cost_fp:.0f}x a wasted retention offer (FP).",
        },
        "oof_at_chosen_threshold": {
            "precision": round(float(best_row["precision"]), 4),
            "recall": round(float(best_row["recall"]), 4),
            "f1": round(float(best_row["f1"]), 4),
            "fp": int(best_row["fp"]),
            "fn": int(best_row["fn"]),
            "total_cost": float(best_row["total_cost"]),
            "avg_cost_per_customer": round(float(best_row["avg_cost_per_customer"]), 4),
        },
        "oof_at_default_0_50": {
            "precision": round(float(default_row["precision"]), 4),
            "recall": round(float(default_row["recall"]), 4),
            "f1": round(float(default_row["f1"]), 4),
            "fp": int(default_row["fp"]),
            "fn": int(default_row["fn"]),
            "total_cost": float(default_row["total_cost"]),
            "avg_cost_per_customer": round(float(default_row["avg_cost_per_customer"]), 4),
        },
        "oof_roc_auc": round(float(roc_auc_score(y_arr, oof_probs)), 4),
        "oof_pr_auc": round(float(average_precision_score(y_arr, oof_probs)), 4),
        "curve_df": curve_df,
    }


def save_threshold_plots(
    curve_df: pd.DataFrame,
    chosen_threshold: float,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """Save Precision-Recall vs. threshold plot and Business Cost Curve plot."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    pr_path = figures_dir / "threshold_pr_tradeoff.png"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(curve_df["threshold"], curve_df["precision"], label="Precision", linewidth=2)
    ax.plot(curve_df["threshold"], curve_df["recall"], label="Recall", linewidth=2)
    ax.plot(curve_df["threshold"], curve_df["f1"], label="F1 Score", linewidth=2, linestyle="--")
    ax.axvline(
        chosen_threshold,
        color="#C44E52",
        linestyle=":",
        linewidth=2,
        label=f"Chosen Threshold ({chosen_threshold:.3f})",
    )
    ax.axvline(0.50, color="gray", linestyle="-.", linewidth=1.2, alpha=0.7, label="Default (0.50)")
    ax.set_title("Precision-Recall Trade-off vs. Decision Threshold (Train OOF)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    cost_path = figures_dir / "threshold_cost_curve.png"
    best_pt = curve_df.loc[(curve_df["threshold"] - chosen_threshold).abs().idxmin()]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        curve_df["threshold"],
        curve_df["avg_cost_per_customer"],
        color="#2E6F9E",
        linewidth=2.2,
        label="Avg Cost / Customer (1*FP + 5*FN) / N",
    )
    ax.axvline(
        chosen_threshold,
        color="#C44E52",
        linestyle=":",
        linewidth=2,
        label=f"Optimal Threshold = {chosen_threshold:.3f} (Cost = {best_pt['avg_cost_per_customer']:.4f})",
    )
    ax.scatter([chosen_threshold], [best_pt["avg_cost_per_customer"]], color="#C44E52", zorder=5, s=60)
    ax.set_title("Expected Retention Cost Curve vs. Decision Threshold (Train OOF)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Expected Cost per Customer (Offer Units)")
    ax.set_xlim(0.05, 0.95)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(cost_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return pr_path, cost_path


def run_training(
    train_path: str | Path = Path("data/processed/train.csv"),
    reports_dir: str | Path = Path("reports"),
    models_dir: str | Path = Path("models"),
) -> dict[str, Any]:
    """Execute full training workflow strictly on train.csv and persist artifacts."""
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1. Compare all models x (class_weight vs SMOTE)
    cv_rows = compare_models_cv(X_train, y_train, scale_pos_weight, cv)
    chosen_row, selection_rationale = select_best_model_1sd(cv_rows, primary_metric="pr_auc")

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    with (reports_path / "cv_model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "train_rows": int(len(X_train)),
                "cv_folds": 5,
                "use_engineered_features": USE_ENGINEERED_FEATURES,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "models": cv_rows,
                "selected_model": {
                    "model_name": chosen_row["model_name"],
                    "imbalance_method": chosen_row["imbalance_method"],
                    "rationale": selection_rationale,
                },
            },
            f,
            indent=2,
        )

    # 2. Tune selected model with Optuna on training CV
    best_params, best_cv_pr_auc, study = tune_with_optuna(
        model_name=chosen_row["model_name"],
        imbalance_method=chosen_row["imbalance_method"],
        X_train=X_train,
        y_train=y_train,
        scale_pos_weight=scale_pos_weight,
        cv=cv,
        n_trials=N_OPTUNA_TRIALS,
    )

    optuna_payload = {
        "model_name": chosen_row["model_name"],
        "imbalance_method": chosen_row["imbalance_method"],
        "n_trials": N_OPTUNA_TRIALS,
        "objective_metric": "5-fold CV PR-AUC (average_precision)",
        "best_cv_pr_auc": round(best_cv_pr_auc, 4),
        "best_cv_roc_auc": round(float(study.best_trial.user_attrs["roc_auc_mean"]), 4),
        "best_params": best_params,
    }
    with (reports_path / "optuna_best_params.json").open("w", encoding="utf-8") as f:
        json.dump(optuna_payload, f, indent=2)

    # 3. Out-of-fold probability predictions on training set for cost-based threshold selection
    tuned_pipeline = build_training_pipeline(
        model_name=chosen_row["model_name"],
        imbalance_method=chosen_row["imbalance_method"],
        scale_pos_weight=scale_pos_weight,
        params=best_params,
    )
    oof_probs = cross_val_predict(
        tuned_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    thresh_info = select_threshold_oof(y_train, oof_probs, cost_fp=COST_FP, cost_fn=COST_FN)
    curve_df = thresh_info.pop("curve_df")
    pr_plot_path, cost_plot_path = save_threshold_plots(
        curve_df=curve_df,
        chosen_threshold=thresh_info["chosen_threshold"],
        figures_dir=reports_path / "figures",
    )

    with (reports_path / "threshold_selection.json").open("w", encoding="utf-8") as f:
        json.dump(thresh_info, f, indent=2)

    # 4. Fit final pipeline on full training split (still zero test data) and save to models/
    final_pipeline = build_training_pipeline(
        model_name=chosen_row["model_name"],
        imbalance_method=chosen_row["imbalance_method"],
        scale_pos_weight=scale_pos_weight,
        params=best_params,
    )
    final_pipeline.fit(X_train, y_train)

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    pipeline_file = models_path / "churn_pipeline.joblib"
    joblib.dump(final_pipeline, pipeline_file)

    metadata = {
        "model_name": chosen_row["model_name"],
        "imbalance_method": chosen_row["imbalance_method"],
        "imbalance_setting": chosen_row["imbalance_setting"],
        "use_engineered_features": USE_ENGINEERED_FEATURES,
        "best_params": best_params,
        "chosen_threshold": thresh_info["chosen_threshold"],
        "cost_assumption": thresh_info["cost_assumption"],
        "oof_metrics_at_chosen_threshold": thresh_info["oof_at_chosen_threshold"],
        "oof_roc_auc": thresh_info["oof_roc_auc"],
        "oof_pr_auc": thresh_info["oof_pr_auc"],
        "train_rows": int(len(X_train)),
        "random_seed": SEED,
        "pipeline_path": str(pipeline_file),
        "figures": {
            "threshold_pr_tradeoff": str(pr_plot_path),
            "threshold_cost_curve": str(cost_plot_path),
        },
    }
    with (models_path / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = run_training()
    print("=== Training Complete (Train Set Only) ===")
    print(f"Selected Model: {meta['model_name']} ({meta['imbalance_setting']})")
    print(f"Best Params: {meta['best_params']}")
    print(f"OOF ROC-AUC: {meta['oof_roc_auc']:.4f} | OOF PR-AUC: {meta['oof_pr_auc']:.4f}")
    print(f"Chosen Threshold: {meta['chosen_threshold']:.4f}")
    print(f"OOF Metrics @ Threshold: {meta['oof_metrics_at_chosen_threshold']}")
