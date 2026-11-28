"""Held-out test set evaluation, bootstrap CIs, cost sensitivity, and diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import SEED, TARGET_COL
from src.train import COST_FN, COST_FP, build_training_pipeline, select_threshold_oof

matplotlib.use("Agg")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fp: float = COST_FP,
    cost_fn: float = COST_FN,
) -> dict[str, Any]:
    """Compute thresholded and ranking metrics plus expected retention cost on y_true."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = float(cost_fp * fp + cost_fn * fn)
    return {
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "expected_cost_per_customer": round(total_cost / len(y_true), 4),
        "total_cost": total_cost,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = (0.33, 0.50),
    n_bootstraps: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute percentile 95% bootstrap confidence intervals on the test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)

    roc_scores: list[float] = []
    thresh_metrics: dict[float, dict[str, list[float]]] = {
        t: {"recall": [], "precision": []} for t in thresholds
    }

    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        p_b = y_prob[idx]
        roc_scores.append(float(roc_auc_score(y_b, p_b)))
        for t in thresholds:
            pred_b = (p_b >= t).astype(int)
            thresh_metrics[t]["recall"].append(float(recall_score(y_b, pred_b, zero_division=0)))
            thresh_metrics[t]["precision"].append(float(precision_score(y_b, pred_b, zero_division=0)))

    def _summarize(values: list[float], point: float) -> dict[str, float]:
        low, high = np.percentile(values, [2.5, 97.5])
        return {
            "point": round(float(point), 4),
            "ci_95_low": round(float(low), 4),
            "ci_95_high": round(float(high), 4),
        }

    out: dict[str, Any] = {
        "n_bootstraps": n_bootstraps,
        "seed": seed,
        "roc_auc": _summarize(roc_scores, roc_auc_score(y_true, y_prob)),
        "by_threshold": {},
    }
    for t in thresholds:
        pred_full = (y_prob >= t).astype(int)
        out["by_threshold"][f"{t:.2f}"] = {
            "recall": _summarize(thresh_metrics[t]["recall"], recall_score(y_true, pred_full, zero_division=0)),
            "precision": _summarize(thresh_metrics[t]["precision"], precision_score(y_true, pred_full, zero_division=0)),
        }
    return out


def compute_cost_ratio_sensitivity(
    final_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    ratios: tuple[int, ...] = (2, 3, 5, 10),
) -> list[dict[str, Any]]:
    """Find OOF-optimal threshold for each FN:FP cost ratio (train only) and evaluate on test."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = cross_val_predict(
        clone(final_pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    rows = []
    for ratio in ratios:
        oof_res = select_threshold_oof(y_train, oof_probs, cost_fp=1.0, cost_fn=float(ratio))
        opt_thresh = oof_res["chosen_threshold"]
        test_res = compute_classification_metrics(
            y_test,
            test_probs,
            threshold=opt_thresh,
            cost_fp=1.0,
            cost_fn=float(ratio),
        )
        rows.append(
            {
                "fn_to_fp_ratio": f"{ratio}:1",
                "oof_optimal_threshold": opt_thresh,
                "test_recall": test_res["recall"],
                "test_precision": test_res["precision"],
                "test_f1": test_res["f1"],
                "test_accuracy": test_res["accuracy"],
                "test_expected_cost_per_customer": test_res["expected_cost_per_customer"],
            }
        )
    return rows


def evaluate_all_models_informational(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    final_pipeline: Any,
    final_test_probs: np.ndarray,
    chosen_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate all four model families on test set (informational only; selection was via CV)."""
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    candidates = [
        ("LogisticRegression (Tuned Final)", final_pipeline, final_test_probs),
        (
            "RandomForest (class_weight)",
            build_training_pipeline("RandomForest", "class_weight", scale_pos_weight),
            None,
        ),
        (
            "LightGBM (scale_pos_weight)",
            build_training_pipeline("LightGBM", "class_weight", scale_pos_weight),
            None,
        ),
        (
            "XGBoost (scale_pos_weight)",
            build_training_pipeline("XGBoost", "class_weight", scale_pos_weight),
            None,
        ),
    ]

    comparison_rows: list[dict[str, Any]] = []
    probs_map: dict[str, np.ndarray] = {}

    for label, pipe, precomputed_probs in candidates:
        if precomputed_probs is None:
            pipe.fit(X_train, y_train)
            probs = pipe.predict_proba(X_test)[:, 1]
        else:
            probs = precomputed_probs
        probs_map[label] = probs

        m_50 = compute_classification_metrics(y_test, probs, threshold=0.50)
        row = {
            "model": label,
            "roc_auc": m_50["roc_auc"],
            "pr_auc": m_50["pr_auc"],
            "brier_score": m_50["brier_score"],
            "accuracy_at_0_50": m_50["accuracy"],
            "precision_at_0_50": m_50["precision"],
            "recall_at_0_50": m_50["recall"],
            "f1_at_0_50": m_50["f1"],
            "cost_at_0_50": m_50["expected_cost_per_customer"],
        }
        if label.startswith("LogisticRegression"):
            m_33 = compute_classification_metrics(y_test, probs, threshold=chosen_threshold)
            row["accuracy_at_chosen"] = m_33["accuracy"]
            row["precision_at_chosen"] = m_33["precision"]
            row["recall_at_chosen"] = m_33["recall"]
            row["f1_at_chosen"] = m_33["f1"]
            row["cost_at_chosen"] = m_33["expected_cost_per_customer"]
        comparison_rows.append(row)

    return comparison_rows, probs_map


def plot_confusion_matrices(
    y_test: np.ndarray,
    test_probs: np.ndarray,
    thresholds: tuple[float, float],
    out_path: Path,
) -> Path:
    """Save side-by-side confusion matrices at default (0.50) and chosen thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    labels = ["Stay (0)", "Churn (1)"]

    for ax, thresh in zip(axes, thresholds):
        preds = (test_probs >= thresh).astype(int)
        cm = confusion_matrix(y_test, preds)
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix (Threshold = {thresh:.2f})")

        vmax = cm.max()
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > vmax * 0.55 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    probs_map: dict[str, np.ndarray],
    final_label: str,
    chosen_threshold: float,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """Save ROC curve and Precision-Recall curve across all four model families."""
    roc_path = figures_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for label, probs in probs_map.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        lw = 2.5 if label == final_label else 1.5
        ls = "-" if label == final_label else "--"
        ax.plot(fpr, tpr, linewidth=lw, linestyle=ls, label=f"{label} (AUC = {auc_val:.4f})")

    final_probs = probs_map[final_label]
    for thresh, marker, color in [(chosen_threshold, "o", "#C44E52"), (0.50, "s", "#2E6F9E")]:
        pred = (final_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        tpr_pt = tp / (tp + fn)
        fpr_pt = fp / (fp + tn)
        ax.scatter([fpr_pt], [tpr_pt], marker=marker, s=75, color=color, zorder=6, label=f"Final @ t={thresh:.2f}")

    ax.plot([0, 1], [0, 1], "k:", alpha=0.5, label="Random Chance")
    ax.set_title("Test ROC Curve (Comparison Is Informational Only; Selection via CV)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(roc_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    pr_path = figures_dir / "pr_curve.png"
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for label, probs in probs_map.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        lw = 2.5 if label == final_label else 1.5
        ls = "-" if label == final_label else "--"
        ax.plot(rec, prec, linewidth=lw, linestyle=ls, label=f"{label} (PR-AUC = {ap_val:.4f})")

    for thresh, marker, color in [(chosen_threshold, "o", "#C44E52"), (0.50, "s", "#2E6F9E")]:
        pred = (final_probs >= thresh).astype(int)
        p_pt = precision_score(y_test, pred, zero_division=0)
        r_pt = recall_score(y_test, pred, zero_division=0)
        ax.scatter([r_pt], [p_pt], marker=marker, s=75, color=color, zorder=6, label=f"Final @ t={thresh:.2f}")

    prevalence = float(np.mean(y_test))
    ax.axhline(prevalence, color="gray", linestyle=":", label=f"Baseline Prevalence ({prevalence:.3f})")
    ax.set_title("Test Precision-Recall Curve (Comparison Is Informational Only; Selection via CV)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    return roc_path, pr_path


def plot_calibration(
    y_test: np.ndarray,
    test_probs: np.ndarray,
    model_name: str,
    out_path: Path,
) -> Path:
    """Save reliability / calibration curve and predicted probability histogram."""
    prob_true, prob_pred = calibration_curve(y_test, test_probs, n_bins=10, strategy="uniform")
    brier = brier_score_loss(y_test, test_probs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].plot(prob_pred, prob_true, "o-", linewidth=2, color="#2E6F9E", label=f"{model_name} (Brier={brier:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfectly Calibrated")
    axes[0].set_title("Test Calibration Curve (10 Uniform Bins)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Empirical Churn Rate")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].hist(test_probs[y_test == 0], bins=20, alpha=0.6, label="Stay (0)", color="#4C72B0")
    axes[1].hist(test_probs[y_test == 1], bins=20, alpha=0.6, label="Churn (1)", color="#DD8452")
    axes[1].axvline(0.33, color="#C44E52", linestyle=":", linewidth=2, label="Chosen Threshold (0.33)")
    axes[1].axvline(0.50, color="gray", linestyle="-.", linewidth=1.4, label="Default (0.50)")
    axes[1].set_title("Test Predicted Probability Distribution")
    axes[1].set_xlabel("Predicted Churn Probability")
    axes[1].set_ylabel("Customer Count")
    axes[1].legend(loc="upper center", fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def run_evaluation(
    train_path: str | Path = Path("data/processed/train.csv"),
    test_path: str | Path = Path("data/processed/test.csv"),
    models_dir: str | Path = Path("models"),
    reports_dir: str | Path = Path("reports"),
) -> dict[str, Any]:
    """Evaluate saved pipeline once on held-out test.csv and write reports/metrics.json."""
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    figures_dir = reports_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with (models_path / "model_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    final_pipeline = joblib.load(models_path / "churn_pipeline.joblib")
    chosen_threshold = float(metadata["chosen_threshold"])

    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    test_probs = final_pipeline.predict_proba(X_test)[:, 1]

    metrics_0_33 = compute_classification_metrics(y_test, test_probs, threshold=chosen_threshold)
    metrics_0_50 = compute_classification_metrics(y_test, test_probs, threshold=0.50)

    boot_ci = bootstrap_confidence_intervals(
        y_test,
        test_probs,
        thresholds=(chosen_threshold, 0.50),
        n_bootstraps=1000,
        seed=SEED,
    )

    sensitivity_rows = compute_cost_ratio_sensitivity(
        final_pipeline=final_pipeline,
        X_train=X_train,
        y_train=y_train,
        y_test=y_test,
        test_probs=test_probs,
        ratios=(2, 3, 5, 10),
    )

    info_rows, probs_map = evaluate_all_models_informational(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        final_pipeline=final_pipeline,
        final_test_probs=test_probs,
        chosen_threshold=chosen_threshold,
    )

    cm_path = plot_confusion_matrices(
        y_test=y_test,
        test_probs=test_probs,
        thresholds=(0.50, chosen_threshold),
        out_path=figures_dir / "confusion_matrices.png",
    )
    roc_path, pr_path = plot_roc_and_pr_curves(
        y_test=y_test,
        probs_map=probs_map,
        final_label="LogisticRegression (Tuned Final)",
        chosen_threshold=chosen_threshold,
        figures_dir=figures_dir,
    )
    cal_path = plot_calibration(
        y_test=y_test,
        test_probs=test_probs,
        model_name="LogisticRegression (class_weight='balanced')",
        out_path=figures_dir / "calibration_curve.png",
    )

    oof_m = metadata["oof_metrics_at_chosen_threshold"]
    cv_vs_test = {
        "roc_auc": {"cv_oof": metadata["oof_roc_auc"], "test": metrics_0_33["roc_auc"], "delta": round(metrics_0_33["roc_auc"] - metadata["oof_roc_auc"], 4)},
        "pr_auc": {"cv_oof": metadata["oof_pr_auc"], "test": metrics_0_33["pr_auc"], "delta": round(metrics_0_33["pr_auc"] - metadata["oof_pr_auc"], 4)},
        "recall_at_chosen_threshold": {"cv_oof": oof_m["recall"], "test": metrics_0_33["recall"], "delta": round(metrics_0_33["recall"] - oof_m["recall"], 4)},
        "precision_at_chosen_threshold": {"cv_oof": oof_m["precision"], "test": metrics_0_33["precision"], "delta": round(metrics_0_33["precision"] - oof_m["precision"], 4)},
        "f1_at_chosen_threshold": {"cv_oof": oof_m["f1"], "test": metrics_0_33["f1"], "delta": round(metrics_0_33["f1"] - oof_m["f1"], 4)},
        "expected_cost_at_chosen_threshold": {"cv_oof": oof_m["avg_cost_per_customer"], "test": metrics_0_33["expected_cost_per_customer"], "delta": round(metrics_0_33["expected_cost_per_customer"] - oof_m["avg_cost_per_customer"], 4)},
    }

    payload = {
        "evaluation_protocol": "Evaluated once on held-out test.csv with frozen pipeline and OOF threshold.",
        "test_rows": int(len(y_test)),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "selected_model": {
            "model_name": metadata["model_name"],
            "imbalance_setting": metadata["imbalance_setting"],
            "best_params": metadata["best_params"],
            "chosen_threshold": chosen_threshold,
            "cost_assumption": metadata["cost_assumption"],
        },
        "test_metrics_at_chosen_threshold": metrics_0_33,
        "test_metrics_at_default_0_50": metrics_0_50,
        "bootstrap_95_ci": boot_ci,
        "cv_oof_vs_test": cv_vs_test,
        "cost_ratio_sensitivity": sensitivity_rows,
        "informational_test_model_comparison": {
            "note": "Informational only — model selection was made strictly via 5-fold CV on the training set.",
            "models": info_rows,
        },
        "figures": {
            "confusion_matrices": str(cm_path),
            "roc_curve": str(roc_path),
            "pr_curve": str(pr_path),
            "calibration_curve": str(cal_path),
            "threshold_pr_tradeoff": metadata["figures"]["threshold_pr_tradeoff"],
            "threshold_cost_curve": metadata["figures"]["threshold_cost_curve"],
        },
    }

    with (reports_path / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    results = run_evaluation()
    print("=== Held-Out Test Evaluation Complete ===")
    print("At t=0.50:", results["test_metrics_at_default_0_50"])
    print("At t=0.33:", results["test_metrics_at_chosen_threshold"])
    print("Bootstrap 95% CI:", results["bootstrap_95_ci"])
    print("Cost Sensitivity:", results["cost_ratio_sensitivity"])
    print("Informational Comparison:", results["informational_test_model_comparison"]["models"])
