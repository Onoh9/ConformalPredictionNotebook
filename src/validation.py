"""
validation.py
-------------
Model evaluation utilities and conformal prediction diagnostics for
intrusion detection research.

Provides:
- Standard classification metrics (accuracy, precision, recall, F1, AUC)
- Conformal-specific diagnostics (coverage analysis, set size distribution)
- Visualization functions for comparing methods
- Cross-validation wrappers for conformal prediction

Author: Chidiogo Onoh
Project: Conformal Prediction for Intrusion Detection
"""

from __future__ import annotations
from typing import Any
from math import ceil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from .conformal import (
    nonconformity_scores,
    split_conformal_qhat,
    prediction_sets,
    mondrian_qhats,
    mondrian_prediction_sets,
    coverage,
    class_conditional_coverage,
    set_size_distribution,
    average_set_size,
    coverage_beta,
    ConformalClassifier,
)


# ---------------------------------------------------------------------------
# 1. Standard classification evaluation
# ---------------------------------------------------------------------------
def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute standard classification metrics.

    Parameters
    ----------
    y_true : ndarray of shape (n,)
        True labels.
    y_pred : ndarray of shape (n,)
        Predicted labels.
    y_proba : ndarray of shape (n,) or (n, 2), optional
        Predicted probabilities for ROC-AUC.

    Returns
    -------
    metrics : dict
        Dictionary with accuracy, precision, recall, f1, and optionally auc.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        if y_proba.ndim == 2:
            y_proba = y_proba[:, 1]
        metrics["auc"] = roc_auc_score(y_true, y_proba)

    return metrics


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    model_name: str = "Model",
) -> None:
    """Print formatted classification metrics."""
    metrics = evaluate_classifier(y_true, y_pred, y_proba)
    print(f"\n{model_name} Performance")
    print("=" * 40)
    for name, value in metrics.items():
        print(f"  {name.capitalize():12s}: {value:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"    FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")


# ---------------------------------------------------------------------------
# 2. Conformal prediction diagnostics
# ---------------------------------------------------------------------------
def conformal_diagnostics(
    cf: ConformalClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """
    Comprehensive conformal prediction diagnostics.

    Parameters
    ----------
    cf : ConformalClassifier
        Calibrated conformal classifier.
    X_test : ndarray
        Test features.
    y_test : ndarray
        Test labels.

    Returns
    -------
    diag : dict
        Comprehensive diagnostics including:
        - Split conformal results
        - Mondrian results
        - Base model performance
        - Coverage gap analysis
    """
    y_test = np.asarray(y_test).astype(int)
    y_pred = cf.predict(X_test)
    y_proba = cf.predict_proba(X_test)

    base_metrics = evaluate_classifier(y_test, y_pred, y_proba)

    split_results = cf.evaluate(X_test, y_test, method="split")
    mondrian_results = cf.evaluate(X_test, y_test, method="mondrian")

    target = 1.0 - cf.alpha

    return {
        "base_model": base_metrics,
        "split": {
            "coverage": split_results["coverage"],
            "coverage_gap": split_results["coverage"] - target,
            "class_coverage": split_results["class_coverage"],
            "set_sizes": split_results["set_sizes"],
            "avg_set_size": split_results["avg_set_size"],
        },
        "mondrian": {
            "coverage": mondrian_results["coverage"],
            "coverage_gap": mondrian_results["coverage"] - target,
            "class_coverage": mondrian_results["class_coverage"],
            "set_sizes": mondrian_results["set_sizes"],
            "avg_set_size": mondrian_results["avg_set_size"],
        },
        "target_coverage": target,
        "alpha": cf.alpha,
        "n_cal": cf.calibration_.n_cal,
        "n_test": len(y_test),
    }


def print_conformal_report(diag: dict[str, Any]) -> None:
    """Print formatted conformal diagnostics."""
    print(f"\nConformal Prediction Diagnostics")
    print("=" * 60)
    print(f"  Target coverage: {diag['target_coverage']:.1%} (alpha={diag['alpha']})")
    print(f"  Calibration set: {diag['n_cal']} points")
    print(f"  Test set: {diag['n_test']} points")

    print(f"\nBase Model Performance")
    print("-" * 40)
    for name, value in diag["base_model"].items():
        print(f"  {name.capitalize():12s}: {value:.4f}")

    for method in ["split", "mondrian"]:
        res = diag[method]
        print(f"\n{method.capitalize()} Conformal")
        print("-" * 40)
        print(f"  Marginal coverage:  {res['coverage']:.4f} (gap: {res['coverage_gap']:+.4f})")
        print(f"  Class 0 coverage:   {res['class_coverage'].get(0, float('nan')):.4f}")
        print(f"  Class 1 coverage:   {res['class_coverage'].get(1, float('nan')):.4f}")
        print(f"  Avg set size:       {res['avg_set_size']:.3f}")
        print(f"\n  Set distribution:")
        for k, v in sorted(res["set_sizes"].items()):
            print(f"    {k:8s}: {v:6.2%}")


def coverage_by_alpha(
    cf: ConformalClassifier,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alphas: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Evaluate coverage across a range of alpha values.

    Parameters
    ----------
    cf : ConformalClassifier
        Fitted (but not calibrated) classifier.
    X_cal, y_cal : ndarray
        Calibration data.
    X_test, y_test : ndarray
        Test data.
    alphas : ndarray, optional
        Alpha values to test. Default: [0.01, 0.05, 0.10, 0.15, 0.20].

    Returns
    -------
    results : DataFrame
        Coverage and set sizes for each alpha.
    """
    if alphas is None:
        alphas = np.array([0.01, 0.05, 0.10, 0.15, 0.20])

    y_cal = np.asarray(y_cal).astype(int)
    y_test = np.asarray(y_test).astype(int)

    proba_cal = cf.predict_proba(X_cal)
    proba_test = cf.predict_proba(X_test)
    cal_scores = nonconformity_scores(proba_cal, y_cal)

    classes = np.unique(y_cal)
    results = []

    for alpha in alphas:
        qhat = split_conformal_qhat(cal_scores, alpha)
        m_qhats = mondrian_qhats(cal_scores, y_cal, alpha, classes)

        split_sets = prediction_sets(proba_test, qhat)
        mondrian_sets = mondrian_prediction_sets(proba_test, m_qhats)

        results.append({
            "alpha": alpha,
            "target": 1 - alpha,
            "split_coverage": coverage(split_sets, y_test),
            "mondrian_coverage": coverage(mondrian_sets, y_test),
            "split_avg_size": average_set_size(split_sets),
            "mondrian_avg_size": average_set_size(mondrian_sets),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 3. Visualization functions
# ---------------------------------------------------------------------------
def plot_coverage_curve(
    results_df: pd.DataFrame,
    ax: plt.Axes | None = None,
    title: str = "Coverage vs Target",
) -> plt.Axes:
    """
    Plot empirical coverage against target for different alpha values.

    Parameters
    ----------
    results_df : DataFrame
        Output from coverage_by_alpha().
    ax : Axes, optional
        Matplotlib axes.
    title : str
        Plot title.

    Returns
    -------
    ax : Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        results_df["target"],
        results_df["split_coverage"],
        "o-",
        label="Split Conformal",
        linewidth=2,
        markersize=8,
    )
    ax.plot(
        results_df["target"],
        results_df["mondrian_coverage"],
        "s--",
        label="Mondrian",
        linewidth=2,
        markersize=8,
    )
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5, label="Ideal")

    ax.set_xlabel("Target Coverage (1 - alpha)", fontsize=11)
    ax.set_ylabel("Empirical Coverage", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_set_size_distribution(
    sets: list[frozenset],
    ax: plt.Axes | None = None,
    title: str = "Prediction Set Distribution",
    colors: dict | None = None,
) -> plt.Axes:
    """
    Plot distribution of prediction set types.

    Parameters
    ----------
    sets : list of frozenset
        Prediction sets.
    ax : Axes, optional
        Matplotlib axes.
    title : str
        Plot title.
    colors : dict, optional
        Colors for each set type.

    Returns
    -------
    ax : Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    dist = set_size_distribution(sets)

    if colors is None:
        colors = {
            "{}": "#d73027",       # Red: empty/novelty
            "{0}": "#4575b4",      # Blue: normal
            "{1}": "#f46d43",      # Orange: attack
            "{0,1}": "#fee090",    # Yellow: ambiguous
        }

    labels = sorted(dist.keys())
    values = [dist[k] for k in labels]
    bar_colors = [colors.get(k, "#999999") for k in labels]

    interpretation = {
        "{}": "Novelty\n(review)",
        "{0}": "Normal\n(confident)",
        "{1}": "Attack\n(confident)",
        "{0,1}": "Ambiguous\n(review)",
    }
    display_labels = [interpretation.get(k, k) for k in labels]

    bars = ax.bar(display_labels, values, color=bar_colors, edgecolor="black")

    for bar, val in zip(bars, values):
        ax.annotate(
            f"{val:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylabel("Proportion", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.set_ylim(0, max(values) * 1.15)

    return ax


def plot_calibration_scores(
    cal_scores: np.ndarray,
    y_cal: np.ndarray,
    qhat: float,
    ax: plt.Axes | None = None,
    title: str = "Calibration Score Distribution",
) -> plt.Axes:
    """
    Plot calibration score distributions by class with threshold.

    Parameters
    ----------
    cal_scores : ndarray
        Nonconformity scores.
    y_cal : ndarray
        Calibration labels.
    qhat : float
        Conformal threshold.
    ax : Axes, optional
        Matplotlib axes.
    title : str
        Plot title.

    Returns
    -------
    ax : Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    y_cal = np.asarray(y_cal).astype(int)

    for c, label, color in [(0, "Normal", "#4575b4"), (1, "Attack", "#d73027")]:
        mask = y_cal == c
        ax.hist(
            cal_scores[mask],
            bins=30,
            alpha=0.6,
            label=f"Class {c} ({label})",
            color=color,
            density=True,
        )

    ax.axvline(qhat, color="black", linestyle="--", linewidth=2, label=f"q_hat = {qhat:.3f}")

    ax.set_xlabel("Nonconformity Score (1 - p_hat_y)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_roc_comparison(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Logistic Regression",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Plot ROC curve for the base classifier.

    Parameters
    ----------
    y_true : ndarray
        True labels.
    y_proba : ndarray
        Predicted probabilities for positive class.
    model_name : str
        Model name for legend.
    ax : Axes, optional
        Matplotlib axes.

    Returns
    -------
    ax : Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))

    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve", fontsize=12)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    return ax


def plot_coverage_by_class(
    diag: dict[str, Any],
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Plot class-conditional coverage comparison.

    Parameters
    ----------
    diag : dict
        Output from conformal_diagnostics().
    ax : Axes, optional
        Matplotlib axes.

    Returns
    -------
    ax : Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    target = diag["target_coverage"]
    classes = [0, 1]
    class_labels = ["Class 0\n(Normal)", "Class 1\n(Attack)"]

    split_cov = [diag["split"]["class_coverage"].get(c, 0) for c in classes]
    mondrian_cov = [diag["mondrian"]["class_coverage"].get(c, 0) for c in classes]

    x = np.arange(len(classes))
    width = 0.35

    bars1 = ax.bar(x - width/2, split_cov, width, label="Split", color="#4575b4")
    bars2 = ax.bar(x + width/2, mondrian_cov, width, label="Mondrian", color="#f46d43")

    ax.axhline(target, color="black", linestyle="--", linewidth=1.5, label=f"Target ({target:.0%})")

    ax.set_ylabel("Coverage", fontsize=11)
    ax.set_title("Class-Conditional Coverage", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1%}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    return ax


# ---------------------------------------------------------------------------
# 4. Summary dashboard
# ---------------------------------------------------------------------------
def conformal_summary_dashboard(
    cf: ConformalClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    figsize: tuple = (14, 10),
) -> plt.Figure:
    """
    Create a 4-panel summary dashboard for conformal prediction results.

    Parameters
    ----------
    cf : ConformalClassifier
        Calibrated conformal classifier.
    X_test : ndarray
        Test features.
    y_test : ndarray
        Test labels.
    figsize : tuple
        Figure size.

    Returns
    -------
    fig : Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    y_test = np.asarray(y_test).astype(int)
    y_proba = cf.predict_proba(X_test)
    diag = conformal_diagnostics(cf, X_test, y_test)

    plot_roc_comparison(y_test, y_proba, ax=axes[0, 0])

    plot_calibration_scores(
        cf.calibration_.cal_scores,
        np.zeros(cf.calibration_.cal_y),  # Placeholder - need actual cal labels
        cf.calibration_.qhat,
        ax=axes[0, 1],
        title="Calibration Score Distribution",
    )

    split_sets = cf.predict_sets(X_test, method="split")
    plot_set_size_distribution(split_sets, ax=axes[1, 0], title="Split Conformal Sets")

    plot_coverage_by_class(diag, ax=axes[1, 1])

    fig.suptitle(
        f"Conformal Prediction Summary (alpha={cf.alpha}, target={1-cf.alpha:.0%})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    return fig


# ---------------------------------------------------------------------------
# 5. Cross-validation for conformal prediction
# ---------------------------------------------------------------------------
def conformal_cv(
    model,
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.10,
    n_splits: int = 5,
    cal_fraction: float = 0.3,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Cross-validation for conformal prediction coverage.

    For each fold:
    1. Split into train/test
    2. Further split train into proper-train/calibration
    3. Fit model, calibrate, evaluate on test

    Parameters
    ----------
    model : estimator
        Sklearn-compatible classifier.
    X : ndarray
        Features.
    y : ndarray
        Labels.
    alpha : float
        Miscoverage rate.
    n_splits : int
        Number of CV folds.
    cal_fraction : float
        Fraction of training data to use for calibration.
    random_state : int
        Random seed.

    Returns
    -------
    results : DataFrame
        Coverage and metrics for each fold.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.base import clone

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_trainval, X_test = X[train_idx], X[test_idx]
        y_trainval, y_test = y[train_idx], y[test_idx]

        X_train, X_cal, y_train, y_cal = train_test_split(
            X_trainval, y_trainval,
            test_size=cal_fraction,
            stratify=y_trainval,
            random_state=random_state + fold,
        )

        cf = ConformalClassifier(clone(model), alpha=alpha)
        cf.fit(X_train, y_train)
        cf.calibrate(X_cal, y_cal)

        for method in ["split", "mondrian"]:
            eval_res = cf.evaluate(X_test, y_test, method=method)
            results.append({
                "fold": fold,
                "method": method,
                "coverage": eval_res["coverage"],
                "class_0_coverage": eval_res["class_coverage"].get(0, float("nan")),
                "class_1_coverage": eval_res["class_coverage"].get(1, float("nan")),
                "avg_set_size": eval_res["avg_set_size"],
                "n_train": len(y_train),
                "n_cal": len(y_cal),
                "n_test": len(y_test),
            })

    return pd.DataFrame(results)


def print_cv_summary(cv_results: pd.DataFrame, alpha: float) -> None:
    """Print cross-validation summary statistics."""
    print(f"\nCross-Validation Summary (target coverage: {1-alpha:.0%})")
    print("=" * 60)

    for method in ["split", "mondrian"]:
        df = cv_results[cv_results["method"] == method]
        print(f"\n{method.capitalize()} Conformal ({len(df)} folds)")
        print("-" * 40)
        print(f"  Coverage:        {df['coverage'].mean():.4f} +/- {df['coverage'].std():.4f}")
        print(f"  Class 0 cov:     {df['class_0_coverage'].mean():.4f} +/- {df['class_0_coverage'].std():.4f}")
        print(f"  Class 1 cov:     {df['class_1_coverage'].mean():.4f} +/- {df['class_1_coverage'].std():.4f}")
        print(f"  Avg set size:    {df['avg_set_size'].mean():.3f} +/- {df['avg_set_size'].std():.3f}")
