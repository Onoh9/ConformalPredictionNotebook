"""
conformal.py
------------
Split-conformal and label-conditional (Mondrian) conformal prediction for
classification. Designed for research into distribution-free coverage
guarantees in intrusion detection.

Theory Overview
---------------
Every step maps to a line of the theory:

    score      s(x, y) = 1 - p_hat_y(x)          (nonconformity: "surprise")
    threshold  q_hat   = k-th smallest cal score, k = ceil((1-a)(n+1))
    set        C(x)    = { y : s(x, y) <= q_hat }

The finite-sample guarantee (exchangeable data, model fit on a DISJOINT
training set) is:

    1 - alpha  <=  P( Y in C(X) )  <=  1 - alpha + 1/(n+1).

Mondrian simply applies the same machinery once per class, using each class's
own calibration scores, which yields the per-class (label-conditional)
guarantee   P( Y in C(X) | Y = y ) >= 1 - alpha.

Author: Chidiogo Onoh
Project: Conformal Prediction for Intrusion Detection
"""

from __future__ import annotations
from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist


# ---------------------------------------------------------------------------
# 1. Nonconformity scores
# ---------------------------------------------------------------------------
def nonconformity_scores(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute nonconformity scores: s_i = 1 - p_hat_{y_i}(x_i).

    The score measures "surprise" - how unexpected is the true label given
    the model's probability estimate. Higher scores = more surprising.

    Parameters
    ----------
    proba : ndarray of shape (n, K)
        Model class-probabilities (rows sum to 1).
    y : ndarray of shape (n,)
        Integer class labels in {0, ..., K-1}.

    Returns
    -------
    scores : ndarray of shape (n,)
        Nonconformity scores for each calibration point.

    Notes
    -----
    Full float precision is preserved deliberately. Rounding probabilities
    creates ties, which inflate coverage above target and bloat prediction sets.
    """
    proba = np.asarray(proba, dtype=float)
    y = np.asarray(y).astype(int)
    n = len(y)
    return 1.0 - proba[np.arange(n), y]


# ---------------------------------------------------------------------------
# 2. Split-conformal threshold
# ---------------------------------------------------------------------------
def split_conformal_qhat(cal_scores: np.ndarray, alpha: float) -> float:
    """
    Compute the split-conformal quantile threshold.

    q_hat = the k-th smallest calibration score, where
        k = ceil((1 - alpha) * (n + 1))

    The (n + 1) counts the future test point which participates in the
    ranking. Using n instead is the classic off-by-one that undercovers.

    Parameters
    ----------
    cal_scores : ndarray of shape (n,)
        Nonconformity scores from calibration set.
    alpha : float
        Miscoverage rate (e.g., 0.10 for 90% coverage target).

    Returns
    -------
    qhat : float
        The conformal threshold. If requested coverage is impossible with
        the calibration set size (need n >= 1/alpha - 1), returns +inf.

    Notes
    -----
    When qhat = inf, prediction sets become the full label set - the only
    honest fallback when calibration data is insufficient.
    """
    s = np.sort(np.asarray(cal_scores, dtype=float))
    n = len(s)
    k = ceil((1.0 - alpha) * (n + 1))
    if k > n:
        return np.inf
    return s[k - 1]  # k-th smallest, 0-indexed as k-1


# ---------------------------------------------------------------------------
# 3. Prediction sets
# ---------------------------------------------------------------------------
def prediction_sets(proba: np.ndarray, qhat: float) -> list[frozenset]:
    """
    Construct split-conformal prediction sets.

    Include label y iff (1 - p_hat_y(x)) <= q_hat, equivalently
    iff p_hat_y(x) >= 1 - q_hat.

    Parameters
    ----------
    proba : ndarray of shape (n, K)
        Model class-probabilities for test points.
    qhat : float
        Conformal threshold from calibration.

    Returns
    -------
    sets : list of frozenset
        Each element is a subset of {0,...,K-1}. For binary classification,
        possibilities are: {} (empty/novelty), {0}, {1}, {0,1}.
    """
    proba = np.asarray(proba, dtype=float)
    include = (1.0 - proba) <= qhat  # (n, K) boolean
    return [frozenset(np.flatnonzero(row)) for row in include]


def mondrian_qhats(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    alpha: float,
    classes: np.ndarray | None = None,
) -> dict[int, float]:
    """
    Compute per-class (Mondrian) conformal thresholds.

    q_hat_y is computed only from calibration points whose true label is y.
    This provides class-conditional coverage guarantees.

    Parameters
    ----------
    cal_scores : ndarray of shape (n,)
        Nonconformity scores from calibration set.
    cal_y : ndarray of shape (n,)
        True class labels for calibration points.
    alpha : float
        Miscoverage rate.
    classes : ndarray, optional
        Unique class labels. Inferred from cal_y if not provided.

    Returns
    -------
    qhats : dict[int, float]
        Threshold for each class.
    """
    cal_y = np.asarray(cal_y).astype(int)
    if classes is None:
        classes = np.unique(cal_y)
    return {
        int(c): split_conformal_qhat(cal_scores[cal_y == c], alpha)
        for c in classes
    }


def mondrian_prediction_sets(
    proba: np.ndarray,
    qhats: dict[int, float],
) -> list[frozenset]:
    """
    Construct Mondrian (class-conditional) prediction sets.

    Label y is admitted iff its score clears THAT CLASS's threshold:
    (1 - p_hat_y(x)) <= q_hat_y

    Parameters
    ----------
    proba : ndarray of shape (n, K)
        Model class-probabilities for test points.
    qhats : dict[int, float]
        Per-class thresholds from mondrian_qhats.

    Returns
    -------
    sets : list of frozenset
        Prediction sets using class-conditional thresholds.

    Notes
    -----
    The test label is never needed to build the set - each candidate label
    is judged against its own class's threshold.
    """
    proba = np.asarray(proba, dtype=float)
    n, K = proba.shape
    include = np.zeros((n, K), dtype=bool)
    for c in range(K):
        include[:, c] = (1.0 - proba[:, c]) <= qhats.get(c, np.inf)
    return [frozenset(np.flatnonzero(row)) for row in include]


# ---------------------------------------------------------------------------
# 4. Evaluation metrics
# ---------------------------------------------------------------------------
def coverage(sets: list[frozenset], y_true: np.ndarray) -> float:
    """
    Compute marginal empirical coverage.

    Parameters
    ----------
    sets : list of frozenset
        Prediction sets.
    y_true : ndarray of shape (n,)
        True class labels.

    Returns
    -------
    cov : float
        Fraction of points whose true label is in its prediction set.
    """
    y_true = np.asarray(y_true).astype(int)
    return float(np.mean([y in s for s, y in zip(sets, y_true)]))


def class_conditional_coverage(
    sets: list[frozenset],
    y_true: np.ndarray,
    classes: np.ndarray | None = None,
) -> dict[int, float]:
    """
    Compute empirical coverage separately within each true class.

    Parameters
    ----------
    sets : list of frozenset
        Prediction sets.
    y_true : ndarray of shape (n,)
        True class labels.
    classes : ndarray, optional
        Unique class labels.

    Returns
    -------
    cov : dict[int, float]
        Coverage for each class.
    """
    y_true = np.asarray(y_true).astype(int)
    if classes is None:
        classes = np.unique(y_true)
    covered = np.array([y in s for s, y in zip(sets, y_true)])
    return {int(c): float(covered[y_true == c].mean()) for c in classes}


def set_size_distribution(sets: list[frozenset]) -> dict[str, float]:
    """
    Compute proportion of each set type.

    For binary classification, types are:
    - '{}' (empty): novelty flag, none of the labels are plausible
    - '{0}': confident prediction of class 0 (normal traffic)
    - '{1}': confident prediction of class 1 (attack)
    - '{0,1}': ambiguous, needs human review

    Parameters
    ----------
    sets : list of frozenset
        Prediction sets.

    Returns
    -------
    dist : dict[str, float]
        Proportion of each set type.
    """
    def label(s: frozenset) -> str:
        return "{" + ",".join(str(i) for i in sorted(s)) + "}"

    labels = [label(s) for s in sets]
    uniq, counts = np.unique(labels, return_counts=True)
    return {u: c / len(sets) for u, c in zip(uniq, counts)}


def average_set_size(sets: list[frozenset]) -> float:
    """Compute average prediction set size."""
    return float(np.mean([len(s) for s in sets]))


def coverage_beta(n_cal: int, alpha: float):
    """
    Return the Beta distribution of realized conditional coverage.

    Under exchangeability, the coverage of a split-conformal predictor
    follows Beta(k, n+1-k) where k = ceil((1-alpha)*(n+1)).

    Parameters
    ----------
    n_cal : int
        Calibration set size.
    alpha : float
        Miscoverage rate.

    Returns
    -------
    dist : scipy.stats.rv_frozen
        Frozen Beta distribution for coverage.
    """
    k = ceil((1.0 - alpha) * (n_cal + 1))
    return beta_dist(k, n_cal + 1 - k)


# ---------------------------------------------------------------------------
# 5. ConformalClassifier wrapper
# ---------------------------------------------------------------------------
@dataclass
class CalibrationResult:
    """Results from conformal calibration."""
    cal_scores: np.ndarray
    qhat: float
    mondrian_qhats: dict[int, float]
    n_cal: int
    alpha: float
    classes: np.ndarray
    cal_y: np.ndarray


class ConformalClassifier:
    """
    Wrapper class for conformal prediction with any sklearn-compatible classifier.

    This class handles the full conformal workflow:
    1. Train the base classifier
    2. Calibrate using held-out data
    3. Generate prediction sets with coverage guarantees

    Parameters
    ----------
    base_model : estimator
        Any classifier with fit() and predict_proba() methods.
    alpha : float, default=0.10
        Miscoverage rate. alpha=0.10 targets 90% coverage.

    Attributes
    ----------
    is_calibrated : bool
        Whether calibrate() has been called.
    calibration_ : CalibrationResult
        Calibration results (after calling calibrate()).

    Example
    -------
    >>> from sklearn.linear_model import LogisticRegression
    >>> cf = ConformalClassifier(LogisticRegression(), alpha=0.10)
    >>> cf.fit(X_train, y_train)
    >>> cf.calibrate(X_cal, y_cal)
    >>> sets = cf.predict_sets(X_test)
    >>> cov = coverage(sets, y_test)  # Should be >= 0.90
    """

    def __init__(self, base_model: Any, alpha: float = 0.10):
        self.base_model = base_model
        self.alpha = alpha
        self.is_calibrated = False
        self.calibration_: CalibrationResult | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConformalClassifier":
        """
        Fit the base classifier on training data.

        Parameters
        ----------
        X : ndarray of shape (n, p)
            Training features.
        y : ndarray of shape (n,)
            Training labels.

        Returns
        -------
        self
        """
        self.base_model.fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def calibrate(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> CalibrationResult:
        """
        Calibrate conformal thresholds on held-out data.

        IMPORTANT: Calibration data must be disjoint from training data
        for the coverage guarantee to hold.

        Parameters
        ----------
        X_cal : ndarray of shape (n, p)
            Calibration features.
        y_cal : ndarray of shape (n,)
            Calibration labels.

        Returns
        -------
        result : CalibrationResult
            Calibration summary including thresholds.
        """
        y_cal = np.asarray(y_cal).astype(int)
        proba = self.base_model.predict_proba(X_cal)

        scores = nonconformity_scores(proba, y_cal)
        qhat = split_conformal_qhat(scores, self.alpha)
        m_qhats = mondrian_qhats(scores, y_cal, self.alpha, self.classes_)

        self.calibration_ = CalibrationResult(
            cal_scores=scores,
            qhat=qhat,
            mondrian_qhats=m_qhats,
            n_cal=len(y_cal),
            alpha=self.alpha,
            classes=self.classes_,
            cal_y=y_cal,
        )
        self.is_calibrated = True
        return self.calibration_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return base model probability predictions."""
        return self.base_model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return base model point predictions."""
        return self.base_model.predict(X)

    def predict_sets(
        self,
        X: np.ndarray,
        method: str = "split",
    ) -> list[frozenset]:
        """
        Generate conformal prediction sets.

        Parameters
        ----------
        X : ndarray of shape (n, p)
            Test features.
        method : {'split', 'mondrian'}
            'split': marginal conformal prediction
            'mondrian': class-conditional conformal prediction

        Returns
        -------
        sets : list of frozenset
            Prediction sets for each test point.

        Raises
        ------
        ValueError
            If calibrate() has not been called.
        """
        if not self.is_calibrated:
            raise ValueError("Must call calibrate() before predict_sets()")

        proba = self.predict_proba(X)

        if method == "split":
            return prediction_sets(proba, self.calibration_.qhat)
        elif method == "mondrian":
            return mondrian_prediction_sets(proba, self.calibration_.mondrian_qhats)
        else:
            raise ValueError(f"Unknown method: {method}")

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        method: str = "split",
    ) -> dict[str, Any]:
        """
        Evaluate conformal predictor on test data.

        Parameters
        ----------
        X_test : ndarray of shape (n, p)
            Test features.
        y_test : ndarray of shape (n,)
            Test labels.
        method : {'split', 'mondrian'}
            Conformal method to evaluate.

        Returns
        -------
        results : dict
            Dictionary containing:
            - 'coverage': marginal coverage
            - 'class_coverage': per-class coverage
            - 'set_sizes': set type distribution
            - 'avg_set_size': average set size
            - 'target_coverage': 1 - alpha
        """
        sets = self.predict_sets(X_test, method=method)
        y_test = np.asarray(y_test).astype(int)

        return {
            "coverage": coverage(sets, y_test),
            "class_coverage": class_conditional_coverage(sets, y_test, self.classes_),
            "set_sizes": set_size_distribution(sets),
            "avg_set_size": average_set_size(sets),
            "target_coverage": 1.0 - self.alpha,
            "method": method,
            "n_test": len(y_test),
        }