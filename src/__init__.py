"""
Conformal Prediction for Intrusion Detection
=============================================

A research project evaluating distribution-free coverage guarantees
for cybersecurity intrusion detection under class imbalance and
potential distribution shift.

Modules:
    conformal: Split-conformal and Mondrian conformal prediction
    validation: Model evaluation and conformal diagnostics
"""

from .conformal import (
    nonconformity_scores,
    split_conformal_qhat,
    prediction_sets,
    mondrian_qhats,
    mondrian_prediction_sets,
    coverage,
    class_conditional_coverage,
    set_size_distribution,
    ConformalClassifier,
)

from .validation import (
    evaluate_classifier,
    conformal_diagnostics,
    coverage_by_alpha,
    plot_coverage_curve,
    plot_set_size_distribution,
    plot_calibration_scores,
)

__version__ = "0.1.0"
