"""Reproduce the study statistics, sensitivity analyses, figures and reports.

Run with --revision RUN --run-all for the complete workflow. Omit --run-all
to rebuild the main report after fitting and verification. All calculations,
report exports and result checks are implemented in this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Resolve the adjacent saved model script or its repository stage.
_script_directory = Path(__file__).resolve().parent
for _directory in (
    _script_directory,
    _script_directory.parent / "prediction_model_development",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_variable] = "1"

# Stable worker-function names for multiprocessing and saved metadata.
if __name__ == "__main__":
    from analyze_results import main

    raise SystemExit(main())


# Statistics

import hashlib
import math
from dataclasses import dataclass
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.metrics import average_precision_score
from sklearn.metrics import brier_score_loss
from sklearn.metrics import roc_auc_score
import argparse
from datetime import datetime
from datetime import timezone
import json
import pandas as pd
from scipy.special import expit
from scipy.special import logit
import re
import shutil
import subprocess
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_curve
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
import time
import joblib
import xgboost as xgb
import prediction_model as fixed
import prediction_model as utility
from matplotlib.backends.backend_pdf import PdfPages
from collections import Counter
import importlib.util
from sklearn.utils.class_weight import compute_sample_weight
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import csv
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import Normalize
import zipfile
import xml.etree.ElementTree as ET
import pymupdf as fitz
from PIL import Image
from docx import Document
from docx.shared import Inches
from docx.shared import Pt
from html import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate
from reportlab.platypus import Paragraph
from reportlab.platypus import Spacer
from reportlab.platypus import PageBreak
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import LongTable
from reportlab.platypus import TableStyle
from scipy.optimize import linprog
import prediction_model as engine
import io
from sklearn.model_selection import RepeatedStratifiedKFold
import prediction_model as base
from collections import defaultdict


STATISTICS_MODALITIES = {
    "Clinical_Only": "Clinical only",
    "T2": "T2-weighted",
    "T2_DWI-ADC": "T2-weighted + DWI/ADC",
    "T2_DWI-ADC_DCE": "T2-weighted + DWI/ADC + DCE",
    "T2_Clinical": "T2-weighted + clinical",
    "T2_DWI-ADC_Clinical": "T2-weighted + DWI/ADC + clinical",
    "T2_DWI-ADC_DCE_Clinical": "T2-weighted + DWI/ADC + DCE + clinical",
}
STATISTICS_ALGORITHMS = {"logistic": "Logistic regression", "xgboost": "XGBoost"}
PATHS = {
    "all_features": "All retained features",
    "compact": "Inner-selected compact models",
}
STATISTICS_COLORS = dict(
    zip(
        STATISTICS_MODALITIES,
        ["#333333", "#009E73", "#E69F00", "#332288", "#56B4E9", "#0072B2", "#CC79A7"],
    )
)
STATISTICS_KEYS = ["modality", "algorithm", "path"]
REQUIRED = STATISTICS_KEYS + [
    "patient_id",
    "y",
    "outer_split",
    "repeat",
    "fold",
    "probability_raw",
    "probability_calibrated",
    "threshold_raw",
    "threshold_calibrated",
    "predicted_raw",
    "predicted_calibrated",
]
STATISTICS_METRICS = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
    "brier": "Brier score",
}
REFERENCES = [
    "Cawley GC, Talbot NLC. On over-fitting in model selection and subsequent selection bias in performance evaluation. J Mach Learn Res. 2010;11:2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html",
    "Collins GS et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. https://www.bmj.com/content/385/bmj-2023-078378",
]
CLINICAL_FEATURES = {
    "Age",
    "PSA_Total",
    "Prostate_Volume",
    "PSA_Density",
    "Weight_(Kg)",
    "Height_(cm)",
}
COMPACT_REFIT_MODES = {
    "penalized_balanced": "Penalized, balanced",
    "unpenalized_balanced": "Unpenalized, balanced",
    "unpenalized_unweighted": "Unpenalized, unweighted",
}
UNRESOLVED_STATUS = "COMPLETE_EXPLORATORY_UNRESOLVED_PROVENANCE"
SOURCE_CAVEAT = "Two duplicated MRI-source pairs (four records) retained; imaging independence unresolved."


@dataclass(frozen=True)
class BuildMode:
    partial: bool = False
    unresolved: bool = False

    def __bool__(self) -> bool:
        return self.partial

    @property
    def status(self) -> str:
        return (
            "PARTIAL_DIAGNOSTIC_ONLY"
            if self.partial
            else UNRESOLVED_STATUS
            if self.unresolved
            else "COMPLETE_INTERNAL_REANALYSIS"
        )


def build_status(mode: bool | BuildMode) -> str:
    return (
        mode.status
        if isinstance(mode, BuildMode)
        else "PARTIAL_DIAGNOSTIC_ONLY"
        if mode
        else "COMPLETE_INTERNAL_REANALYSIS"
    )


def unresolved_mode(mode: bool | BuildMode) -> bool:
    return isinstance(mode, BuildMode) and mode.unresolved


def authorized_mode(audit: dict[str, Any], partial: bool) -> BuildMode:
    status = audit.get("provenance_status")
    permitted = {"verified_for_report", "authorized_exploratory_unresolved_provenance"}
    if not partial and status not in permitted:
        raise ValueError(
            "A complete build requires verified_for_report or authorized_exploratory_unresolved_provenance; other unresolved states permit only --allow-partial"
        )
    return BuildMode(partial, status == "authorized_exploratory_unresolved_provenance")


def statistics_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stratified_weights(y: np.ndarray, n_bootstrap: int, seed: int) -> np.ndarray:
    """Integer patient resampling counts with event/non-event totals fixed."""
    y = np.asarray(y, int)
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_bootstrap, len(y)), dtype=np.int16)
    for value in (0, 1):
        ids = np.flatnonzero(y == value)
        if len(ids) == 0:
            raise ValueError("Both outcomes required for stratified bootstrap")
        weights[:, ids] = rng.multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=n_bootstrap
        )
    return weights


def bootstrap_metrics(
    y: np.ndarray, probability: np.ndarray, weights: np.ndarray
) -> dict[str, np.ndarray]:
    """Vectorized exact weighted ROC AUC, non-interpolated AP and Brier score.

    Tied scores are grouped before AP recall increments; AUC gives ties one-half.
    Integer weights are equivalent to explicitly duplicated bootstrap patients.
    """
    y, probability = np.asarray(y, int), np.asarray(probability, float)
    positive, negative = y == 1, y == 0
    pos_scores, neg_scores = probability[positive], probability[negative]
    comparisons = (pos_scores[:, None] > neg_scores[None, :]).astype(float) + 0.5 * (
        pos_scores[:, None] == neg_scores[None, :]
    )
    wp, wn = weights[:, positive].astype(float), weights[:, negative].astype(float)
    auc = np.sum((wp @ comparisons) * wn, axis=1) / (wp.sum(1) * wn.sum(1))
    order = np.argsort(-probability, kind="stable")
    sorted_p, sorted_y = probability[order], y[order]
    sorted_w = weights[:, order]
    endpoints = np.r_[np.flatnonzero(np.diff(sorted_p) != 0), len(y) - 1]
    tp = np.cumsum(sorted_w * sorted_y, axis=1)[:, endpoints]
    total = np.cumsum(sorted_w, axis=1)[:, endpoints]
    precision = np.divide(
        tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0
    )
    recall_increment = (
        np.diff(np.c_[np.zeros(len(weights)), tp], axis=1) / wp.sum(1)[:, None]
    )
    ap = np.sum(recall_increment * precision, axis=1)
    brier = (weights @ ((probability - y) ** 2)) / weights.sum(1)
    return {"roc_auc": auc, "average_precision": ap, "brier": brier}


def metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, int)
    return {
        "roc_auc": float(roc_auc_score(y, probability))
        if len(np.unique(y)) == 2
        else float("nan"),
        "average_precision": float(average_precision_score(y, probability))
        if y.sum()
        else float("nan"),
        "brier": float(brier_score_loss(y, probability)),
    }


def delong_paired(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Placement-value DeLong covariance; conditional on frozen predictions."""
    y = np.asarray(y, int)
    npos, nneg = np.sum(y == 1), np.sum(y == 0)
    if min(npos, nneg) < 2:
        return {"delong_p": np.nan, "delong_se": np.nan}
    vpos, vneg = [], []
    for p in (a, b):
        positive, negative = p[y == 1], p[y == 0]
        placement = (positive[:, None] > negative[None, :]).astype(float) + 0.5 * (
            positive[:, None] == negative[None, :]
        )
        vpos.append(placement.mean(1))
        vneg.append(placement.mean(0))
    covariance = np.cov(vpos, ddof=1) / npos + np.cov(vneg, ddof=1) / nneg
    variance = float(np.array([1.0, -1.0]) @ covariance @ np.array([1.0, -1.0]))
    delta = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    if variance <= 1e-15:
        return {"delong_p": 1.0 if abs(delta) < 1e-12 else np.nan, "delong_se": 0.0}
    return {
        "delong_p": float(2 * norm.sf(abs(delta) / math.sqrt(variance))),
        "delong_se": math.sqrt(variance),
    }


def statistics_save_figure(
    fig: plt.Figure, output_dir: Path, name: str, partial: bool
) -> None:
    if partial:
        fig.text(
            0.5,
            0.01,
            "PARTIAL RUN — DIAGNOSTIC ONLY — NOT FOR PUBLICATION",
            ha="center",
            color="#B42318",
            fontsize=10,
            weight="bold",
        )
    elif unresolved_mode(partial):
        fig.text(
            0.5,
            0.018,
            "Exploratory reanalysis — source duplication retained",
            ha="center",
            color="#9A3412",
            fontsize=7,
            weight="bold",
        )
        fig.text(0.5, 0.003, SOURCE_CAVEAT, ha="center", color="#9A3412", fontsize=7)
    else:
        fig.text(
            0.5,
            0.005,
            "Nested cross-validation; internal reanalysis after prior cohort exploration",
            ha="center",
            color="#475467",
            fontsize=7,
        )
    for extension in ("svg", "pdf", "png"):
        metadata = {
            "Subject" if extension == "pdf" else "Description": build_status(partial)
            + (": " + SOURCE_CAVEAT if unresolved_mode(partial) else "")
        }
        fig.savefig(
            output_dir / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
            metadata=metadata,
        )
    plt.close(fig)


# Clinical


EPS = 1e-6
CLINICAL_SCOPE = (
    "exploratory_conditional_fixed_selected_predictions_not_external_validation"
)
BOOT_SCOPE = (
    "ordinary_paired_record_bootstrap_omits_retraining_selection_and_source_dependence"
)
THRESHOLDS = np.arange(1, 51, dtype=float) / 100
REPORT_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50]


def clinical_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clinical_prepare_plan(root):
    """Freeze the completed original-MICE rerun before diagnostic assessment."""
    root = Path(root).resolve()
    config = json.loads((root / "protocol.json").read_text())
    if config.get("missing_data_policy") != "fixed_completed_mice":
        raise ValueError(
            "Clinical assessment requires the current original-MICE protocol"
        )
    required = [
        "protocol.json",
        "data/Clinical_Only.csv",
        "source/clinical_imputation_1.csv",
        "audit/original_mice_inputs.json",
        "results/predictions.csv",
        "results/candidate_statuses.csv",
        "results/outer_splits.json",
        "results/all_feature_control_predictions.csv",
        "results/aggregation_manifest.json",
        "code/prediction_model.py",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError("Primary rerun is incomplete; missing " + ", ".join(missing))
    aggregation = json.loads((root / "results/aggregation_manifest.json").read_text())
    expected = (
        len(config["modalities"]) * config["outer_folds"] * config["outer_repeats"]
    )
    if len(aggregation["completed_checkpoints"]) != expected:
        raise ValueError("Primary rerun has incomplete outer checkpoint coverage")
    primary = (
        pd.read_csv(root / "data/Clinical_Only.csv", float_precision="round_trip")
        .set_index("patient_id")
        .sort_index()
    )
    completed = (
        pd.read_csv(
            root / "source/clinical_imputation_1.csv", float_precision="round_trip"
        )
        .set_index("patient_id")
        .sort_index()
    )
    pd.testing.assert_frame_equal(primary, completed, check_exact=True)
    if (
        len(primary) != 100
        or int(primary.y.sum()) != 15
        or not np.isfinite(primary.to_numpy(float)).all()
    ):
        raise ValueError("Primary completed clinical cohort differs")
    controls = pd.read_csv(
        root / "results/all_feature_control_predictions.csv",
        usecols=["modality", "algorithm", "patient_id", "repeat"],
    )
    grouped = controls.groupby(["modality", "algorithm"])
    if (
        len(grouped) != 14
        or not grouped.size().eq(500).all()
        or controls.duplicated(["modality", "algorithm", "patient_id", "repeat"]).any()
    ):
        raise ValueError(
            "New all-feature controls have incomplete repeated prediction coverage"
        )
    hashes = {name: clinical_sha(root / name) for name in required}
    path = root / "audit/clinical_utility_plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("protected_input_sha256") == hashes:
            return old
        if (root / "audit/clinical_utility_results.json").exists():
            raise ValueError(
                "Cannot replace the clinical assessment plan after outputs exist"
            )
    evidence = json.loads((root / "audit/original_mice_inputs.json").read_text())
    plan = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        analysis_type="posthoc_exploratory_fixed_prediction_assessment",
        model_selection="current_original_MICE_primary_best_observed_per_pool_algorithm_plus_primary_references",
        probability="arithmetic_mean_of_five_raw_heldout_probabilities_per_patient_from_current_rerun",
        no_recalibration_applied=True,
        threshold_grid=[i / 100 for i in range(1, 51)],
        reported_thresholds=REPORT_THRESHOLDS,
        thresholds_interpretation="illustrative_not_clinically_validated_or_optimized",
        bootstrap_samples=5000,
        bootstrap_seed=20261018,
        bootstrap_unit="ordinary_paired_patient_resampling_same_counts_all_models",
        interval_scope="conditional_fixed_selected_predictions_omits_model_development_selection_source_dependence_and_imputation_uncertainty",
        calibration_intercept="unweighted_logistic_intercept_with_logit_prediction_offset_slope_fixed_one",
        calibration_slope="unweighted_joint_intercept_and_slope_regression_on_logit_prediction",
        calibration_curves=[
            "two_parameter_logistic",
            "exploratory_three_knot_restricted_cubic_spline_on_logit_prediction",
        ],
        spline_knot_quantiles=[0.1, 0.5, 0.9],
        calibration_bins=5,
        logit_clipping_epsilon=EPS,
        threshold_decision="recommend_biopsy_if_raw_probability_greater_than_or_equal_to_threshold",
        missing_data_policy="fixed_completed_mice",
        primary_completed_dataset=1,
        imputation_scope="whole_dataset_outcome_informed_before_cross_validation",
        controls="newly_refitted_original_MICE_all_feature_controls",
        previous_revision_preserved=evidence["previous_revision"],
        protected_input_sha256=hashes,
    )
    path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return plan


def checked_arrays(y, probability):
    y, probability = np.asarray(y, dtype=float), np.asarray(probability, dtype=float)
    if y.ndim != 1 or probability.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty, aligned one-dimensional arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(probability).all():
        raise ValueError("Invalid outcomes or nonfinite probabilities")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1]")
    return y, probability


def wilson_interval(successes, n):
    if n == 0:
        return np.nan, np.nan
    z = 1.959963984540054
    rate, denominator = successes / n, 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _fit_many(design, y, counts, offset=None, eligible=None):
    """Unpenalized binomial MLE, batched over bootstrap frequency weights.

    Damped Newton steps; singular, separated, extreme or unconverged fits are
    unavailable. There is no penalized or finite-coefficient fallback.
    """
    X, y, w = np.asarray(design, float), np.asarray(y, float), np.asarray(counts, float)
    b, n = w.shape
    offset = np.zeros(n) if offset is None else np.asarray(offset, float)
    total, events = w.sum(axis=1), w @ y
    active = (events > 0) & (events < total)
    if eligible is not None:
        active &= eligible
    coefficients = np.zeros((b, X.shape[1]))
    coefficients[:, 0] = (
        logit(np.clip(events / total, EPS, 1 - EPS)) - (w @ offset) / total
    )
    success = np.zeros(b, bool)
    for _ in range(100):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        c, weights = coefficients[ids], w[ids]
        eta = c @ X.T + offset
        p = expit(eta)
        gradient = (weights * (y - p)) @ X
        information = np.einsum("bn,ni,nj->bij", weights * p * (1 - p), X, X)
        eigen = np.linalg.eigvalsh(information)
        good = (eigen[:, 0] > 1e-9) & (np.max(np.abs(c), axis=1) < 40)
        active[ids[~good]] = False
        if not good.any():
            continue
        ids, c, weights, eta, gradient, information = (
            value[good] for value in (ids, c, weights, eta, gradient, information)
        )
        step = np.linalg.solve(information, gradient[..., None])[..., 0]
        step *= np.minimum(1.0, 5.0 / np.maximum(np.max(np.abs(step), axis=1), 1e-30))[
            :, None
        ]
        old_loss = np.sum(weights * (np.logaddexp(0.0, eta) - y * eta), axis=1)
        trial = c + step
        for _ in range(20):
            trial_eta = trial @ X.T + offset
            loss = np.sum(
                weights * (np.logaddexp(0.0, trial_eta) - y * trial_eta), axis=1
            )
            worse = loss > old_loss + 1e-10
            if not worse.any():
                break
            step[worse] *= 0.5
            trial[worse] = c[worse] + step[worse]
        coefficients[ids] = trial
        done = (np.max(np.abs(gradient), axis=1) < 1e-7) & (
            np.max(np.abs(step), axis=1) < 1e-6
        )
        success[ids[done]] = True
        active[ids[done]] = False
    coefficients[~success] = np.nan
    return coefficients, success


def _joint_eligible(y, x, counts):
    present = counts > 0
    positive, negative = present & (y == 1), present & (y == 0)
    min_pos = np.min(np.where(positive, x, np.inf), axis=1)
    max_pos = np.max(np.where(positive, x, -np.inf), axis=1)
    min_neg = np.min(np.where(negative, x, np.inf), axis=1)
    max_neg = np.max(np.where(negative, x, -np.inf), axis=1)
    # Complete/quasi-complete separation in a one-dimensional score predictor.
    separated = (min_pos >= max_neg) | (min_neg >= max_pos)
    varying = np.max(np.where(present, x, -np.inf), axis=1) > np.min(
        np.where(present, x, np.inf), axis=1
    )
    return varying & ~separated


def _calibration_fits(y, p, counts):
    x = logit(np.clip(p, EPS, 1 - EPS))
    citl, ok_citl = _fit_many(np.ones((len(y), 1)), y, counts, offset=x)
    joint, ok_joint = _fit_many(
        np.column_stack([np.ones(len(y)), x]),
        y,
        counts,
        eligible=_joint_eligible(y, x, counts),
    )
    return citl[:, 0], joint, ok_citl, ok_joint


def calibration_estimates(y, probability):
    y, p = checked_arrays(y, probability)
    citl, joint, ok_citl, ok_joint = _calibration_fits(y, p, np.ones((1, len(y))))
    return dict(
        n=len(y),
        events=int(y.sum()),
        mean_predicted_risk=float(p.mean()),
        observed_prevalence=float(y.mean()),
        observed_expected_ratio=float(y.sum() / p.sum()) if p.sum() else np.nan,
        calibration_intercept=float(citl[0]),
        calibration_intercept_joint=float(joint[0, 0]),
        calibration_slope=float(joint[0, 1]),
        status_citl="complete" if ok_citl[0] else "not_estimable",
        status_joint="complete" if ok_joint[0] else "not_estimable",
        logit_clipped_n=int(((p < EPS) | (p > 1 - EPS)).sum()),
    )


def threshold_metrics(y, probability, threshold):
    y, p = checked_arrays(y, probability)
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between zero and one")
    positive = p >= threshold
    tp, fp = int(np.sum(positive & (y == 1))), int(np.sum(positive & (y == 0)))
    tn, fn = int(np.sum(~positive & (y == 0))), int(np.sum(~positive & (y == 1)))
    n, events, odds = len(y), int(y.sum()), threshold / (1 - threshold)
    result = dict(
        threshold=float(threshold),
        n=n,
        events=events,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        biopsies_recommended_n=tp + fp,
        biopsies_deferred_n=tn + fn,
        biopsies_deferred_pct=100 * (tn + fn) / n,
        non_cspca_biopsies_deferred_n=tn,
        cspca_missed_n=fn,
        cspca_missed_pct=100 * fn / events if events else np.nan,
        net_benefit=tp / n - fp / n * odds,
        net_benefit_all=events / n - (n - events) / n * odds,
        net_benefit_none=0.0,
    )
    result["net_interventions_avoided_per100"] = (
        100 * (result["net_benefit"] - result["net_benefit_all"]) / odds
    )
    for name, num, den in [
        ("sensitivity", tp, tp + fn),
        ("specificity", tn, tn + fp),
        ("ppv", tp, tp + fp),
        ("npv", tn, tn + fn),
    ]:
        result[name] = num / den if den else np.nan
        result[name + "_low"], result[name + "_high"] = wilson_interval(num, den)
    return result


def _interval(values):
    values = np.asarray(values)
    if not np.isfinite(values).any():
        missing = np.full(values.shape[1:], np.nan) if values.ndim > 1 else np.nan
        return missing, np.copy(missing) if values.ndim > 1 else missing
    return tuple(np.nanquantile(values, [0.025, 0.975], axis=0))


def _spline_design(x, reference, knots):
    a, b, c = knots

    def nonlinear(z):
        return (
            np.maximum(z - a, 0) ** 3
            - np.maximum(z - b, 0) ** 3 * (c - a) / (c - b)
            + np.maximum(z - c, 0) ** 3 * (b - a) / (c - b)
        ) / (c - a) ** 2

    h, hr = nonlinear(x), nonlinear(reference)
    return np.column_stack(
        [
            np.ones(len(x)),
            (x - reference.mean()) / reference.std(),
            (h - hr.mean()) / hr.std(),
        ]
    )


def calibration_curves(y, p, counts, model_id):
    x = logit(np.clip(p, EPS, 1 - EPS))
    grid = np.linspace(
        np.clip(p.min(), EPS, 1 - EPS), np.clip(p.max(), EPS, 1 - EPS), 101
    )
    gx = logit(grid)
    all_counts = np.vstack([np.ones(len(y)), counts])
    _, joint, _, ok_joint = _calibration_fits(y, p, all_counts)
    rows, metadata = (
        [],
        {"spline_bootstrap_valid": 0, "spline_bootstrap_failed": len(counts)},
    )
    pred = expit(joint[:, :1] + joint[:, 1:2] * gx)
    low, high = _interval(pred[1:])
    for i, value in enumerate(grid):
        rows.append(
            dict(
                model_id=model_id,
                curve="logistic",
                predicted_probability=value,
                observed_probability=pred[0, i],
                low=low[i],
                high=high[i],
                bootstrap_valid=int(ok_joint[1:].sum()),
            )
        )
    knots = np.quantile(x, [0.1, 0.5, 0.9])
    spline_ok = len(np.unique(knots)) == 3 and np.std(x) > 0
    metadata["spline_knots_logit"] = knots.tolist()
    if spline_ok:
        X = _spline_design(x, x, knots)
        if np.isfinite(X).all() and np.linalg.matrix_rank(X) == 3:
            coef, valid = _fit_many(
                X, y, all_counts, eligible=_joint_eligible(y, x, all_counts)
            )
            pred = expit(coef @ _spline_design(gx, x, knots).T)
            low, high = _interval(pred[1:])
            for i, value in enumerate(grid):
                rows.append(
                    dict(
                        model_id=model_id,
                        curve="restricted_cubic_spline_3knots",
                        predicted_probability=value,
                        observed_probability=pred[0, i],
                        low=low[i],
                        high=high[i],
                        bootstrap_valid=int(valid[1:].sum()),
                    )
                )
            metadata.update(
                spline_status="complete" if valid[0] else "not_estimable",
                spline_bootstrap_valid=int(valid[1:].sum()),
                spline_bootstrap_failed=int((~valid[1:]).sum()),
            )
        else:
            metadata["spline_status"] = "not_estimable_rank_or_scale"
    else:
        metadata["spline_status"] = "not_estimable_knots"
    return rows, metadata


def _select_targets(output):
    tables = output / "tables"
    best = pd.read_csv(tables / "best_observed_k_registry.csv")
    top = pd.read_csv(tables / "top_model_vs_best_clinical.csv").iloc[0]
    matched = pd.read_csv(tables / "top_combined_vs_clinical.csv").iloc[0]
    original = pd.read_csv(tables / "original_final_fit_best_observed_k.csv")
    original = (
        original[original.modality.str.endswith("_Clinical")]
        .sort_values(
            ["roc_auc", "average_precision", "brier", "candidate_label"],
            ascending=[False, False, True, True],
        )
        .iloc[0]
    )
    wanted = [
        (r.modality, r.candidate_id, "best_by_pool_and_algorithm")
        for r in best.itertuples()
    ]
    wanted += [
        (top.modality, top.candidate_id, "primary_combined"),
        ("Clinical_Only", top.clinical_candidate_id, "primary_clinical"),
        ("Clinical_Only", matched.clinical_candidate_id, "same_k_clinical"),
        (
            original.modality,
            original.candidate_id,
            "original_unweighted_combined_reference",
        ),
    ]
    registry = pd.read_csv(tables / "all_candidate_performance.csv").set_index(
        ["modality", "candidate_id"]
    )
    rows = {}
    for modality, candidate, role in wanted:
        key = modality + "|" + candidate
        if key not in rows:
            r = registry.loc[(modality, candidate)]
            if r.status != "complete":
                raise ValueError("Clinical utility target is unavailable")
            rows[key] = dict(
                model_id=key,
                modality=modality,
                candidate_id=candidate,
                algorithm=r.algorithm,
                requested_k=int(r.requested_k),
                refit_mode=r.refit_mode,
                roles=[],
            )
        rows[key]["roles"].append(role)
    for r in rows.values():
        r["roles"] = "|".join(r["roles"])
        pool = (
            r["modality"]
            .replace("_Clinical", " + clinical")
            .replace("Clinical_Only", "Clinical only")
            .replace("_", " + ")
        )
        r["label"] = (
            f"{pool} | {'LR' if r['algorithm'] == 'logistic' else 'XGBoost'} | k={r['requested_k']}"
        )
        if r["refit_mode"] == "unpenalized_unweighted":
            r["label"] += " | unweighted"
    return pd.DataFrame(rows.values())


def _save_figure(fig, output, name):
    fig.text(
        0.01,
        0.008,
        "Exploratory fixed-prediction assessment; conditional uncertainty; source independence unresolved",
        fontsize=7,
        color="#7c2d12",
    )
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(
            output / "figures" / f"{name}.{suffix}", dpi=220, bbox_inches="tight"
        )
    plt.close(fig)


def _primary_model_label(row):
    """Use the selected procedure metadata, never a previous revision's winner."""
    pool = "Combined" if "primary_combined" in row.roles else "Clinical"
    algorithm = {"logistic": "LR", "xgboost": "XGBoost"}[row.algorithm]
    return f"{pool} {algorithm}, k={int(row.requested_k)}"


def plot_outputs(output, targets, predictions, curves, points, dca, thresholds):
    captions = {}
    primary = targets[targets.roles.str.contains("primary_combined|primary_clinical")]
    panels = [("calibration_primary_comparison", primary, 2)]
    panels.extend(
        (f"calibration_evaluated_models_{i // 4 + 1}", targets.iloc[i : i + 4], 2)
        for i in range(0, len(targets), 4)
    )
    for name, chosen, ncols in panels:
        nrows = (len(chosen) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(6 * ncols, 4.8 * nrows), squeeze=False
        )
        for ax, row in zip(axes.flat, chosen.itertuples()):
            ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", label="Ideal")
            for kind, color, label in [
                ("logistic", "#2166ac", "Logistic calibration"),
                (
                    "restricted_cubic_spline_3knots",
                    "#d97706",
                    "3-knot spline (exploratory)",
                ),
            ]:
                c = curves[(curves.model_id == row.model_id) & (curves.curve == kind)]
                if len(c):
                    ax.plot(
                        c.predicted_probability,
                        c.observed_probability,
                        color=color,
                        label=label,
                    )
                    ax.fill_between(
                        c.predicted_probability, c.low, c.high, color=color, alpha=0.10
                    )
            b = points[points.model_id == row.model_id]
            ax.errorbar(
                b.mean_predicted_probability,
                b.observed_fraction,
                yerr=[b.observed_fraction - b.low, b.high - b.observed_fraction],
                fmt="o",
                color="#172554",
                markersize=4,
                label="Quantile groups (Wilson CI)",
            )
            p = predictions[predictions.model_id == row.model_id]
            ax.plot(
                p[p.y == 0].probability_raw,
                np.full((p.y == 0).sum(), 0.015),
                "|",
                color="#94a3b8",
                alpha=0.7,
            )
            ax.plot(
                p[p.y == 1].probability_raw,
                np.full((p.y == 1).sum(), 0.035),
                "|",
                color="#b91c1c",
                alpha=0.7,
            )
            ax.set(
                xlim=(0, 1),
                ylim=(0, 1),
                xlabel="Raw mean out-of-fold probability",
                ylabel="Observed csPCa probability",
                title=row.label,
            )
            ax.legend(fontsize=7, loc="upper left")
        for ax in list(axes.flat)[len(chosen) :]:
            ax.axis("off")
        fig.tight_layout(rect=(0, 0.025, 1, 1))
        _save_figure(fig, output, name)
        captions[name] = (
            "Calibration assessment of unchanged repeat-averaged raw probabilities. Diagonal indicates ideal calibration. Logistic curves estimate a free intercept and slope; the exploratory restricted cubic spline uses three fixed score-quantile knots. Shading is a pointwise conditional 95% ordinary record-bootstrap band, not independent validation. Quantile groups show Wilson intervals; bottom rugs distinguish records without and with csPCa. Sparse outcomes limit both curve forms; failed bootstrap fits are counted in the calibration table."
        )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#2166ac", "#d97706"]
    for color, row in zip(colors, primary.itertuples()):
        d = dca[dca.model_id == row.model_id]
        short = _primary_model_label(row)
        axes[0].plot(d.threshold, d.net_benefit, color=color, label=short)
        axes[0].fill_between(
            d.threshold, d.net_benefit_low, d.net_benefit_high, color=color, alpha=0.13
        )
    d = dca[dca.model_id == primary.iloc[0].model_id]
    axes[0].plot(
        d.threshold, d.net_benefit_all, "--", color="#475569", label="Biopsy all"
    )
    axes[0].axhline(0, color="black", linestyle=":", label="Biopsy none")
    combined = dca[
        dca.model_id
        == targets[targets.roles.str.contains("primary_combined")].iloc[0].model_id
    ]
    axes[1].plot(
        combined.threshold, combined.delta_net_benefit_vs_clinical, color="#2166ac"
    )
    axes[1].fill_between(
        combined.threshold,
        combined.delta_net_benefit_vs_clinical_low,
        combined.delta_net_benefit_vs_clinical_high,
        color="#2166ac",
        alpha=0.18,
    )
    axes[1].axhline(0, color="black", linestyle=":")
    axes[0].set(
        title="Hypothetical biopsy decisions",
        ylabel="Net benefit",
        xlabel="Illustrative threshold",
    )
    axes[1].set(
        title="Combined minus clinical model",
        ylabel="Paired difference in net benefit",
        xlabel="Illustrative threshold",
    )
    axes[0].legend(fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save_figure(fig, output, "decision_curve_primary_comparison")
    captions["decision_curve_primary_comparison"] = (
        "Decision curves for unchanged raw model probabilities over a fixed illustrative 1–50% threshold range. Net benefit is TP/N − FP/N × threshold/(1−threshold); reference policies biopsy everyone or no one. Shaded bands are pointwise conditional 95% paired record-bootstrap intervals. The right panel shows the paired difference from clinical-only. These raw class-weighted scores are not assumed calibrated risks; no optimal or clinically validated threshold is selected."
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for color, row in zip(colors, primary.itertuples()):
        d = dca[dca.model_id == row.model_id]
        short = _primary_model_label(row)
        axes[0].step(
            d.threshold, d.biopsies_deferred_pct, where="post", label=short, color=color
        )
        axes[1].step(
            d.threshold, d.cspca_missed_n, where="post", label=short, color=color
        )
    axes[0].set(
        ylabel="Hypothetical biopsies deferred (%)",
        xlabel="Illustrative threshold",
        ylim=(0, 100),
    )
    axes[1].set(
        ylabel="csPCa cases missed (of 15)",
        xlabel="Illustrative threshold",
        ylim=(0, 15),
        yticks=range(0, 16, 3),
    )
    for ax in axes:
        ax.legend(fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save_figure(fig, output, "biopsy_deferral_and_missed_cspca")
    captions["biopsy_deferral_and_missed_cspca"] = (
        "Hypothetical biopsy deferral (TN+FN) and missed csPCa (FN of 15) for the same fixed threshold policies. These counts are distinct from net-benefit-equivalent interventions avoided. They do not measure actual changes in care or establish an acceptable missed-cancer rate. Full sensitivity, specificity, PPV and NPV with Wilson intervals are provided in clinical_thresholds."
    )
    for name in captions:
        captions[name] += (
            " Model labels identify candidate predictor pools; individual fitted subsets need not contain both clinical variables and deep MRI features."
        )
    return captions


def build_clinical_utility(root, output, bootstrap=5000, seed=20261018, mode=None):
    root, output = Path(root), Path(output)
    plan_path = root / "audit/clinical_utility_plan.json"
    plan = json.loads(plan_path.read_text())
    if bootstrap != plan["bootstrap_samples"] or seed != plan["bootstrap_seed"]:
        raise ValueError(
            "Clinical assessment bootstrap settings differ from the frozen plan"
        )
    for name, digest in plan["protected_input_sha256"].items():
        if clinical_sha(root / name) != digest:
            raise ValueError(f"Protected model input/output changed: {name}")
    targets = _select_targets(output)
    averaged = pd.read_csv(
        output / "curves/patient_averaged_predictions.csv", float_precision="round_trip"
    )
    selected = averaged.merge(
        targets[["model_id", "modality", "candidate_id"]],
        on=["modality", "candidate_id"],
        validate="many_to_one",
    )
    if selected.duplicated(["model_id", "patient_id"]).any():
        raise ValueError("Duplicate averaged prediction")
    cohort = pd.read_csv(root / "data/Clinical_Only.csv").sort_values("patient_id")
    ids, y = cohort.patient_id.tolist(), cohort.y.to_numpy(float)
    if len(ids) != 100 or y.sum() != 15:
        raise ValueError("Unexpected evaluation cohort")
    for model_id, g in selected.groupby("model_id"):
        g = g.set_index("patient_id").reindex(ids)
        if (
            len(g) != 100
            or g.probability_raw.isna().any()
            or not np.array_equal(g.y, y)
        ):
            raise ValueError("Prediction/label alignment differs")
        if not g.n_predictions.eq(5).all():
            raise ValueError("Exactly five predictions per record required")
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(
        len(y), np.full(len(y), 1 / len(y)), size=bootstrap
    ).astype(float)
    boot_n = counts.sum(axis=1)
    boot_events = counts @ y
    clinical_id = (
        targets[targets.roles.str.contains("primary_clinical")].iloc[0].model_id
    )
    clinical_p = (
        selected[selected.model_id == clinical_id]
        .set_index("patient_id")
        .loc[ids]
        .probability_raw.to_numpy()
    )
    clinical_decisions = clinical_p[:, None] >= THRESHOLDS
    clinical_nb = (
        counts @ (clinical_decisions * y[:, None])
        - counts
        @ (clinical_decisions * (1 - y[:, None]))
        * (THRESHOLDS / (1 - THRESHOLDS))
    ) / boot_n[:, None]
    summary, curve_rows, bin_rows, decision_rows, repeat_rows = [], [], [], [], []
    raw = pd.read_csv(
        root / "results/predictions.csv",
        usecols=[
            "patient_id",
            "y",
            "modality",
            "candidate_id",
            "repeat",
            "probability_raw",
        ],
        float_precision="round_trip",
    )
    for target in targets.to_dict("records"):
        model_id = target["model_id"]
        p = (
            selected[selected.model_id == model_id]
            .set_index("patient_id")
            .loc[ids]
            .probability_raw.to_numpy()
        )
        point = calibration_estimates(y, p)
        point.update(
            model_id=model_id,
            label=target["label"],
            roc_auc=roc_auc_score(y, p),
            average_precision=average_precision_score(y, p),
            brier=brier_score_loss(y, p),
        )
        citl, joint, ok_citl, ok_joint = _calibration_fits(y, p, counts)
        for name, values in [
            ("calibration_intercept", citl),
            ("calibration_intercept_joint", joint[:, 0]),
            ("calibration_slope", joint[:, 1]),
            ("mean_predicted_risk", counts @ p / boot_n),
            ("observed_prevalence", boot_events / boot_n),
        ]:
            point[name + "_low"], point[name + "_high"] = _interval(values)
        point.update(
            bootstrap_samples=bootstrap,
            bootstrap_citl_valid=int(ok_citl.sum()),
            bootstrap_citl_failed=int((~ok_citl).sum()),
            bootstrap_joint_valid=int(ok_joint.sum()),
            bootstrap_joint_failed=int((~ok_joint).sum()),
            interval_scope=BOOT_SCOPE,
        )
        curves, curve_meta = calibration_curves(y, p, counts, model_id)
        curve_rows.extend(curves)
        point.update(
            {
                k: json.dumps(v) if isinstance(v, list) else v
                for k, v in curve_meta.items()
            }
        )
        summary.append(point)
        bins = pd.qcut(p, 5, labels=False, duplicates="drop")
        if np.all(pd.isna(bins)):
            bins = np.zeros(len(p))
        for group in np.unique(bins):
            mask = bins == group
            n = int(mask.sum())
            events = int(y[mask].sum())
            low, high = wilson_interval(events, n)
            bin_rows.append(
                dict(
                    model_id=model_id,
                    bin=int(group) + 1,
                    n=n,
                    events=events,
                    mean_predicted_probability=p[mask].mean(),
                    observed_fraction=events / n,
                    low=low,
                    high=high,
                )
            )
        decisions = p[:, None] >= THRESHOLDS
        boot_tp = counts @ (decisions * y[:, None])
        boot_fp = counts @ (decisions * (1 - y[:, None]))
        odds = THRESHOLDS / (1 - THRESHOLDS)
        boot_nb = (boot_tp - boot_fp * odds) / boot_n[:, None]
        boot_all = (
            boot_events[:, None] - (boot_n - boot_events)[:, None] * odds
        ) / boot_n[:, None]
        for index, t in enumerate(THRESHOLDS):
            record = threshold_metrics(y, p, t)
            record.update(
                model_id=model_id,
                label=target["label"],
                clinical_reference_model_id=clinical_id,
            )
            ref = threshold_metrics(y, clinical_p, t)
            record["delta_net_benefit_vs_clinical"] = (
                record["net_benefit"] - ref["net_benefit"]
            )
            record["delta_net_benefit_vs_all"] = (
                record["net_benefit"] - record["net_benefit_all"]
            )
            for name, values in [
                ("net_benefit", boot_nb[:, index]),
                ("net_benefit_all", boot_all[:, index]),
                (
                    "delta_net_benefit_vs_clinical",
                    boot_nb[:, index] - clinical_nb[:, index],
                ),
                ("delta_net_benefit_vs_all", boot_nb[:, index] - boot_all[:, index]),
                (
                    "net_interventions_avoided_per100",
                    100 * (boot_nb[:, index] - boot_all[:, index]) / odds[index],
                ),
            ]:
                record[name + "_low"], record[name + "_high"] = _interval(values)
            record.update(bootstrap_samples=bootstrap, interval_scope=BOOT_SCOPE)
            decision_rows.append(record)
        subset = raw[
            (raw.modality == target["modality"])
            & (raw.candidate_id == target["candidate_id"])
        ]
        if len(subset) != 500 or subset.duplicated(["patient_id", "repeat"]).any():
            raise ValueError("Incomplete repeat prediction coverage")
        for repeat, g in subset.groupby("repeat"):
            row = calibration_estimates(g.y, g.probability_raw)
            row.update(
                model_id=model_id,
                repeat=int(repeat),
                brier=brier_score_loss(g.y, g.probability_raw),
            )
            repeat_rows.append(row)
    calibration = pd.DataFrame(summary)
    curves = pd.DataFrame(curve_rows)
    points = pd.DataFrame(bin_rows)
    dca = pd.DataFrame(decision_rows)
    threshold = dca[dca.threshold.isin(REPORT_THRESHOLDS)].copy()
    tables = {
        "clinical_utility_targets": targets,
        "calibration_summary": calibration,
        "calibration_repeat_summary": pd.DataFrame(repeat_rows),
        "calibration_points": points,
        "decision_curve_summary": dca,
        "clinical_thresholds": threshold,
    }
    curve_tables = {
        "calibration_curves": curves,
        "clinical_utility_predictions": selected,
    }
    for folder, frames in [("tables", tables), ("curves", curve_tables)]:
        (output / folder).mkdir(parents=True, exist_ok=True)
        for name, frame in frames.items():
            frame["analysis_scope"] = CLINICAL_SCOPE
            frame.to_csv(
                output / folder / f"{name}.csv", index=False, float_format="%.17g"
            )
    (output / "figures").mkdir(exist_ok=True)
    (output / "reports").mkdir(exist_ok=True)
    captions = plot_outputs(output, targets, selected, curves, points, dca, threshold)
    primary_id = (
        targets[targets.roles.str.contains("primary_combined")].iloc[0].model_id
    )
    a = calibration.set_index("model_id").loc[primary_id]
    b = calibration.set_index("model_id").loc[clinical_id]
    methods = (
        f"Post hoc exploratory calibration and clinical decision analyses used the unchanged mean of five raw held-out probabilities per record for {len(targets)} previously selected candidates and reference models. No classifier was refitted, no predictions were recalibrated, and no clinical threshold was optimized. Calibration-in-the-large was estimated by an unweighted logistic intercept with logit(prediction) as an offset (slope fixed at one). Calibration slope and its accompanying intercept were estimated jointly in a separate unweighted regression. Predicted probabilities were clipped to [10^-6, 1-10^-6] only for logit-based diagnostics; raw probabilities were retained for all threshold and performance calculations. Calibration plots show logistic curves, exploratory restricted cubic splines with three knots at the 10th, 50th and 90th percentiles of logit predictions, five quantile groups with Wilson intervals, and prediction distributions. Spline knots were held fixed during bootstrap resampling.\n\n"
        f"Net benefit was calculated as TP/N - FP/N x t/(1-t), with biopsy-all and biopsy-none references and paired differences from the best clinical model. Fixed illustrative thresholds ranged from 1% to 50%; detailed tables use 5%, 10%, 15%, 20%, 25%, 30% and 50%. A biopsy recommendation was defined by raw probability >= threshold. Hypothetical biopsy deferral was TN+FN; missed csPCa was FN out of 15 cases. Net-benefit-equivalent interventions avoided per 100 were 100 x (NB_model-NB_all) x (1-t)/t and were kept distinct from actual negative-decision counts. Sensitivity, specificity, PPV and NPV use Wilson intervals. Calibration and decision-curve intervals used {bootstrap:,} ordinary paired record-bootstrap samples (seed {seed}), with the same sampled records across models and recalculated bootstrap prevalence. Intervals are conditional and curve bands pointwise; model redevelopment, selection and source dependence were not resampled. Failed calibration bootstrap fits are explicitly counted."
    )
    results = f"For the highlighted combined model, mean predicted probability was {a.mean_predicted_risk:.3f} versus observed prevalence 0.150; calibration-in-the-large was {a.calibration_intercept:.3f} (conditional 95% interval {a.calibration_intercept_low:.3f} to {a.calibration_intercept_high:.3f}) and calibration slope was {a.calibration_slope:.3f} ({a.calibration_slope_low:.3f} to {a.calibration_slope_high:.3f}). For the best clinical model, the corresponding mean probability, calibration-in-the-large and slope were {b.mean_predicted_risk:.3f}, {b.calibration_intercept:.3f} and {b.calibration_slope:.3f}. Calibration assessment did not change either model's saved predictions or AUC. Detailed fixed-threshold counts and paired net-benefit estimates are reported without selecting a preferred operating point."
    discussion = "These analyses assess the probability estimates and hypothetical decision policies supported by the existing scores. Calibration-in-the-large has an ideal value of zero and calibration slope an ideal value of one; a negative calibration-in-the-large indicates average risk overestimation under the offset model. The raw class-weighted scores should not automatically be interpreted as calibrated absolute cancer risks. Decision curves quantify a threshold-specific trade-off, while biopsy-deferral tables expose the accompanying missed-cancer counts. Neither establishes actual biopsy reduction or an acceptable missed-cancer rate in practice."
    limitations = "Calibration curves and clinical utility estimates remain exploratory because only 15 csPCa outcomes support them and the evaluated candidates were selected using the same cohort. The original MICE preprocessing was performed on the full dataset using an outcome variable before cross-validation; these diagnostics do not correct that source of potential optimism. Ordinary-bootstrap intervals condition on the fixed predictions and omit model development, selection, source dependence and imputation uncertainty. The two-parameter calibration curve restricts the shape; the three-knot spline is a low-complexity diagnostic with substantial small-sample uncertainty, fixed bootstrap knots and explicitly reported failed fits. Thresholds are illustrative rather than clinically validated. No recalibration or clinical operating threshold has been independently evaluated, and no prospective reduction in biopsies has been demonstrated."
    references = "Riley RD, Archer L, Snell KIE, et al. Evaluation of clinical prediction models (part 2): how to undertake an external validation study. BMJ. 2024;384:e074820. https://www.bmj.com/content/384/bmj-2023-074820\n\nVickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Medical Decision Making. 2006;26:565-574. https://pmc.ncbi.nlm.nih.gov/articles/PMC2577036/"
    report = (
        "Exploratory calibration and clinical utility assessment\n\n"
        + methods
        + "\n\n"
        + results
        + "\n\n"
        + discussion
        + "\n\n"
        + limitations
        + "\n\nIllustrative primary-model thresholds (hypothetical biopsy policies):\n"
        + threshold[threshold.model_id.isin([primary_id, clinical_id])][
            [
                "label",
                "threshold",
                "biopsies_deferred_n",
                "cspca_missed_n",
                "sensitivity",
                "specificity",
                "net_benefit",
            ]
        ].to_string(index=False)
        + "\n\n"
        + references
        + "\n"
    )
    (output / "reports/clinical_utility.txt").write_text(report, encoding="utf-8")
    sources = [
        plan_path,
        Path(__file__),
        root / "results/predictions.csv",
        root / "data/Clinical_Only.csv",
    ]
    sources += [
        output / "tables" / f"{n}.csv"
        for n in [
            "best_observed_k_registry",
            "top_model_vs_best_clinical",
            "top_combined_vs_clinical",
            "original_final_fit_best_observed_k",
            "all_candidate_performance",
        ]
    ]
    sources.append(output / "curves/patient_averaged_predictions.csv")
    outputs = (
        [output / "tables" / f"{n}.csv" for n in tables]
        + [output / "curves" / f"{n}.csv" for n in curve_tables]
        + [output / "reports/clinical_utility.txt"]
    )
    outputs += [
        output / "figures" / f"{n}.{ext}"
        for n in captions
        for ext in ["png", "svg", "pdf"]
    ]
    manifest = dict(
        status="complete_exploratory",
        scope=CLINICAL_SCOPE,
        bootstrap_samples=bootstrap,
        bootstrap_seed=seed,
        bootstrap_unit=BOOT_SCOPE,
        bootstrap_degenerate_outcome_samples=int(
            ((boot_events == 0) | (boot_events == len(y))).sum()
        ),
        n_models=len(targets),
        n_records=100,
        events=15,
        primary_combined_model_id=primary_id,
        primary_clinical_model_id=clinical_id,
        prediction_changes=False,
        threshold_optimization=False,
        externally_validated_thresholds=False,
        source_sha256={str(p.resolve()): clinical_sha(p) for p in sources},
        output_sha256={str(p.resolve()): clinical_sha(p) for p in outputs},
    )
    audit_path = root / "audit/clinical_utility_results.json"
    audit_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return dict(
        tables=tables,
        captions=captions,
        methods=methods,
        results=results,
        discussion=discussion,
        limitations=limitations,
        references=references,
        manifest=manifest,
        source_paths=sources + [audit_path],
    )


def clinical_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-plan", action="store_true")
    args = parser.parse_args()
    if args.prepare_plan:
        plan = clinical_prepare_plan(args.revision)
        print(
            json.dumps(
                dict(
                    status="plan_prepared",
                    protected_inputs=len(plan["protected_input_sha256"]),
                )
            )
        )
        raise SystemExit(0)
    result = build_clinical_utility(
        args.revision,
        args.output_dir or args.revision / "publication",
        args.bootstrap,
        args.seed,
    )
    print(
        json.dumps(
            {
                k: result["manifest"][k]
                for k in [
                    "status",
                    "n_models",
                    "n_records",
                    "events",
                    "bootstrap_samples",
                ]
            }
        )
    )


# Results


RESULTS_MODALITIES = STATISTICS_MODALITIES
RESULTS_ALGORITHMS = STATISTICS_ALGORITHMS
RESULTS_COLORS = STATISTICS_COLORS
RESULTS_KEYS = ["modality", "candidate_id"]
IDENTITY = RESULTS_KEYS + [
    "algorithm",
    "selector_id",
    "requested_k",
    "refit_mode",
    "candidate_label",
]
RESULTS_METRICS = STATISTICS_METRICS
STATUS = "COMPLETE_EXPLORATORY_UNRESOLVED_PROVENANCE"
SELECTION_RULE = (
    "outer_record_mean_auc_desc_average_precision_desc_brier_asc_candidate_label_asc"
)
RESULTS_CI_SCOPE = (
    "conditional_fixed_chosen_predictions; omits_candidate_k_selection_and_retraining"
)


def results_read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def results_sha(path: Path) -> str:
    return statistics_sha256(path)


def results_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"patient_id": str}, float_precision="round_trip")


def validation_path(root: Path) -> Path:
    for name in ("fixed_k_validation.json", "production_validation.json"):
        path = root / "audit" / name
        if path.exists():
            return path
    return root / "audit/fixed_k_validation.json"


def require_model_validation(root: Path) -> dict[str, Any]:
    report = results_read_json(validation_path(root))
    if report.get("errors") or report.get("status") not in {"passed"}:
        raise ValueError(
            "Fixed-k model validation must pass before publication generation"
        )
    hashes = report.get("artifact_sha256", report.get("source_hashes", {}))
    for name in ("predictions.csv", "candidate_statuses.csv"):
        expected = (
            report.get("combined_predictions_sha256")
            if name == "predictions.csv"
            else report.get("candidate_statuses_sha256")
        )
        expected = (
            expected or hashes.get(name) or hashes.get(str(root / "results" / name))
        )
        if expected is None or expected != results_sha(root / "results" / name):
            raise ValueError(f"Model validation does not match current {name}")
    for field, path in {
        "protocol_sha256": root / "protocol.json",
        "engine_sha256": root / "code/prediction_model.py",
        "utility_engine_sha256": root / "code/prediction_model.py",
        "results_aggregation_manifest_sha256": root
        / "results/aggregation_manifest.json",
    }.items():
        expected = report.get(field) or hashes.get(str(path))
        if expected is None or expected != results_sha(path):
            raise ValueError(f"Model validation does not match current {path.name}")
    for name, expected in hashes.items():
        path = Path(name) if Path(name).is_absolute() else root / name
        if not path.is_file() or results_sha(path) != expected:
            raise ValueError(f"Validated model artifact changed: {name}")
    return report


def expected_assignments(splits: list[dict], cohort: pd.DataFrame) -> pd.DataFrame:
    if len(splits) != 25 or len({row["outer_split"] for row in splits}) != 25:
        raise ValueError("Exactly 25 distinct outer splits are required")
    rows = []
    cohort_ids = set(cohort.patient_id.astype(str))
    for split in splits:
        train = set(map(str, split["training_ids"]))
        test = set(map(str, split["evaluation_ids"]))
        if train & test or train | test != cohort_ids or not train or not test:
            raise ValueError(
                "Outer split is not a disjoint partition of the audited cohort"
            )
        rows.extend(
            dict(
                patient_id=p,
                outer_split=int(split["outer_split"]),
                repeat=int(split["repeat"]),
                fold=int(split["fold"]),
            )
            for p in test
        )
    result = pd.DataFrame(rows)
    if (
        result.duplicated(["patient_id", "repeat"]).any()
        or len(result) != len(cohort) * 5
    ):
        raise ValueError("Expected exactly five held-out assignments per record")
    if (
        result.repeat.nunique() != 5
        or result.groupby("repeat").fold.nunique().ne(5).any()
    ):
        raise ValueError("Expected five folds in each of five repeats")
    return result


def check_predictions(
    predictions: pd.DataFrame, assignments: pd.DataFrame, cohort: pd.DataFrame
) -> None:
    required = RESULTS_KEYS + [
        "algorithm",
        "selector_id",
        "requested_k",
        "refit_mode",
        "patient_id",
        "y",
        "outer_split",
        "repeat",
        "fold",
        "probability_raw",
    ]
    if set(required) - set(predictions.columns):
        raise ValueError("Prediction schema is missing required fixed-candidate fields")
    if predictions[required].isna().any().any():
        raise ValueError(
            "Predictions contain missing identity, outcome or probability values"
        )
    p = predictions.probability_raw.to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Raw probabilities must be finite and in [0,1]")
    if predictions.duplicated(RESULTS_KEYS + ["patient_id", "repeat"]).any():
        raise ValueError("Duplicate held-out record within a fixed candidate/repeat")
    actual = predictions[
        ["patient_id", "outer_split", "repeat", "fold"]
    ].drop_duplicates()
    checked = actual.merge(
        assignments,
        on=["patient_id", "outer_split", "repeat", "fold"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    if not (checked._merge == "both").all():
        raise ValueError(
            "Prediction assignments differ from the locked outer partitions"
        )
    expected_y = cohort.set_index("patient_id").y
    if not np.array_equal(
        predictions.y.to_numpy(), predictions.patient_id.map(expected_y).to_numpy()
    ):
        raise ValueError("Prediction outcomes disagree with the audited cohort")


def summarize_candidates(
    predictions: pd.DataFrame,
    statuses: pd.DataFrame,
    assignments: pd.DataFrame,
    cohort: pd.DataFrame,
    allow_partial: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = IDENTITY + ["outer_split", "status", "reason"]
    if set(required) - set(statuses.columns):
        raise ValueError("Candidate status schema is incomplete")
    if statuses.duplicated(RESULTS_KEYS + ["outer_split"]).any():
        raise ValueError("Duplicate candidate/fold status")
    if not set(statuses.status).issubset({"complete", "unavailable"}):
        raise ValueError("Unrecognized candidate fitting status")
    check_predictions(predictions, assignments, cohort)
    joins = (
        predictions[RESULTS_KEYS + ["outer_split"]]
        .drop_duplicates()
        .merge(
            statuses[RESULTS_KEYS + ["outer_split", "status"]],
            on=RESULTS_KEYS + ["outer_split"],
            how="left",
            validate="one_to_one",
        )
    )
    if joins.status.isna().any() or not (joins.status == "complete").all():
        raise ValueError("Predictions exist without a completed candidate/fold status")
    fit_counts = (
        predictions.groupby(RESULTS_KEYS + ["outer_split"])
        .size()
        .rename("n_predictions")
        .reset_index()
    )
    checked = statuses.merge(
        fit_counts, on=RESULTS_KEYS + ["outer_split"], how="left", validate="one_to_one"
    )
    expected_counts = assignments.groupby("outer_split").size()
    complete_fits = checked[checked.status == "complete"]
    if (
        not allow_partial
        and not complete_fits.n_predictions.eq(
            complete_fits.outer_split.map(expected_counts)
        ).all()
    ):
        raise ValueError("Completed candidate/fold has missing held-out predictions")
    grouped = predictions.groupby(RESULTS_KEYS, sort=False)
    rows = []
    averages = []
    expected_splits = set(assignments.outer_split)
    for key, part in statuses.groupby(RESULTS_KEYS, sort=False):
        for field in IDENTITY:
            if part[field].nunique(dropna=False) != 1:
                raise ValueError(
                    f"Candidate identity changes across outer folds: {key}/{field}"
                )
        row = {name: part.iloc[0][name] for name in IDENTITY}
        present = set(part.outer_split)
        if present != expected_splits and not allow_partial:
            raise ValueError(f"Candidate lacks a status for every planned fold: {key}")
        group = (
            grouped.get_group(key) if key in grouped.groups else predictions.iloc[:0]
        )
        complete_status = (
            present == expected_splits and (part.status == "complete").all()
        )
        row.update(
            n_outer_statuses=len(part),
            n_complete_outer_fits=int((part.status == "complete").sum()),
            n_unavailable_outer_fits=int((part.status == "unavailable").sum()),
            prediction_rows=len(group),
            n_records=int(group.patient_id.nunique()),
            status="complete" if complete_status else "not_estimable",
            unavailable_reasons="; ".join(
                sorted(set(part.loc[part.status != "complete", "reason"].astype(str)))
            ),
            probability="raw",
            selection_scope="fixed_candidate_before_representative_selection",
        )
        for name in RESULTS_METRICS:
            row[name] = np.nan
        if complete_status:
            counts = group.groupby("patient_id").size()
            if (
                len(group) != len(cohort) * 5
                or len(counts) != len(cohort)
                or not counts.eq(5).all()
            ):
                raise ValueError(
                    f"Completed candidate lacks all five probabilities per record: {key}"
                )
            avg = group.groupby("patient_id", as_index=False).agg(
                y=("y", "first"),
                probability_raw=("probability_raw", "mean"),
                n_predictions=("outer_split", "size"),
            )
            avg["modality"], avg["candidate_id"] = key
            averages.append(avg)
            row.update(
                metrics(avg.y.to_numpy(int), avg.probability_raw.to_numpy(float))
            )
            row["events"] = int(avg.y.sum())
            row["effective_k_min"] = (
                int(group.effective_k.min())
                if "effective_k" in group
                else int(row["requested_k"])
            )
            row["effective_k_max"] = (
                int(group.effective_k.max())
                if "effective_k" in group
                else int(row["requested_k"])
            )
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(
        averages, ignore_index=True
    ) if averages else pd.DataFrame(
        columns=RESULTS_KEYS + ["patient_id", "y", "probability_raw", "n_predictions"]
    )


def results_select_representatives(performance: pd.DataFrame) -> pd.DataFrame:
    complete = performance[performance.status == "complete"].copy()
    ordered = complete.sort_values(
        ["roc_auc", "average_precision", "brier", "candidate_label"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    result = ordered.drop_duplicates(["modality", "algorithm", "requested_k"]).copy()
    result["representative_selection"] = SELECTION_RULE
    result["selection_scope"] = "posthoc_outer_selected_within_modality_algorithm_k"
    return result.sort_values(["algorithm", "modality", "requested_k"]).reset_index(
        drop=True
    )


def select_best_k(representatives: pd.DataFrame) -> pd.DataFrame:
    result = (
        representatives.sort_values(
            ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
            ascending=[False, False, True, True, True],
            kind="stable",
        )
        .drop_duplicates(["modality", "algorithm"])
        .copy()
    )
    result["selection_scope"] = "posthoc_outer_selected_candidate_and_k"
    return result.reset_index(drop=True)


def representative_intervals(
    representatives: pd.DataFrame, patient: pd.DataFrame, bootstrap: int, seed: int
) -> pd.DataFrame:
    groups = patient.groupby(RESULTS_KEYS, sort=False)
    rows = []
    for _, row in representatives.iterrows():
        group = groups.get_group((row.modality, row.candidate_id)).sort_values(
            "patient_id"
        )
        y = group.y.to_numpy(int)
        weights = stratified_weights(y, bootstrap, seed)
        draws = bootstrap_metrics(y, group.probability_raw.to_numpy(float), weights)
        out = row.to_dict()
        for metric in RESULTS_METRICS:
            low, high = np.quantile(draws[metric], [0.025, 0.975])
            out[f"{metric}_low"], out[f"{metric}_high"] = float(low), float(high)
        out["interval_scope"] = RESULTS_CI_SCOPE
        rows.append(out)
    return pd.DataFrame(rows) if rows else representatives.copy()


def clinical_reference(
    representatives: pd.DataFrame, algorithm: str, requested_k: int
) -> pd.Series | None:
    eligible = representatives[
        (representatives.modality == "Clinical_Only")
        & (representatives.algorithm == algorithm)
        & (representatives.requested_k <= min(int(requested_k), 6))
    ]
    return (
        None
        if eligible.empty
        else eligible.sort_values("requested_k", ascending=False).iloc[0]
    )


def paired_representatives(
    representatives: pd.DataFrame, patient: pd.DataFrame
) -> pd.DataFrame:
    groups = patient.groupby(RESULTS_KEYS, sort=False)
    rows = []
    for _, candidate in representatives[
        representatives.modality.str.endswith("_Clinical")
    ].iterrows():
        reference = clinical_reference(
            representatives, candidate.algorithm, int(candidate.requested_k)
        )
        if reference is None:
            continue
        a = groups.get_group((candidate.modality, candidate.candidate_id))
        b = groups.get_group((reference.modality, reference.candidate_id))
        matched = a.merge(
            b, on="patient_id", suffixes=("_model", "_clinical"), validate="one_to_one"
        ).sort_values("patient_id")
        if len(matched) != 100 or not np.array_equal(
            matched.y_model, matched.y_clinical
        ):
            raise ValueError("Paired representatives must cover the same 100 records")
        test = delong_paired(
            matched.y_model.to_numpy(int),
            matched.probability_raw_model.to_numpy(),
            matched.probability_raw_clinical.to_numpy(),
        )
        rows.append(
            {name: candidate[name] for name in IDENTITY}
            | dict(
                clinical_candidate_id=reference.candidate_id,
                clinical_label=reference.candidate_label,
                clinical_k=int(reference.requested_k),
                clinical_carried_forward=int(reference.requested_k)
                != int(candidate.requested_k),
                model_auc=candidate.roc_auc,
                clinical_auc=reference.roc_auc,
                delta_roc_auc=candidate.roc_auc - reference.roc_auc,
                delta_average_precision=candidate.average_precision
                - reference.average_precision,
                delta_brier=candidate.brier - reference.brier,
                delong_p_nominal=test["delong_p"],
                delong_se=test["delong_se"],
                n_paired_records=len(matched),
                inference="nominal_descriptive_postselection_no_multiplicity_adjustment_not_confirmatory",
            )
        )
    return pd.DataFrame(rows)


def top_comparison(
    representatives: pd.DataFrame,
    patient: pd.DataFrame,
    paired: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    candidates = representatives[
        representatives.modality.str.endswith("_Clinical")
    ].sort_values(
        ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
        ascending=[False, False, True, True, True],
        kind="stable",
    )
    if candidates.empty:
        return pd.DataFrame()
    winner = candidates.iloc[0]
    selected = paired[
        (paired.modality == winner.modality)
        & (paired.candidate_id == winner.candidate_id)
    ]
    if selected.empty:
        return pd.DataFrame()
    result = selected.iloc[0].to_dict()
    a = patient[
        (patient.modality == winner.modality)
        & (patient.candidate_id == winner.candidate_id)
    ]
    b = patient[
        (patient.modality == "Clinical_Only")
        & (patient.candidate_id == result["clinical_candidate_id"])
    ]
    matched = a.merge(
        b, on="patient_id", suffixes=("_model", "_clinical"), validate="one_to_one"
    ).sort_values("patient_id")
    y = matched.y_model.to_numpy(int)
    w = stratified_weights(y, bootstrap, seed)
    ma = bootstrap_metrics(y, matched.probability_raw_model.to_numpy(), w)
    mb = bootstrap_metrics(y, matched.probability_raw_clinical.to_numpy(), w)
    for metric in RESULTS_METRICS:
        low, high = np.quantile(ma[metric] - mb[metric], [0.025, 0.975])
        result[f"delta_{metric}_low"], result[f"delta_{metric}_high"] = (
            float(low),
            float(high),
        )
    result["highlight_rule"] = (
        "highest_observed_combined_auc_across_candidates_k_and_algorithms"
    )
    result["interval_scope"] = RESULTS_CI_SCOPE
    return pd.DataFrame([result])


def repeat_performance(
    predictions: pd.DataFrame, representatives: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = predictions.merge(
        representatives[RESULTS_KEYS], on=RESULTS_KEYS, validate="many_to_one"
    )
    rows = []
    for key, part in selected.groupby(RESULTS_KEYS + ["repeat"]):
        rows.append(
            dict(
                zip(RESULTS_KEYS + ["repeat"], key),
                n_records=len(part),
                **metrics(part.y.to_numpy(int), part.probability_raw.to_numpy()),
            )
        )
    repeat = pd.DataFrame(rows)
    summary = []
    for key, part in repeat.groupby(RESULTS_KEYS):
        row = dict(
            zip(RESULTS_KEYS, key),
            n_repeats=len(part),
            n_records=int(part.n_records.iloc[0]),
            scope="split_variation_same_records_not_independent_replications",
        )
        for metric in RESULTS_METRICS:
            row.update(
                {
                    f"{metric}_mean": part[metric].mean(),
                    f"{metric}_sd": part[metric].std(ddof=1),
                    f"{metric}_min": part[metric].min(),
                    f"{metric}_max": part[metric].max(),
                }
            )
        summary.append(row)
    return repeat, pd.DataFrame(summary)


def load_controls(
    root: Path, assignments: pd.DataFrame, cohort: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = root / "results/all_feature_control_predictions.csv"
    if not path.exists():
        raise ValueError("Unchanged all-feature controls are required")
    manifest = results_read_json(root / "results/all_feature_control_manifest.json")
    if manifest.get("status") != "verified_exact_import":
        raise ValueError("All-feature controls lack verified import provenance")
    for field in (
        "source_predictions",
        "imported_predictions",
        "source_selections",
        "imported_selections",
    ):
        if results_sha(Path(manifest[field])) != manifest[field + "_sha256"]:
            raise ValueError("Imported all-feature control source hash differs")
    predictions = results_read_csv(path)
    predictions = (
        predictions[predictions.path == "all_features"].copy()
        if "path" in predictions
        else predictions.copy()
    )
    if (
        len(predictions) != 14 * len(cohort) * 5
        or predictions.groupby(["modality", "algorithm"]).ngroups != 14
    ):
        raise ValueError(
            "All-feature controls must retain all 14 procedures and five predictions per record"
        )
    predictions["candidate_id"] = "control_" + predictions.algorithm.astype(str)
    predictions["selector_id"] = "historical_inner_selected"
    predictions["requested_k"] = -1
    predictions["refit_mode"] = "retained_all_features"
    check_predictions(predictions, assignments, cohort)
    averages = predictions.groupby(
        ["modality", "algorithm", "candidate_id", "patient_id"], as_index=False
    ).agg(
        y=("y", "first"),
        probability_raw=("probability_raw", "mean"),
        n_predictions=("outer_split", "size"),
    )
    if not averages.n_predictions.eq(5).all():
        raise ValueError("Incomplete all-feature control")
    rows = []
    for (modality, algorithm), part in averages.groupby(["modality", "algorithm"]):
        rows.append(
            dict(
                modality=modality,
                algorithm=algorithm,
                n_records=len(part),
                **metrics(part.y.to_numpy(int), part.probability_raw.to_numpy()),
                source="newly_refitted_completed_mice_all_feature_control",
                inner_design="5_folds_1_repeat",
            )
        )
    return pd.DataFrame(rows), averages


def historical_comparison(
    root: Path, best: pd.DataFrame, controls: pd.DataFrame
) -> pd.DataFrame:
    configured = results_read_json(root / "protocol.json").get("prior_nested_revision")
    if not configured:
        return pd.DataFrame()
    previous = root / configured / "publication/tables/performance_summary.csv"
    old = results_read_csv(previous)
    old = old[(old.probability == "raw") & (old.path == "compact")]
    columns = ["modality", "algorithm", "roc_auc", "average_precision", "brier"]
    result = best[columns + ["requested_k", "candidate_id"]].merge(
        old[columns],
        on=["modality", "algorithm"],
        suffixes=("_fixed_k_outer_selected", "_prior_inner_selected"),
        validate="one_to_one",
    )
    for metric in RESULTS_METRICS:
        result[f"delta_{metric}_descriptive"] = (
            result[f"{metric}_fixed_k_outer_selected"]
            - result[f"{metric}_prior_inner_selected"]
        )
    result["comparison_scope"] = (
        "different_imputation_and_selection_procedures_fixed_k_outer_selected_vs_prior_nested_k; candidate_and_k_selection_optimism_not_removed"
    )
    return result


def export_table(frame: pd.DataFrame, path: Path, mode: BuildMode) -> None:
    frame = frame.copy()
    frame["analysis_status"] = build_status(mode)
    frame["source_caveat"] = SOURCE_CAVEAT
    frame.to_csv(path, index=False, float_format="%.17g")


def plot_artifacts(
    representatives: pd.DataFrame,
    patient: pd.DataFrame,
    performance: pd.DataFrame,
    controls: pd.DataFrame,
    best: pd.DataFrame,
    top: pd.DataFrame,
    previous: pd.DataFrame,
    output: Path,
    mode: BuildMode,
    pirads: dict[str, Any] | None = None,
) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    captions = {}
    reference = None
    if pirads is not None:
        reference = pirads["tables"]["pirads_summary"].iloc[0]
        reference_scores = results_read_csv(
            output.parent / "curves/pirads_patient_scores.csv"
        )
        reference_scores = reference_scores.dropna(subset=["pirads_score"])
        # Overlay on full-cohort panels only when the evaluation populations match.
        if set(reference_scores.patient_id) != set(patient.patient_id):
            reference = None
    for metric, label in RESULTS_METRICS.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
        for ax, algorithm in zip(axes, RESULTS_ALGORITHMS):
            for modality in RESULTS_MODALITIES:
                rows = representatives[
                    (representatives.algorithm == algorithm)
                    & (representatives.modality == modality)
                ].sort_values("requested_k")
                if rows.empty:
                    continue
                ax.plot(
                    rows.requested_k,
                    rows[metric],
                    marker="o",
                    ms=3,
                    lw=1.6,
                    color=RESULTS_COLORS[modality],
                    label=RESULTS_MODALITIES[modality],
                )
                if modality == "Clinical_Only":
                    last = rows.iloc[-1]
                    ax.plot(
                        [last.requested_k, 15],
                        [last[metric], last[metric]],
                        ls="--",
                        color=RESULTS_COLORS[modality],
                        lw=1,
                    )
            if reference is not None and metric == "roc_auc":
                ax.axhline(
                    reference.roc_auc,
                    color="#20252D",
                    ls=":",
                    lw=2,
                    label=f"PI-RADS (AUC {reference.roc_auc:.3f})",
                )
            ax.set(
                title=RESULTS_ALGORITHMS[algorithm],
                xlabel="Requested number of ranked features (k)",
                ylabel=label,
                xlim=(1, 15),
                xticks=[1, 3, 5, 7, 9, 11, 13, 15],
            )
            ax.grid(alpha=0.15)
        axes[1].legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8
        )
        fig.suptitle(
            "Exploratory representatives selected by observed outer AUC",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.92))
        name = f"fixed_k_{metric}"
        statistics_save_figure(fig, output, name, mode)
        captions[name] = (
            f"{label} across fixed ranked prefixes. Within each modality/algorithm/k, the displayed candidate maximizes AUC of the five-probability record means, with average precision, Brier score and label tie-breaks. Curves therefore contain outer-selected representatives and are exploratory. Dashed clinical continuation carries the highest available clinical k forward beyond its availability; this is a comparator convention, not extra clinical features. Missing k values are not interpolated as fitted results."
        )
        if reference is not None and metric == "roc_auc":
            captions[name] += (
                " The dotted horizontal reference is the AUC of the recorded ordinal PI-RADS scores in the same patients; it does not depend on k."
            )
    for algorithm in RESULTS_ALGORITHMS:
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
        for ax, modality in zip(axes.flat, RESULTS_MODALITIES):
            complete = performance[
                (performance.algorithm == algorithm)
                & (performance.modality == modality)
                & (performance.status == "complete")
            ]
            for _, part in complete.groupby(["selector_id", "refit_mode"]):
                part = part.sort_values("requested_k")
                ax.plot(
                    part.requested_k, part.roc_auc, color="#9AA4B2", alpha=0.35, lw=0.7
                )
            chosen = representatives[
                (representatives.algorithm == algorithm)
                & (representatives.modality == modality)
            ].sort_values("requested_k")
            ax.plot(
                chosen.requested_k,
                chosen.roc_auc,
                color=RESULTS_COLORS[modality],
                lw=2,
                marker="o",
                ms=3,
            )
            if reference is not None:
                ax.axhline(reference.roc_auc, color="#20252D", ls=":", lw=1.2)
            ax.set(
                title=RESULTS_MODALITIES[modality],
                xlabel="k",
                ylabel="ROC AUC",
                xlim=(1, 15),
                ylim=(0, 1),
            )
            ax.grid(alpha=0.12)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(
            0.05,
            0.7,
            "Gray: every complete fixed candidate\nColor: outer-AUC-selected representative",
            fontsize=10,
        )
        fig.suptitle(
            f"{RESULTS_ALGORITHMS[algorithm]}: full candidate scan and selected envelope",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        name = f"candidate_scan_{algorithm}"
        statistics_save_figure(fig, output, name, mode)
        captions[name] = (
            "All complete fixed candidates are retained as thin curves; the colored envelope identifies the exploratory representative at each k. This plot makes visible the candidate search behind the displayed maxima. Unavailable candidates and reasons are reported in the status table."
        )
        if reference is not None:
            captions[name] += (
                " The dotted horizontal line shows the ordinal PI-RADS AUC in the same patients."
            )
    for algorithm in RESULTS_ALGORITHMS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        selected = best[best.algorithm == algorithm]
        for _, row in selected.iterrows():
            part = patient[
                (patient.modality == row.modality)
                & (patient.candidate_id == row.candidate_id)
            ]
            fpr, tpr, _ = roc_curve(part.y, part.probability_raw)
            precision, recall, _ = precision_recall_curve(part.y, part.probability_raw)
            label = f"{RESULTS_MODALITIES[row.modality]} (k={int(row.requested_k)})"
            axes[0].plot(fpr, tpr, color=RESULTS_COLORS[row.modality], label=label)
            axes[1].plot(recall, precision, color=RESULTS_COLORS[row.modality])
        if reference is not None:
            fpr, tpr, _ = roc_curve(reference_scores.y, reference_scores.pirads_score)
            precision, recall, _ = precision_recall_curve(
                reference_scores.y, reference_scores.pirads_score
            )
            axes[0].plot(
                fpr,
                tpr,
                color="#20252D",
                lw=2,
                marker="o",
                ms=4,
                label=f"PI-RADS (AUC {reference.roc_auc:.3f})",
            )
            axes[1].plot(recall, precision, color="#20252D", lw=2, marker="o", ms=4)
        axes[0].plot([0, 1], [0, 1], ls="--", color="#98A2B3")
        axes[1].axhline(0.15, ls="--", color="#98A2B3")
        axes[0].set(xlabel="False-positive rate", ylabel="Sensitivity", title="ROC")
        axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
        axes[0].legend(fontsize=7, frameon=False)
        fig.suptitle(
            f"{RESULTS_ALGORITHMS[algorithm]}: best-observed k, exploratory",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.05, 1, 0.92))
        name = f"best_observed_discrimination_{algorithm}"
        statistics_save_figure(fig, output, name, mode)
        captions[name] = (
            "ROC and precision–recall curves for the best-observed candidate/k within each configuration. Selection and evaluation reuse the outer results. Each curve uses 100 record-level mean probabilities; repeated predictions are not additional records. Average precision is the non-interpolated precision–recall summary."
        )
        if reference is not None:
            captions[name] += (
                " The black PI-RADS curve uses the recorded ordinal categories in the same patients; its marked ROC points reflect category thresholds, not continuous risk probabilities."
            )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True)
    for ax, algorithm in zip(axes, RESULTS_ALGORITHMS):
        rows = (
            best[best.algorithm == algorithm]
            .set_index("modality")
            .reindex(list(RESULTS_MODALITIES))
        )
        for i, (_, row) in enumerate(rows.iterrows()):
            if pd.isna(row.get("roc_auc")):
                continue
            ax.errorbar(
                row.roc_auc,
                i,
                xerr=[
                    [row.roc_auc - row.roc_auc_low],
                    [row.roc_auc_high - row.roc_auc],
                ],
                fmt="o",
                color=RESULTS_COLORS[row.name],
                capsize=3,
            )
        if reference is not None:
            ax.axvspan(
                reference.roc_auc_low,
                reference.roc_auc_high,
                color="#64748B",
                alpha=0.10,
            )
            ax.axvline(
                reference.roc_auc,
                color="#20252D",
                ls=":",
                lw=1.5,
                label=f"PI-RADS {reference.roc_auc:.3f}",
            )
            ax.legend(loc="lower left", fontsize=8, frameon=False)
        ax.set_yticks(range(7), list(RESULTS_MODALITIES.values()), fontsize=8)
        ax.invert_yaxis()
        ax.set(
            xlabel="ROC AUC (conditional 95% interval)",
            title=RESULTS_ALGORITHMS[algorithm],
            xlim=(0, 1),
        )
    fig.suptitle(
        "Best-observed k: intervals exclude selection uncertainty", fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    statistics_save_figure(fig, output, "best_observed_auc_intervals", mode)
    captions["best_observed_auc_intervals"] = (
        "Stratified record-bootstrap intervals for fixed predictions from the highlighted candidate/k. The resampling does not repeat development, select representatives or choose k; these are conditional exploratory intervals, not selection-adjusted confidence statements."
    )
    if reference is not None:
        captions["best_observed_auc_intervals"] += (
            " The vertical dotted line and shaded band indicate PI-RADS AUC and its 95% stratified bootstrap interval on the same patients."
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, algorithm in zip(axes, RESULTS_ALGORITHMS):
        part = performance[performance.algorithm == algorithm]
        for modality in RESULTS_MODALITIES:
            rows = (
                part[part.modality == modality]
                .groupby("requested_k")
                .status.apply(lambda values: (values == "complete").mean())
            )
            ax.plot(
                rows.index,
                rows.values,
                color=RESULTS_COLORS[modality],
                marker="o",
                ms=3,
                label=RESULTS_MODALITIES[modality],
            )
        ax.set(
            title=RESULTS_ALGORITHMS[algorithm],
            xlabel="k",
            ylabel="Fraction of candidates complete across all 25 splits",
            ylim=(-0.02, 1.02),
        )
        ax.grid(alpha=0.15)
    axes[1].legend(
        loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    statistics_save_figure(fig, output, "candidate_completeness", mode)
    captions["candidate_completeness"] = (
        "Fraction of planned candidates with all 25 successful outer fits at each k. A candidate missing any held-out predictions is excluded from cohort-level performance and representative selection. Failures remain visible in candidate statuses and are not repaired by averaging fewer repeats."
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True)
    for ax, algorithm in zip(axes, RESULTS_ALGORITHMS):
        control = controls[controls.algorithm == algorithm].set_index("modality")
        chosen = best[best.algorithm == algorithm].set_index("modality")
        for i, modality in enumerate(RESULTS_MODALITIES):
            if modality in control.index:
                ax.plot(control.loc[modality, "roc_auc"], i, "s", color="#6B7280")
            if modality in chosen.index:
                ax.plot(
                    chosen.loc[modality, "roc_auc"],
                    i,
                    "o",
                    color=RESULTS_COLORS[modality],
                )
        if reference is not None:
            ax.axvline(
                reference.roc_auc,
                color="#20252D",
                ls=":",
                lw=1.5,
                label=f"PI-RADS {reference.roc_auc:.3f}",
            )
            ax.legend(loc="lower left", fontsize=8, frameon=False)
        ax.set_yticks(range(7), list(RESULTS_MODALITIES.values()), fontsize=8)
        ax.invert_yaxis()
        ax.set(title=RESULTS_ALGORITHMS[algorithm], xlabel="ROC AUC", xlim=(0, 1))
    fig.suptitle(
        "Gray squares: refitted all-feature controls | Circles: best-observed fixed k",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    statistics_save_figure(fig, output, "fixed_k_vs_all_feature_controls", mode)
    captions["fixed_k_vs_all_feature_controls"] = (
        "All-feature models were refitted using original MICE completion 1 and are shown alongside post-hoc fixed-k maxima using the same completed dataset. The fixed-k estimates contain outer-result selection, while controls use inner tuning of the all-feature procedure. This descriptive contrast does not isolate the benefit of reducing feature count."
    )
    if reference is not None:
        captions["fixed_k_vs_all_feature_controls"] += (
            " The dotted vertical reference shows PI-RADS AUC on the same patients."
        )
    if not previous.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
        for ax, algorithm in zip(axes, RESULTS_ALGORITHMS):
            for _, row in previous[previous.algorithm == algorithm].iterrows():
                ax.scatter(
                    row.roc_auc_prior_inner_selected,
                    row.roc_auc_fixed_k_outer_selected,
                    color=RESULTS_COLORS[row.modality],
                    label=RESULTS_MODALITIES[row.modality],
                )
            ax.plot([0, 1], [0, 1], ls="--", color="#98A2B3")
            ax.set(
                title=RESULTS_ALGORITHMS[algorithm],
                xlabel="Prior inner-selected compact AUC",
                ylabel="Current outer-selected fixed-k AUC",
                xlim=(0, 1),
                ylim=(0, 1),
            )
        axes[1].legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        statistics_save_figure(fig, output, "prior_nested_vs_fixed_k", mode)
        captions["prior_nested_vs_fixed_k"] = (
            "Historical nested compact estimates and current fixed-k maxima use different imputation and selection procedures. The current scan uses original MICE completion 1, mean absolute importance across 25 inner fits and outer-performance selection of displayed representatives/k. Differences do not isolate the effects of imputation or feature selection and do not establish improved prospective prediction."
        )
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set(xlim=(0, 12), ylim=(0, 6))
    ax.axis("off")
    boxes = [
        (
            0.3,
            4.35,
            5.1,
            1.15,
            "100 patients; original MICE completion 1 fixed before CV\nFive stratified outer folds × five repeats; seed 42",
        ),
        (
            6.2,
            4.35,
            5.4,
            1.15,
            "Within each outer training set\n25 inner fits per selector; mean absolute importance\nFrequency is descriptive only",
        ),
        (
            0.3,
            2.25,
            5.1,
            1.35,
            "For each fixed candidate and k=1–15\nClinical k=1–6; refit on outer training records\nThree logistic final modes; six paired XGBoost settings",
        ),
        (
            6.2,
            2.25,
            5.4,
            1.35,
            "Evaluate every eligible fixed candidate on its held-out fold\nRequire all 25 fits and five probabilities per record\nAverage within each of 100 records",
        ),
        (
            0.3,
            0.25,
            5.1,
            1.2,
            "Report every complete candidate and unavailable status\nAUC, average precision and Brier score\nAll-feature controls and ordinal PI-RADS reference",
        ),
        (
            6.2,
            0.25,
            5.4,
            1.2,
            "Exploratory reporting uses outer AUC\nSelect representative per k; highlight best-observed k\nConditional intervals and nominal descriptive DeLong",
        ),
    ]
    for i, (x, y, w, h, label) in enumerate(boxes):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.05",
                facecolor=[
                    "#E6EEF8",
                    "#DFF0E8",
                    "#E6EEF8",
                    "#DFF0E8",
                    "#F0E8F7",
                    "#FFF1CF",
                ][i],
                edgecolor="#64748B",
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=9,
            linespacing=1.6,
        )
    for a, b in [
        ((5.45, 4.9), (6.15, 4.9)),
        ((8.8, 4.3), (2.9, 3.65)),
        ((5.45, 2.9), (6.15, 2.9)),
        ((8.8, 2.2), (2.9, 1.5)),
        ((5.45, 0.85), (6.15, 0.85)),
    ]:
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="#64748B")
        )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    statistics_save_figure(fig, output, "fixed_k_pipeline", mode)
    captions["fixed_k_pipeline"] = (
        "Fixed-k workflow. Original MICE completion 1 was fixed before cross-validation; no imputer was fitted within a training fold. Ranking and classifier fitting used training folds. Outcome-informed imputation before CV limits independence of evaluation. Recorded PI-RADS scores are evaluated separately against the same csPCa outcomes; PI-RADS is not added to the fitted feature pools. Representatives and the highlighted k are subsequently chosen from outer performance and are explicitly exploratory. Fixed inputs and unresolved MRI-source duplication remain as documented; this is not independent end-to-end validation."
    )
    return captions


def best_clinical_comparison(
    representatives: pd.DataFrame, patient: pd.DataFrame, bootstrap: int, seed: int
) -> pd.DataFrame:
    """Compare the global combined highlight with the strongest clinical candidate in its algorithm."""
    best = select_best_k(representatives)
    chosen = (
        best[best.modality.str.endswith("_Clinical")]
        .sort_values(
            ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
            ascending=[False, False, True, True, True],
        )
        .iloc[0]
    )
    clinical = best[
        (best.modality == "Clinical_Only") & (best.algorithm == chosen.algorithm)
    ].iloc[0]
    a = patient[
        (patient.modality == chosen.modality)
        & (patient.candidate_id == chosen.candidate_id)
    ]
    b = patient[
        (patient.modality == "Clinical_Only")
        & (patient.candidate_id == clinical.candidate_id)
    ]
    matched = a.merge(
        b, on="patient_id", suffixes=("_model", "_clinical"), validate="one_to_one"
    ).sort_values("patient_id")
    if len(matched) != 100 or not np.array_equal(matched.y_model, matched.y_clinical):
        raise ValueError("Incomplete paired comparison")
    y = matched.y_model.to_numpy(int)
    w = stratified_weights(y, bootstrap, seed)
    ma = bootstrap_metrics(y, matched.probability_raw_model.to_numpy(), w)
    mb = bootstrap_metrics(y, matched.probability_raw_clinical.to_numpy(), w)
    test = delong_paired(
        y,
        matched.probability_raw_model.to_numpy(),
        matched.probability_raw_clinical.to_numpy(),
    )
    result = {name: chosen[name] for name in IDENTITY} | dict(
        clinical_candidate_id=clinical.candidate_id,
        clinical_label=clinical.candidate_label,
        clinical_k=int(clinical.requested_k),
        clinical_refit_mode=clinical.refit_mode,
        comparator_rule="best_observed_clinical_candidate_across_k_within_same_algorithm",
        model_auc=chosen.roc_auc,
        clinical_auc=clinical.roc_auc,
        n_paired_records=len(matched),
        delong_p_nominal=test["delong_p"],
        interval_scope=RESULTS_CI_SCOPE,
        inference="nominal_descriptive_postselection_no_multiplicity_adjustment_not_confirmatory",
    )
    for metric in RESULTS_METRICS:
        result[f"model_{metric}"] = chosen[metric]
        result[f"clinical_{metric}"] = clinical[metric]
        result[f"delta_{metric}"] = chosen[metric] - clinical[metric]
        low, high = np.quantile(ma[metric] - mb[metric], [0.025, 0.975])
        result[f"delta_{metric}_low"], result[f"delta_{metric}_high"] = (
            float(low),
            float(high),
        )
    return pd.DataFrame([result])


def original_fit_figure(
    representatives: pd.DataFrame,
    original: pd.DataFrame,
    output: Path,
    mode: BuildMode,
) -> tuple[str, str]:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    for ax, modality in zip(axes.flat, RESULTS_MODALITIES):
        a = representatives[
            (representatives.algorithm == "logistic")
            & (representatives.modality == modality)
        ].sort_values("requested_k")
        b = original[original.modality == modality].sort_values("requested_k")
        ax.plot(
            a.requested_k,
            a.roc_auc,
            color=RESULTS_COLORS[modality],
            marker="o",
            ms=3,
            label="All three final-fit modes",
        )
        ax.plot(
            b.requested_k,
            b.roc_auc,
            color="#303846",
            ls="--",
            marker="s",
            ms=3,
            label="Unpenalized, unweighted only",
        )
        ax.set(
            title=RESULTS_MODALITIES[modality],
            xlabel="k",
            ylabel="ROC AUC",
            xlim=(1, 15),
            ylim=(0, 1),
        )
        ax.grid(alpha=0.15)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.05,
        0.7,
        "Solid: three-mode representative\nDashed: original final-fit type only\n\nBoth selected from outer results",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    name = "original_logistic_final_fit_subset"
    statistics_save_figure(fig, output, name, mode)
    return (
        name,
        "Logistic fixed-k representatives restricted to the original unpenalized, unweighted final-fit type, alongside representatives selected across all three retained final-fit modes. Ranking remains balanced and penalized in both cases. The subset is derived from the same fitted candidates; no additional fitting is performed. Missing subset points indicate that no candidate of this type completed all 25 fits. Both curves contain outer-result selection.",
    )


def grid_tables(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for algorithm in RESULTS_ALGORITHMS:
        for index, parameters in enumerate(config[f"{algorithm}_grid"]):
            rows.append(
                dict(
                    algorithm=algorithm,
                    selector_id=f"{algorithm}_s{index:02d}",
                    parameters=json.dumps(parameters, sort_keys=True),
                    role="balanced_penalized_ranking"
                    if algorithm == "logistic"
                    else "paired_selector_and_final_settings",
                    ranking_inner_fits=25,
                )
            )
    modes = pd.DataFrame(
        [
            dict(
                refit_mode=mode,
                ranking="balanced_penalized",
                final_penalty="elastic_net_grid"
                if mode == "penalized_balanced"
                else "none",
                final_class_weight="none"
                if mode == "unpenalized_unweighted"
                else "balanced",
                final_solver="saga" if mode == "penalized_balanced" else "lbfgs",
            )
            for mode in config["compact_logistic_refit_modes"]
        ]
    )
    return pd.DataFrame(rows), modes


def representative_feature_composition(
    representatives: pd.DataFrame, statuses: pd.DataFrame, clinical_features: list[str]
) -> pd.DataFrame:
    """Describe the fitted subsets, independently of the available-pool label."""
    selected = statuses.merge(
        representatives[RESULTS_KEYS], on=RESULTS_KEYS, validate="many_to_one"
    )
    clinical = set(clinical_features)
    rows = []
    for _, candidate in representatives.iterrows():
        part = selected[
            (selected.modality == candidate.modality)
            & (selected.candidate_id == candidate.candidate_id)
        ]
        if (
            len(part) != 25
            or part.outer_split.nunique() != 25
            or not part.status.eq("complete").all()
        ):
            raise ValueError(
                "Representative composition requires 25 complete outer fits"
            )
        counts = []
        for raw_features in part.selected_features:
            features = (
                json.loads(raw_features)
                if isinstance(raw_features, str)
                else raw_features
            )
            if not isinstance(features, list) or any(
                not isinstance(name, str) or not name for name in features
            ):
                raise ValueError("Malformed selected-feature list")
            if len(features) != int(candidate.requested_k) or len(set(features)) != len(
                features
            ):
                raise ValueError(
                    "Selected-feature count or uniqueness differs from requested k"
                )
            nclinical = sum(name in clinical for name in features)
            ndeep = len(features) - nclinical
            counts.append((nclinical, ndeep))
        counts = np.asarray(counts, dtype=int)
        a, b = counts[:, 0], counts[:, 1]
        row = {name: candidate[name] for name in IDENTITY}
        row.update(
            n_outer_fits=len(part),
            clinical_count_min=int(a.min()),
            clinical_count_max=int(a.max()),
            clinical_count_mean=float(a.mean()),
            deep_count_min=int(b.min()),
            deep_count_max=int(b.max()),
            deep_count_mean=float(b.mean()),
            folds_with_both_types=int(((a > 0) & (b > 0)).sum()),
            folds_clinical_only=int(((a > 0) & (b == 0)).sum()),
            folds_deep_only=int(((a == 0) & (b > 0)).sum()),
            composition_scope="selected_features_of_25_completed_outer_refits",
        )
        rows.append(row)
    return pd.DataFrame(rows)


def describe_composition(row: pd.Series) -> str:
    n = int(row.n_outer_fits)
    if row.folds_clinical_only == n:
        return f"The highlighted candidate retained only clinical variables in all {n} outer fits; its performance cannot be attributed to selected deep MRI features."
    if row.folds_deep_only == n:
        return f"The highlighted candidate retained only deep features in all {n} outer fits, although clinical variables were available in its predictor pool."
    if row.folds_with_both_types == n:
        return (
            f"It retained both feature types in all {n} outer fits: {int(row.clinical_count_min)}–{int(row.clinical_count_max)} clinical variables "
            f"and {int(row.deep_count_min)}–{int(row.deep_count_max)} deep features."
        )
    return (
        f"Across {n} outer fits, the highlighted candidate retained both feature types in {int(row.folds_with_both_types)}, "
        f"only clinical variables in {int(row.folds_clinical_only)} and only deep features in {int(row.folds_deep_only)} "
        f"(deep-feature count {int(row.deep_count_min)}–{int(row.deep_count_max)})."
    )


def describe_results(
    performance: pd.DataFrame,
    representatives: pd.DataFrame,
    best: pd.DataFrame,
    top: pd.DataFrame,
    best_clinical: pd.DataFrame,
    original: pd.DataFrame,
    composition: pd.DataFrame | None = None,
) -> tuple[str, str]:
    complete = int((performance.status == "complete").sum())
    unavailable = len(performance) - complete
    winner = best.sort_values(
        ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
        ascending=[False, False, True, True, True],
    ).iloc[0]
    combined = top.iloc[0]
    candidate = representatives[
        (representatives.modality == combined.modality)
        & (representatives.candidate_id == combined.candidate_id)
    ].iloc[0]
    ref = representatives[
        (representatives.modality == "Clinical_Only")
        & (representatives.candidate_id == combined.clinical_candidate_id)
    ].iloc[0]
    mode = COMPACT_REFIT_MODES.get(candidate.refit_mode, candidate.refit_mode).lower()
    headline = (
        f"The highest observed AUC among candidates drawn from combined predictor pools was {candidate.roc_auc:.3f}, obtained with {RESULTS_ALGORITHMS[candidate.algorithm]} from the {RESULTS_MODALITIES[candidate.modality]} pool at k={int(candidate.requested_k)} "
        f"({mode}; selector {candidate.selector_id}). Average precision was {candidate.average_precision:.3f} and the Brier score was {candidate.brier:.3f}."
    )
    if composition is not None:
        selected_composition = composition[
            (composition.modality == candidate.modality)
            & (composition.candidate_id == candidate.candidate_id)
        ]
        if len(selected_composition) != 1:
            raise ValueError(
                "Highlighted candidate is missing its feature-composition summary"
            )
        headline += " " + describe_composition(selected_composition.iloc[0])
    comparison = (
        f"Against the same-algorithm clinical reference at k={int(ref.requested_k)}, AUC was {candidate.roc_auc:.3f} versus {ref.roc_auc:.3f} "
        f"(ΔAUC {combined.delta_roc_auc:+.3f}; conditional 95% interval {combined.delta_roc_auc_low:+.3f} to {combined.delta_roc_auc_high:+.3f}; nominal descriptive DeLong P={combined.delong_p_nominal:.3f}); "
        f"average precision was {candidate.average_precision:.3f} versus {ref.average_precision:.3f}, and Brier score was {candidate.brier:.3f} versus {ref.brier:.3f}."
    )
    strongest = best_clinical.iloc[0]
    second = (
        f"Using the best-observed clinical-only candidate across k within the same algorithm instead, the clinical reference had AUC {strongest.clinical_auc:.3f} at k={int(strongest.clinical_k)} "
        f"({COMPACT_REFIT_MODES.get(strongest.clinical_refit_mode, strongest.clinical_refit_mode).lower()}); ΔAUC was {strongest.delta_roc_auc:+.3f} "
        f"(conditional 95% interval {strongest.delta_roc_auc_low:+.3f} to {strongest.delta_roc_auc_high:+.3f}; nominal descriptive P={strongest.delong_p_nominal:.3f})."
    )
    overall = f"Across all configurations, the highest observed AUC was {winner.roc_auc:.3f} for {RESULTS_MODALITIES[winner.modality]} with {RESULTS_ALGORITHMS[winner.algorithm]} at k={int(winner.requested_k)}. "
    if (winner.modality, winner.candidate_id) == (
        candidate.modality,
        candidate.candidate_id,
    ):
        overall = ""
    original_text = ""
    if not original.empty:
        own = select_best_k(original)
        b = own[own.modality.str.endswith("_Clinical")].sort_values(
            ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
            ascending=[False, False, True, True, True],
        )
        if not b.empty:
            b = b.iloc[0]
            original_text = f" Restricting logistic candidates to the original unpenalized, unweighted final-fit type, the highest AUC among candidates drawn from combined predictor pools was {b.roc_auc:.3f} for the {RESULTS_MODALITIES[b.modality]} pool at k={int(b.requested_k)}. This restricted curve is reported separately from selection across all three final-fit modes."
    counts = (
        f"Of {len(performance):,} planned fixed-candidate procedures, {complete:,} completed all 25 outer fits and {unavailable:,} were not estimable across the full cohort. "
        f"The per-k registry contains {len(representatives)} complete exploratory representatives. Unavailable procedures remain in the candidate table with their failure reasons and have no pooled performance estimate."
    )
    results = "\n\n".join(
        [
            counts,
            overall + headline,
            comparison + " " + second,
            "All highlighted candidates and k values were selected using the same outer predictions used for evaluation. Conditional intervals and nominal P values do not account for that selection; they do not establish a statistically confirmed advantage."
            + original_text,
        ]
    )
    recap = (
        "In this study, we evaluated fixed ranked subsets of nnU-Net-derived deep MRI features and clinical variables for csPCa prediction. "
        + headline
        + f" Relative to the same-algorithm clinical reference, ΔAUC was {combined.delta_roc_auc:+.3f} using the original matched/capped-k rule and {strongest.delta_roc_auc:+.3f} using the best-observed clinical candidate across k. "
        "These results describe exploratory maxima selected from outer performance and do not establish validated incremental benefit."
    )
    return results, recap


def merge_reference_paragraphs(existing: str, additional: str) -> str:
    """Keep one citation per identical paragraph or shared source URL."""
    paragraphs = []
    seen_text = set()
    seen_urls = set()
    for paragraph in (existing + "\n\n" + additional).split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        normalized = re.sub(r"\s+", " ", paragraph).casefold()
        urls = {
            url.rstrip(".,;)").casefold()
            for url in re.findall(r"https?://\S+", paragraph)
        }
        if normalized in seen_text or urls & seen_urls:
            continue
        paragraphs.append(paragraph)
        seen_text.add(normalized)
        seen_urls.update(urls)
    return "\n\n".join(paragraphs)


def merge_publication_extension(
    tables: dict[str, pd.DataFrame],
    captions: dict[str, str],
    extension: dict[str, Any],
    label: str,
) -> None:
    """An additional analysis cannot replace the existing result registry."""
    required = {
        "tables",
        "captions",
        "methods",
        "results",
        "discussion",
        "limitations",
        "references",
        "manifest",
        "source_paths",
    }
    if required - set(extension):
        raise ValueError(f"{label} extension is missing required fields")
    if set(tables) & set(extension["tables"]) or set(captions) & set(
        extension["captions"]
    ):
        raise ValueError(f"{label} cannot overwrite existing table or figure names")
    for name in ("methods", "results", "discussion", "limitations", "references"):
        if not isinstance(extension[name], str):
            raise ValueError(f"{label} {name} must be text")
    tables.update(extension["tables"])
    captions.update(extension["captions"])


def merge_clinical_utility_registry(
    tables: dict[str, pd.DataFrame], captions: dict[str, str], extension: dict[str, Any]
) -> None:
    merge_publication_extension(tables, captions, extension, "Clinical utility")


def require_missing_data_validation(root: Path) -> dict[str, Any] | None:
    """A planned sensitivity analysis must be complete and current before publication."""
    plan = root / "audit/missing_data_sensitivity_plan.json"
    if not plan.exists():
        return None
    path = root / "audit/missing_data_sensitivity_validation.json"
    if not path.is_file():
        raise ValueError(
            "Planned missing-data sensitivity requires independent verification before publication"
        )
    validation = results_read_json(path)
    if validation.get("status") != "passed" or validation.get("errors"):
        raise ValueError(
            "Missing-data sensitivity has not passed independent verification"
        )
    required = [
        (plan, validation.get("plan_sha256")),
        (
            root / "sensitivity/missing_data/results_manifest.json",
            validation.get("results_manifest_sha256"),
        ),
        (
            root / "code/analyze_results.py",
            validation.get("engine_sha256"),
        ),
    ]
    artifacts = validation.get("artifact_sha256")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Missing-data sensitivity verification lacks artifact hashes")
    for name, digest in artifacts.items():
        item = Path(name)
        required.append((item if item.is_absolute() else root / item, digest))
    for item, digest in required:
        if not digest or not item.is_file() or results_sha(item) != digest:
            raise ValueError(f"Missing-data sensitivity verification is stale: {item}")
    return validation


def write_documents(
    root: Path,
    output: Path,
    performance: pd.DataFrame,
    representatives: pd.DataFrame,
    best: pd.DataFrame,
    top: pd.DataFrame,
    best_clinical: pd.DataFrame,
    original: pd.DataFrame,
    captions: dict[str, str],
    config: dict,
    audit: dict,
    bootstrap: int,
    mode: BuildMode,
    cohort: pd.DataFrame,
    composition: pd.DataFrame | None = None,
    clinical_utility: dict[str, Any] | None = None,
    missing_data: dict[str, Any] | None = None,
    pirads: dict[str, Any] | None = None,
) -> None:
    from docx import Document
    from docx.shared import Inches, Pt

    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    header = build_status(mode) + "\n" + SOURCE_CAVEAT
    n = len(cohort)
    events = int(cohort.y.sum())
    results, recap = describe_results(
        performance, representatives, best, top, best_clinical, original, composition
    )
    method_paragraphs = [
        f"This retrospective single-center exploratory reanalysis included {n} patients, including {events} with clinically significant prostate cancer (csPCa), defined by Gleason sum ≥7. The clinical-variable reference comprised age, total PSA, prostate volume, PSA density, weight and height. Prostate volume and PSA density incorporate MRI-derived volume; this reference is therefore not MRI-free. Three deep-feature configurations (T2-weighted MRI; T2-weighted MRI with DWI/ADC; and T2-weighted MRI with DWI/ADC and DCE) were evaluated with and without these clinical variables. In combined predictor pools, all eligible predictors competed for selection; an individual fitted subset could contain only clinical variables, only deep features, or both. The actual composition of each displayed representative was summarized across its 25 outer fits.",
        "Deep features were extracted from the bottleneck layer of fixed nnU-Net whole-prostate segmentation encoders using supplied whole-prostate ROI masks. Each MRI configuration yielded 960 descriptors: the mean, maximum and population standard deviation of 320 channels. The fixed representation used each record's original held-out-encoder vector from final epoch-1000 checkpoints. DWI inputs included computed high-b-value images (b=1400 and 2000 s/mm²) and ADC; DCE inputs represented early/peak raw signal summaries rather than a full pharmacokinetic model. Previously corrected deep-feature numerical exports were retained. Missing serum total PSA in seven patients was replaced with values from the original first completed MICE dataset; PSA density was derived from completed PSA and observed prostate volume. Feature extraction was fixed before the present downstream validation and was not retrained within its partitions.",
        "Fixed-top-k models were evaluated using the original 25 stratified outer partitions (five folds × five repeats; random seed 42). Within each outer training set, each selector was fitted over five inner folds × five repeats. The completed clinical values were fixed before cross-validation and passed unchanged to every fit; no imputer was fitted within either CV loop. Within each inner training set, preprocessing filtered near-constant predictors (variance <10⁻⁴), applied greedy correlation filtering that excluded predictors with absolute correlation ≥0.9, and standardized the retained predictors for logistic regression. All retained predictors contributed their absolute standardized coefficient (logistic regression) or mean absolute training TreeSHAP value on the raw-margin scale (XGBoost). Within each outer training set, each predictor was ranked solely by its mean absolute importance across the inner fits in which it survived preprocessing, including fitted zero values. Logistic predictors with mean absolute coefficient at or below the declared zero tolerance (10⁻⁶) were omitted from the selectable prefix. Predictors removed by preprocessing had undefined importance and were omitted from that predictor's mean; no minimum eligible-fit threshold was imposed. Exact equal means were ordered alphabetically by feature name for reproducibility, without using frequency or best rank. Each candidate used the first k predictors from this training-derived ranking. Top-15 appearance counts, eligible-fit counts and final inclusion frequencies were reported only as descriptive stability measures and did not determine selection. k was fixed at each value from 1 to 15, or 1 to 6 for the clinical-only reference; k was not selected in the inner loop and insufficient prefixes were not silently shortened.",
        "Logistic ranking used nine balanced penalized selectors: C∈{0.1,0.3,0.5} crossed with l1_ratio∈{0,0.5,1}. For every selector and k, three final-fit modes were evaluated separately: balanced penalized logistic regression using the selector's penalty settings, balanced unpenalized logistic regression, and unweighted unpenalized logistic regression. The latter reproduces the original final-fit type; its restricted results are reported separately. Penalized fits used SAGA; unpenalized fits used L-BFGS. Balanced weights were normalized with an equivalent adjustment to C to preserve the penalized objective; nominal and effective settings are retained in the model metadata. Unpenalized eligibility required full column rank, no complete or quasi-complete separation under a training-only bounded linear-program check, finite coefficients/probabilities, and convergence criteria. These checks concern finite numerical estimation, not statistical stability (Albert and Anderson, 1984). XGBoost used six fixed paired selector/final settings listed in the tuning table, with class weighting derived from the training records of each fit, including the inner training subset for each selector fit. No historical global Optuna-selected settings were imported.",
        "Every eligible fixed candidate was refitted on each outer training set and evaluated on its held-out records. The exact aggregated top-k prefix was retained with the fixed completed values and, for logistic regression, outer-training scaling; no second variance or correlation filter was applied to that prefix. A candidate required all 25 successful fits and exactly five probabilities for every record before any cohort-level estimate was computed. Candidates failing eligibility or lacking the requested prefix remained visible as unavailable, without substitution or averaging fewer repeats. The 14 all-feature controls were refitted using the same completed clinical data, retaining their five-fold, one-repeat inner tuning and the same 25 outer partitions. Thus, all-feature and fixed-k estimates both use the original MICE completion 1, while their selection procedures remain different. No calibration model or decision threshold from the preceding inner-selected-k procedure was reused; this report evaluates raw probabilities.",
        f"Primary numerical summaries were ROC AUC, non-interpolated average precision and Brier score of each record's arithmetic mean of its five held-out probabilities. Thus, the analysis included {n} records, not {n * 5} independent observations. Pooled metrics within each repeat, their mean, sample standard deviation and range describe supplementary split variation. For display at each modality/algorithm/k, the representative was selected by descending outer AUC, descending average precision, ascending Brier score and ascending candidate label; the best-observed k was then highlighted descriptively. The original clinical comparator used the highest available clinical k≤min(k,6), with its actual k disclosed. A separate comparison used the best-observed clinical candidate across k within the same algorithm.",
        f"Conditional 95% intervals used {bootstrap:,} stratified record-bootstrap samples of fixed chosen predictions, retaining the observed class counts. Resampling did not repeat fitting, representative selection or k selection. Paired DeLong P values were nominal descriptive post-selection summaries. The expanded fixed-k scan does not inherit the preceding 12-comparison Holm family, and no confirmatory multiplicity-adjusted claims were made. Overlapping training samples, prior exploration and source dependence further limit inferential calibration. Four records from two duplicated MRI-source pairs were retained by design following the authorized scope; distinct record identifiers do not establish independent image sources, and the direction and magnitude of resulting bias are unknown.",
    ]
    limits = (
        f"The retrospective single-center sample contained only {events} csPCa outcomes, limiting the precision and stability of high-dimensional model estimates. More importantly, representatives and highlighted k values were chosen using outer performance in a previously explored cohort. Reporting the full candidate scan and training-local ranking makes this selection transparent but does not remove optimism. Conditional bootstrap intervals and nominal DeLong P values omit selection and retraining uncertainty, condition on observed class proportions, and are not confirmatory inference. Independent external validation of a frozen selection rule is required.\n\n"
        "Four retained records from two duplicated MRI-source pairs have unresolved source-to-patient assignment and can cross training and evaluation partitions. This can violate independence and bias performance in an unknown direction. Fixed upstream encoder features were not refitted within the present partitions, and supplied whole-prostate masks remain an input requirement with incomplete initialization/editing provenance. These results therefore do not establish fully independent end-to-end imaging performance.\n\n"
        "Feature pooling discards spatial information, computed high-b DWI and raw DCE summaries may not retain all diagnostically relevant information, and channel indices from separately trained encoders do not establish shared biological meaning. Mean importance can be high for predictors retained in very few inner fits, and a predictor removed during correlation filtering has no coefficient or SHAP value in that fit. Eligible-fit counts therefore qualify these rankings; pooling 625 overlapping inner fits is descriptive and does not establish a stable biomarker signature. Unpenalized refits can yield large coefficients or extreme probabilities in this small-event setting despite passing finite-estimation and convergence checks; such checks do not establish statistical stability. Discrimination and probability accuracy are reported separately. The clinical reference includes MRI-derived volumetric information, and differences between configurations cannot establish the clinical dispensability of DCE."
    )
    discussion = (
        recap + "\n\n"
        "Differences between compact and all-feature estimates have several possible explanations. Restricting the predictor set may reduce redundant or noisy variables, but it may also discard weak signals that are useful jointly. Ranking variability with few events, changes in the final logistic fit, and model-specific nonlinear effects may alter which configurations benefit. In addition, the fixed-k maxima contain explicit outer-result selection whereas the refitted all-feature controls use their established inner-selection procedure. These are plausible explanations, not demonstrated mechanisms; this comparison cannot isolate a causal benefit of feature reduction or support a uniform claim that one MRI configuration is superior.\n\n"
        "The analysis retains training-local feature filtering, scaling and ranking, reports unavailable fits, and evaluates discrimination alongside average precision and Brier score. Imputation is a fixed preprocessing step performed before cross-validation. The comparison with the preceding mean-importance revision preserves corrected deep features, candidate settings, ranking rules and evaluation partitions, while replacing fold-specific median imputation with the original completed MICE dataset. Differences therefore include downstream changes in filtering, ranking, fitting and candidate availability. Comparing separately selected highest AUCs additionally changes candidate identity and does not isolate the effect of imputation or demonstrate that one imputation method is superior.\n\n"
        "Large multicenter evaluations such as PI-CAI support the study of AI-assisted prostate MRI diagnosis, but their diagnostic tasks and validation designs differ from the present reuse of segmentation bottleneck features. Similarly, the PRIME trial's comparison of biparametric and multiparametric MRI does not establish that the DCE summaries evaluated here lack incremental predictive information. Future work should resolve source assignment, prespecify a reproducible feature-selection and fitting procedure, and test a locked model in an independent cohort before any clinical application."
    )
    t = top.iloc[0]
    b = best_clinical.iloc[0]
    abstract = f"Objective: To explore fixed ranked subsets of nnU-Net-derived deep MRI features with clinical variables for clinically significant prostate cancer (csPCa) prediction. Methods: {n} patients ({events} with csPCa) were evaluated using five-fold cross-validation repeated five times, with the original MICE completion 1 fixed before cross-validation. Ranking used mean absolute importance across eligible fits among 25 inner fits; fixed k=1–15 (clinical k=1–6) and retained logistic/XGBoost candidates were evaluated using within-record mean raw probabilities. Displayed representatives and k were selected from outer performance. Results: The best-observed candidate drawn from a combined predictor pool achieved AUC {t.model_auc:.3f}, compared with {t.clinical_auc:.3f} for the same-algorithm clinical reference at k={int(t.clinical_k)} and {b.clinical_auc:.3f} for that algorithm's best-observed clinical candidate across k. All comparisons were descriptive post-selection summaries. Conclusion: The fixed-k scan characterizes promising candidates for future testing but does not establish validated incremental benefit. Prior exploration, limited events, outer-result selection and outcome-informed imputation before cross-validation prevent confirmatory interpretation."
    if composition is not None:
        selected_composition = composition[
            (composition.modality == t.modality)
            & (composition.candidate_id == t.candidate_id)
        ].iloc[0]
        abstract = abstract.replace(
            "All comparisons were descriptive post-selection summaries.",
            describe_composition(selected_composition)
            + " All comparisons were descriptive post-selection summaries.",
        )
    if mode.partial:
        abstract = (
            "Partial diagnostic build only. No publication conclusions can be drawn.\n\n"
            + abstract
        )
        results = (
            "Partial diagnostic build only; incomplete-run summaries must not be used as final results.\n\n"
            + results
        )
    refs = results_read_json(root / "audit/verified_method_references.json")
    references = (
        "\n\n".join(row["citation"] + " " + row["url"] for row in refs)
        + "\n\n"
        + REFERENCES[0]
    )
    if pirads is not None:
        reference = pirads["tables"]["pirads_summary"].iloc[0]
        comparison = pirads["tables"]["pirads_principal_comparison"]
        selected = comparison[
            (comparison.modality == t.modality)
            & (comparison.candidate_id == t.candidate_id)
        ].iloc[0]
        p_text = (
            "<.001"
            if selected.delong_p_nominal < 0.001
            else f"={selected.delong_p_nominal:.3f}"
        )
        sentence = (
            f" Recorded PI-RADS scores had an AUC of {reference.roc_auc:.3f} (95% CI, {reference.roc_auc_low:.3f}–{reference.roc_auc_high:.3f}); "
            f"the highest observed combined model had a paired ΔAUC of {selected.delta_roc_auc:+.3f} versus PI-RADS (nominal DeLong P{p_text})."
        )
        abstract = abstract.replace(" Conclusion:", sentence + " Conclusion:")
    for extension in (pirads, clinical_utility, missing_data):
        if extension is None:
            continue
        method_paragraphs.append(extension["methods"])
        results += "\n\n" + extension["results"]
        discussion += "\n\n" + extension["discussion"]
        limits += "\n\n" + extension["limitations"]
        references = merge_reference_paragraphs(references, extension["references"])
    verification = "Before submission, the authors must verify recruitment dates, inclusion/exclusion criteria, pathology/reference-standard pathway, biopsy/treatment timing, ethics approval/consent details, and clinical variable definitions. Source-to-patient ownership of duplicated MRI examinations remains unresolved. Confirm mask generation/manual-editing provenance and scanner/acquisition details against source records. These are factual verification items and are not replaced by statistical reanalysis."
    if pirads is not None:
        verification += " Verify the PI-RADS version, reader experience, reading/blinding procedure, and rule used to assign the recorded patient-level score; these details are not established by the available score table."
    texts = dict(
        abstract=abstract,
        methods="\n\n".join(method_paragraphs),
        results=results,
        discussion=discussion,
        limitations=limits,
        figure_captions="\n\n".join(
            f"Figure {i}. {name.replace('_', ' ').title()}. {caption}"
            for i, (name, caption) in enumerate(captions.items(), 1)
        ),
        references=references,
        author_verification=verification,
    )
    for name, text in texts.items():
        (reports / f"{name}.txt").write_text(
            header + "\n\n" + text + "\n", encoding="utf-8"
        )
    title = "Prostate MRI prediction using original MICE-completed clinical data"
    sections = [
        "abstract",
        "methods",
        "results",
        "discussion",
        "limitations",
        "figure_captions",
        "references",
        "author_verification",
    ]
    full = (
        header
        + "\n\n"
        + title
        + "\n\n"
        + "\n\n".join(
            name.replace("_", " ").title() + "\n\n" + texts[name] for name in sections
        )
    )
    (reports / "publication_draft.txt").write_text(full + "\n", encoding="utf-8")
    document = Document()
    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = Pt(10)
    document.sections[0].header.paragraphs[
        0
    ].text = "Exploratory fixed-k reanalysis — original completed MICE data"
    document.add_heading(title, 0)
    document.add_paragraph(SOURCE_CAVEAT)
    for section in sections:
        document.add_heading(section.replace("_", " ").title(), 1)
        for paragraph in texts[section].split("\n\n"):
            document.add_paragraph(paragraph)
    document.add_heading(
        "Best-observed fixed-k candidates by predictor pool (post-selection)", 1
    )
    table = document.add_table(rows=1, cols=7)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(
        table.rows[0].cells,
        ["Predictor pool", "Algorithm", "k", "Final fit", "AUC", "AP", "Brier"],
    ):
        cell.text = label
    for _, row in best.iterrows():
        values = [
            RESULTS_MODALITIES[row.modality],
            RESULTS_ALGORITHMS[row.algorithm],
            str(int(row.requested_k)),
            COMPACT_REFIT_MODES.get(row.refit_mode, row.refit_mode),
            f"{row.roc_auc:.3f}",
            f"{row.average_precision:.3f}",
            f"{row.brier:.3f}",
        ]
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    document_figures = [
        "fixed_k_roc_auc",
        "original_logistic_final_fit_subset",
        "fixed_k_pipeline",
    ]
    if pirads is not None:
        document.add_heading("PI-RADS comparison", 1)
        table = document.add_table(rows=1, cols=4)
        table.style = "Light Shading Accent 1"
        for cell, label in zip(
            table.rows[0].cells, ["Model", "AUC", "ΔAUC vs PI-RADS", "Nominal P"]
        ):
            cell.text = label
        for _, row in pirads["tables"]["pirads_principal_comparison"].iterrows():
            label = RESULTS_ALGORITHMS[row.algorithm] + (
                " — combined"
                if row.principal_role == "best_combined"
                else " — clinical"
            )
            values = [
                label,
                f"{row.model_auc:.3f}",
                f"{row.delta_roc_auc:+.3f}",
                "<.001"
                if row.delong_p_nominal < 0.001
                else f"{row.delong_p_nominal:.3f}",
            ]
            for cell, value in zip(table.add_row().cells, values):
                cell.text = value
        document.add_paragraph(
            f"PI-RADS AUC {reference.roc_auc:.3f} (95% CI, {reference.roc_auc_low:.3f}–{reference.roc_auc_high:.3f}). Comparisons use the same patients and are exploratory; model selection and retraining uncertainty are not included."
        )
    for extension in (pirads, clinical_utility, missing_data):
        if extension is not None:
            document_figures.extend(extension["captions"])
    for name in document_figures:
        document.add_page_break()
        document.add_heading(name.replace("_", " ").title(), 1)
        document.add_picture(str(output / "figures" / f"{name}.png"), width=Inches(6))
        document.add_paragraph(captions[name])
    document.save(reports / "publication_draft.docx")


def compare_prior_imputation(
    root: Path,
    performance: pd.DataFrame,
    best: pd.DataFrame,
    output: Path,
    mode: BuildMode,
) -> tuple[dict[str, pd.DataFrame], dict[str, str], list[Path]]:
    """Keep identical-candidate contrasts distinct from reselected maxima."""
    configured = results_read_json(root / "protocol.json").get(
        "prior_comparison_revision"
    )
    if not configured:
        return {}, {}, []
    prior = root / configured / "publication/tables"
    sources = [
        prior / "all_candidate_performance.csv",
        prior / "best_observed_k_registry.csv",
    ]
    old = results_read_csv(sources[0])
    old_best = results_read_csv(sources[1])
    fields = RESULTS_KEYS + [
        "algorithm",
        "requested_k",
        "refit_mode",
        "status",
        "roc_auc",
        "average_precision",
        "brier",
    ]
    matched = old[fields].merge(
        performance[fields],
        on=RESULTS_KEYS,
        suffixes=("_fold_median", "_fixed_mice"),
        validate="one_to_one",
    )
    if len(matched) != 3168:
        raise ValueError(
            "Imputation comparison must retain every planned fixed candidate"
        )
    for name in ("algorithm", "requested_k", "refit_mode"):
        if not matched[name + "_fold_median"].equals(matched[name + "_fixed_mice"]):
            raise ValueError(
                "Candidate definitions changed in imputation comparison: " + name
            )
    for metric in ("roc_auc", "average_precision", "brier"):
        matched[metric + "_difference"] = (
            matched[metric + "_fixed_mice"] - matched[metric + "_fold_median"]
        )
    matched["comparison_scope"] = (
        "same_candidate_settings; imputation_change_includes_downstream_ranking_fit_and_availability_changes"
    )
    fields = [
        "modality",
        "algorithm",
        "candidate_id",
        "requested_k",
        "refit_mode",
        "roc_auc",
        "average_precision",
        "brier",
    ]
    maxima = old_best[fields].merge(
        best[fields],
        on=["modality", "algorithm"],
        suffixes=("_fold_median", "_fixed_mice"),
        validate="one_to_one",
    )
    if len(maxima) != 14:
        raise ValueError("Imputation comparison needs all 14 pool/algorithm maxima")
    for metric in ("roc_auc", "average_precision", "brier"):
        maxima[metric + "_difference"] = (
            maxima[metric + "_fixed_mice"] - maxima[metric + "_fold_median"]
        )
    maxima["comparison_scope"] = (
        "independently_outer_selected_maxima; candidate_identity_may_differ; descriptive_not_selection_adjusted"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True)
    for ax, algorithm in zip(axes, RESULTS_ALGORITHMS):
        rows = (
            maxima[maxima.algorithm == algorithm]
            .set_index("modality")
            .reindex(list(RESULTS_MODALITIES))
        )
        for i, (modality, row) in enumerate(rows.iterrows()):
            ax.plot(
                [row.roc_auc_fold_median, row.roc_auc_fixed_mice],
                [i, i],
                color="#9CA3AF",
                lw=2,
            )
            ax.plot(
                row.roc_auc_fold_median,
                i,
                "s",
                color="#6B7280",
                label="Previous fold-median" if i == 0 else None,
            )
            ax.plot(
                row.roc_auc_fixed_mice,
                i,
                "o",
                color="#287A9F",
                label="Original MICE completion 1" if i == 0 else None,
            )
        ax.set_yticks(range(7), list(RESULTS_MODALITIES.values()), fontsize=8)
        ax.invert_yaxis()
        ax.set(
            xlabel="AUC of five-repeat mean probabilities",
            title=RESULTS_ALGORITHMS[algorithm],
            xlim=(0, 1),
        )
        ax.grid(axis="x", alpha=0.15)
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(
        "Imputation approaches: separately selected best-observed candidates",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    statistics_save_figure(
        fig, output / "figures", "prior_median_vs_original_mice", mode
    )
    captions = {
        "prior_median_vs_original_mice": "Previous fold-median and current original MICE completion 1 analyses use the same corrected deep-feature inputs, mean-importance ranking rules, training partitions and candidate settings. Imputed PSA and derived PSA density differ; ranking and model fits were repeated. The plotted maxima are selected independently from each revision's outer results, so candidate identity and k may differ. This descriptive comparison does not establish prospective superiority. The companion same-candidate table includes all 3,168 planned procedures and their availability."
    }
    return (
        {
            "prior_median_vs_original_mice": matched,
            "prior_median_vs_original_mice_best": maxima,
        },
        captions,
        sources,
    )


def run_analysis(root: Path, workers: int, bootstrap: int, seed: int) -> None:
    """Run the full analysis against the prepared run's frozen code."""

    def run(step, *options):
        command = [
            sys.executable,
            "-B",
            str(root / "code/analyze_results.py"),
            "--step",
            step,
            "--revision",
            str(root),
            *map(str, options),
        ]
        print(f"Running {step}", flush=True)
        subprocess.run(command, check=True)

    run("verify-models", "--workers", workers)
    run("clinical", "--prepare-plan")
    run("pirads", "--prepare-plan")
    if not (root / "audit/missing_data_sensitivity_plan.json").exists():
        run(
            "sensitivity",
            "--prepare-plan",
            "--candidate-metrics",
            root / "audit/fixed_k_independent_candidate_metrics.csv",
        )
    run("sensitivity", "--pilot")
    run("sensitivity", "--workers", workers)
    run("verify-sensitivity")
    run("stability")
    run("report", "--bootstrap", bootstrap, "--seed", seed)
    run("verify-models", "--publication-only")
    run("export", "--canonical-only")
    run("verify-models", "--publication-only")
    run("verify-pirads", "--include-packaged")
    run("rankings")
    run("verify-rankings")
    run("imputation")


def results_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run verification, sensitivity refits, statistics, figures and report export.",
    )
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    root = args.revision.resolve()
    if args.run_all:
        if args.allow_partial or args.output_dir is not None or args.bootstrap < 5000:
            parser.error(
                "--run-all requires complete outputs and at least 5000 bootstrap draws"
            )
        run_analysis(root, args.workers, args.bootstrap, args.seed)
        return
    output = (args.output_dir or root / "publication").resolve()
    if args.bootstrap < 2 or (not args.allow_partial and args.bootstrap < 5000):
        raise ValueError(
            "Final reports require at least 5,000 bootstrap draws; smaller smoke builds require --allow-partial"
        )
    if args.allow_partial and output == root / "publication":
        raise ValueError("Partial diagnostics require a separate --output-dir")
    audit = results_read_json(root / "audit/publication_status.json")
    mode = authorized_mode(audit, args.allow_partial)
    model_validation = None if args.allow_partial else require_model_validation(root)
    missing_data_validation = require_missing_data_validation(root)
    config = results_read_json(root / "protocol.json")
    cohort = results_read_csv(root / "data/Clinical_Only.csv")[["patient_id", "y"]]
    if (
        len(cohort) != 100
        or cohort.patient_id.duplicated().any()
        or int(cohort.y.sum()) != 15
    ):
        raise ValueError("Cohort differs from the frozen 100-record/15-outcome design")
    assignments = expected_assignments(
        results_read_json(root / "results/outer_splits.json"), cohort
    )
    predictions = results_read_csv(root / "results/predictions.csv")
    statuses = results_read_csv(root / "results/candidate_statuses.csv")
    performance, patient = summarize_candidates(
        predictions, statuses, assignments, cohort, args.allow_partial
    )
    if not args.allow_partial and len(performance) != 3168:
        raise ValueError("Expected all 3,168 planned fixed candidates")
    representatives = results_select_representatives(performance)
    if representatives.empty:
        raise ValueError(
            "No fully evaluated candidates are available for report generation"
        )
    intervals = representative_intervals(
        representatives, patient, args.bootstrap, args.seed
    )
    best = select_best_k(intervals)
    paired = paired_representatives(representatives, patient)
    paired["comparator_rule"] = (
        "highest_available_clinical_k_at_or_below_min_requested_k_6"
    )
    top = top_comparison(representatives, patient, paired, args.bootstrap, args.seed)
    best_clinical = best_clinical_comparison(
        representatives, patient, args.bootstrap, args.seed
    )
    original = results_select_representatives(
        performance[
            (performance.algorithm == "logistic")
            & (performance.refit_mode == "unpenalized_unweighted")
        ]
    )
    repeat, repeat_summary = repeat_performance(predictions, representatives)
    controls, control_patient = load_controls(root, assignments, cohort)
    previous = historical_comparison(root, best, controls)
    tuning, modes = grid_tables(config)
    composition = representative_feature_composition(
        representatives, statuses, config["clinical_features"]
    )
    availability = (
        statuses.groupby(
            ["modality", "algorithm", "refit_mode", "requested_k", "status", "reason"],
            dropna=False,
        )
        .size()
        .rename("outer_fit_count")
        .reset_index()
    )
    frequencies = (
        representatives.groupby(["modality", "algorithm", "refit_mode"])
        .size()
        .rename("represented_k_count")
        .reset_index()
    )
    for name in ("tables", "curves", "figures", "reports"):
        (output / name).mkdir(parents=True, exist_ok=True)
    # Derived package files must be rebuilt after the new source reports are verified.
    for name in (
        "publication_text_only.docx",
        "model_development_summary.docx",
        "methods_explained.docx",
        "publication_draft.pdf",
    ):
        (output / "reports" / name).unlink(missing_ok=True)
    (output / "tables/analysis_tables.xlsx").unlink(missing_ok=True)
    tables = {
        "all_candidate_performance": performance,
        "representative_registry": representatives,
        "representative_performance": intervals,
        "best_observed_k_registry": best,
        "paired_representatives_vs_clinical": paired,
        "top_combined_vs_clinical": top,
        "top_model_vs_best_clinical": best_clinical,
        "original_final_fit_representatives": original,
        "original_final_fit_best_observed_k": select_best_k(original),
        "representative_repeat_performance": repeat,
        "representative_repeat_summary": repeat_summary,
        "all_feature_control_performance": controls,
        "prior_nested_vs_fixed_k": previous,
        "candidate_availability": availability,
        "representative_refit_mode_frequency": frequencies,
        "representative_feature_composition": composition,
        "tuning_grid": tuning,
        "compact_final_refit_grid": modes,
    }
    if previous.empty:
        tables.pop("prior_nested_vs_fixed_k", None)
    cohort_import = root / "audit/cohort_table_import.json"
    if cohort_import.exists():
        cohort_provenance = results_read_json(cohort_import)
        for key in ("source", "imported"):
            path = Path(cohort_provenance[key + "_path"])
            if results_sha(path) != cohort_provenance[key + "_sha256"]:
                raise ValueError("Unchanged cohort table import hash differs")
    historical = root / "audit/historical_fixed_k_references.csv"
    if historical.exists():
        tables["original_historical_fixed_k_references"] = results_read_csv(historical)
    for name, frame in tables.items():
        export_table(frame, output / "tables" / f"{name}.csv", mode)
    export_table(patient, output / "curves/patient_averaged_predictions.csv", mode)
    export_table(
        control_patient,
        output / "curves/all_feature_control_averaged_predictions.csv",
        mode,
    )

    pirads = build_pirads_publication(
        root, output, args.bootstrap, args.seed, mode=mode
    )
    captions = plot_artifacts(
        intervals,
        patient,
        performance,
        controls,
        best,
        top,
        previous,
        output / "figures",
        mode,
        pirads,
    )
    name, caption = original_fit_figure(
        representatives, original, output / "figures", mode
    )
    captions[name] = caption
    comparison_tables, comparison_captions, comparison_sources = (
        compare_prior_imputation(root, performance, best, output, mode)
    )
    tables.update(comparison_tables)
    captions.update(comparison_captions)
    for name, frame in comparison_tables.items():
        export_table(frame, output / "tables" / f"{name}.csv", mode)
    for figure_name in captions:
        captions[figure_name] += (
            " Configuration labels identify available predictor pools; selected subsets may contain only one feature type."
        )
    merge_publication_extension(tables, captions, pirads, "PI-RADS comparison")

    clinical_utility = build_clinical_utility(
        root, output, args.bootstrap, args.seed, mode=mode
    )
    merge_clinical_utility_registry(tables, captions, clinical_utility)
    missing_data = None
    if missing_data_validation is not None:
        missing_data = build_missing_data_publication(root, output)
        merge_publication_extension(
            tables, captions, missing_data, "Missing-data sensitivity"
        )
    write_documents(
        root,
        output,
        performance,
        intervals,
        best,
        top,
        best_clinical,
        original,
        captions,
        config,
        audit,
        args.bootstrap,
        mode,
        cohort,
        composition,
        clinical_utility,
        missing_data,
        pirads,
    )
    supplemental = []
    for name in (
        "audit/fixed_k_stability.json",
        "audit/fixed_k_stability.csv",
        "code/analyze_results.py",
    ):
        source = root / name
        if source.exists():
            (output / "supplementary").mkdir(exist_ok=True)
            shutil.copy2(source, output / "supplementary" / source.name)
            supplemental.append(source)
    inputs = [
        root / "protocol.json",
        root / "data/Clinical_Only.csv",
        root / "results/predictions.csv",
        root / "results/candidate_statuses.csv",
        root / "results/outer_splits.json",
        root / "results/all_feature_control_predictions.csv",
        root / "results/all_feature_control_manifest.json",
        root / "audit/publication_status.json",
        root / "audit/verified_method_references.json",
    ]
    if (output / "tables/cohort_characteristics.csv").exists():
        tables["cohort_characteristics"] = None
        inputs.append(output / "tables/cohort_characteristics.csv")
    if cohort_import.exists():
        inputs.extend([cohort_import, Path(cohort_provenance["source_path"])])
    inputs.extend(supplemental)
    inputs.extend(comparison_sources)
    inputs.extend(
        [
            Path(__file__).resolve(),
            root / "audit/pirads_addition_plan.json",
        ]
    )
    for source in pirads["source_paths"]:
        source = Path(source)
        inputs.append(source if source.is_absolute() else root / source)
    inputs.extend(
        [
            Path(__file__).resolve(),
            root / "audit/clinical_utility_plan.json",
        ]
    )
    for source in clinical_utility["source_paths"]:
        source = Path(source)
        inputs.append(source if source.is_absolute() else root / source)
    if missing_data is not None:
        inputs.extend(
            [
                Path(__file__).resolve(),
                root / "audit/missing_data_sensitivity_plan.json",
                root / "audit/missing_data_sensitivity_validation.json",
                root / "audit/missing_data_sensitivity_results.json",
                root / "sensitivity/missing_data/results_manifest.json",
            ]
        )
        for source in missing_data["source_paths"]:
            source = Path(source)
            inputs.append(source if source.is_absolute() else root / source)
    if config.get("prior_nested_revision"):
        inputs.append(
            root
            / config["prior_nested_revision"]
            / "publication/tables/performance_summary.csv"
        )
    for path in (root / "results/aggregation_manifest.json", historical):
        if path.exists():
            inputs.append(path)
    inputs = list(dict.fromkeys(path.resolve() for path in inputs))
    manifest = dict(
        clinical_utility=clinical_utility["manifest"],
        analysis_status=build_status(mode),
        source_caveat=SOURCE_CAVEAT,
        validation=dict(
            n_records=len(cohort),
            events=int(cohort.y.sum()),
            outer_splits=25,
            repeats=5,
            predictions_per_record=5,
            candidates=len(performance),
            complete_candidates=int((performance.status == "complete").sum()),
            unavailable_candidates=int((performance.status != "complete").sum()),
            representatives=len(representatives),
        ),
        bootstrap_samples=args.bootstrap,
        bootstrap_seed=args.seed,
        selection_rule=SELECTION_RULE,
        primary_estimand="ROC AUC, average precision and Brier score of within-record mean of five raw OOF probabilities",
        probability="raw_only",
        candidate_completion_rule="all_25_outer_fits_and_five_predictions_per_100_records",
        clinical_reference_rules=[
            "highest_available_k_at_or_below_min_requested_k_6",
            "best_observed_clinical_candidate_across_k_within_same_algorithm",
        ],
        inference_scope="Conditional fixed-prediction intervals and nominal descriptive post-selection DeLong; no Holm correction; not confirmatory",
        interval_scope=RESULTS_CI_SCOPE,
        feature_representation="fixed_corrected_original_heldout_encoder_vectors_no_upstream_refitting",
        fixed_k_inner_design="5_folds_5_repeats_25_ranking_fits",
        feature_ranking_rule="mean_absolute_importance_across_eligible_inner_fits_including_zero; exact_ties_feature_name_only; frequency_descriptive_only",
        all_feature_control_inner_design="refitted_5_folds_1_repeat",
        missing_data_policy=config["missing_data_policy"],
        primary_imputation=1,
        original_mice=config["original_mice"],
        imputation_inference_scope="outcome_informed_completed_data_before_CV; no_nested_imputation; sensitivity_not_Rubin_pooled",
        source_artifacts=[dict(path=str(p), sha256=results_sha(p)) for p in inputs],
        builder_sha256=results_sha(Path(__file__)),
        statistical_helpers_sha256=results_sha(Path(__file__)),
        figures=captions,
        generated_tables=list(tables),
        model_validation_file=str(validation_path(root)) if model_validation else None,
        model_validation_stage=model_validation.get("stage")
        if model_validation
        else "partial_without_model_clearance",
    )
    if missing_data is not None:
        manifest["missing_data_sensitivity"] = missing_data["manifest"]
    manifest["pirads_comparison"] = pirads["manifest"]
    (output / "publication_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                status=manifest["analysis_status"],
                output=str(output),
                **manifest["validation"],
            )
        )
    )


# Pirads


PIRADS_KEYS = ["modality", "candidate_id"]
PIRADS_SCOPE = (
    "exploratory_comparison_of_frozen_model_predictions_with_recorded_ordinal_PI-RADS"
)
PIRADS_CI_SCOPE = "conditional_paired_stratified_patient_bootstrap; omits_retraining_and_model_selection"
INFERENCE = (
    "nominal_two_sided_paired_DeLong; no_multiplicity_adjustment; not_confirmatory"
)
PIRADS_COLOR = "#111827"


def pirads_prepare_plan(root):
    """Bind the PI-RADS extension to the completed original-MICE rerun."""
    root = Path(root).resolve()
    clinical_plan = clinical_prepare_plan(root)
    reference = load_reference(root)
    required = [
        "results/predictions.csv",
        "results/candidate_statuses.csv",
        "results/outer_splits.json",
        "results/all_feature_control_predictions.csv",
        "results/aggregation_manifest.json",
        "protocol.json",
        "data/Clinical_Only.csv",
        "data/pirads.csv",
        "source/clinical_imputation_1.csv",
        "source/Dataset Original.xlsx",
        "audit/original_mice_inputs.json",
    ]
    hashes = {name: results_sha(root / name) for name in required}
    path = root / "audit/pirads_addition_plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("frozen_sha256") == hashes:
            return old
        if (root / "audit/pirads_comparison_results.json").exists():
            raise ValueError("Cannot replace the PI-RADS plan after outputs exist")
    plan = dict(
        status="planned",
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope="Ordinal PI-RADS reference and paired comparisons with new original-MICE rerun predictions; the comparison does not refit or select models",
        preservation_policy="fresh_revision_with_frozen_original_MICE_rerun",
        previous_revision_preserved=clinical_plan["previous_revision_preserved"],
        missing_data_policy="fixed_completed_mice",
        primary_completed_dataset=1,
        controls="newly_refitted_original_MICE_all_feature_controls",
        n_patients=len(reference),
        events=int(reference.y.sum()),
        bootstrap_samples=5000,
        bootstrap_seed=20261018,
        frozen_sha256=hashes,
    )
    path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return plan


def _identity_check(frame, label):
    if "patient_id" not in frame or frame.patient_id.isna().any():
        raise ValueError(f"{label}: missing patient IDs")
    values = frame.patient_id.astype(str)
    if values.str.strip().ne(values).any() or values.str.len().eq(0).any():
        raise ValueError(f"{label}: invalid patient IDs")
    if values.duplicated().any():
        raise ValueError(f"{label}: duplicate patient IDs")
    return values


def align_reference(cohort, reference, expected_n=None, expected_events=None):
    """Validate source IDs/labels and retain missing PI-RADS as unavailable."""
    cohort, reference = cohort.copy(), reference.copy()
    if "y" not in cohort or not cohort.y.isin([0, 1]).all():
        raise ValueError("Cohort requires complete binary outcomes")
    cohort["patient_id"] = _identity_check(cohort, "Cohort")
    reference["patient_id"] = _identity_check(reference, "PI-RADS")
    if set(reference.patient_id) - set(cohort.patient_id):
        raise ValueError("PI-RADS includes unexplained extra patient IDs")
    if "y" not in reference or not reference.y.isin([0, 1]).all():
        raise ValueError("PI-RADS source requires complete binary outcomes")
    if not np.array_equal(
        reference.y, reference.patient_id.map(cohort.set_index("patient_id").y)
    ):
        raise ValueError("PI-RADS outcomes disagree with cohort labels")
    if "PI-RADS" not in reference:
        raise ValueError("PI-RADS score column is missing")
    score = pd.to_numeric(reference["PI-RADS"], errors="coerce")
    if (reference["PI-RADS"].notna() & score.isna()).any():
        raise ValueError("PI-RADS contains nonnumeric scores")
    available = score.notna()
    if not score[available].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("PI-RADS scores must be integer categories 1 to 5")
    reference["pirads_score"] = score
    result = cohort[["patient_id", "y"]].merge(
        reference[["patient_id", "pirads_score"]],
        on="patient_id",
        how="left",
        validate="one_to_one",
    )
    result = result.sort_values("patient_id").reset_index(drop=True)
    result["pirads_available"] = result.pirads_score.notna()
    if expected_n is not None and len(result) != expected_n:
        raise ValueError("Unexpected cohort size")
    if expected_events is not None and int(result.y.sum()) != expected_events:
        raise ValueError("Unexpected cohort event count")
    evaluated = result[result.pirads_available]
    if evaluated.y.nunique() != 2:
        raise ValueError("PI-RADS evaluation requires both outcomes")
    return result


def load_reference(root):
    """Return the audited 100-patient reference in patient-ID order."""
    root = Path(root)
    return align_reference(
        results_read_csv(root / "data/Clinical_Only.csv"),
        results_read_csv(root / "data/pirads.csv"),
        100,
        15,
    )


def align_predictions(predictions, reference):
    """Require complete frozen predictions, then restrict to available scores."""
    predictions = predictions.copy()
    predictions["patient_id"] = _identity_check(predictions, "Predictions")
    if set(predictions.patient_id) != set(reference.patient_id):
        raise ValueError("Prediction patient coverage differs from the full cohort")
    predictions = (
        predictions.set_index("patient_id").loc[reference.patient_id].reset_index()
    )
    if "y" not in predictions or not np.array_equal(predictions.y, reference.y):
        raise ValueError("Prediction outcomes disagree with cohort labels")
    if "n_predictions" not in predictions or not predictions.n_predictions.eq(5).all():
        raise ValueError("Exactly five held-out probabilities per patient are required")
    p = predictions.probability_raw.to_numpy(float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Model probabilities must be finite and in [0, 1]")
    predictions["pirads_score"] = reference.pirads_score.to_numpy()
    return predictions[reference.pirads_available.to_numpy()].reset_index(drop=True)


def ordinal_threshold_metrics(y, score, threshold):
    """Classification metrics at an ordinal cutoff; undefined values stay NaN."""
    y, score = np.asarray(y), np.asarray(score, float)
    if (
        y.ndim != 1
        or y.shape != score.shape
        or not len(y)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Expected aligned binary outcomes and ordinal scores")
    if not np.isin(score, [1, 2, 3, 4, 5]).all() or threshold not in [2, 3, 4, 5]:
        raise ValueError("Invalid ordinal PI-RADS scores or cutoff")
    positive = score >= threshold
    tp, fp = int(np.sum(positive & (y == 1))), int(np.sum(positive & (y == 0)))
    tn, fn = int(np.sum(~positive & (y == 0))), int(np.sum(~positive & (y == 1)))
    row = dict(
        threshold=int(threshold),
        decision_rule=f"PI-RADS >= {threshold}",
        n_patients=len(y),
        events=int(y.sum()),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        positive_assessments=tp + fp,
        negative_assessments=tn + fn,
        interval_method="Wilson 95% binomial confidence interval",
    )
    for name, numerator, denominator in [
        ("sensitivity", tp, tp + fn),
        ("specificity", tn, tn + fp),
        ("ppv", tp, tp + fp),
        ("npv", tn, tn + fn),
    ]:
        row[name] = numerator / denominator if denominator else np.nan
        row[name + "_low"], row[name + "_high"] = wilson_interval(
            numerator, denominator
        )
    return row


def auc_draws(y, score, weights):
    """Exact weighted AUC for arbitrary ordered scores, with half credit to ties."""
    y, score, weights = np.asarray(y), np.asarray(score, float), np.asarray(weights)
    if (
        y.ndim != 1
        or y.shape != score.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(score).all()
    ):
        raise ValueError("Invalid outcome/score arrays")
    if (
        weights.ndim != 2
        or weights.shape[1] != len(y)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Invalid bootstrap weights")
    positive, negative = y == 1, y == 0
    wp, wn = weights[:, positive].astype(float), weights[:, negative].astype(float)
    denominators = wp.sum(axis=1) * wn.sum(axis=1)
    if (denominators <= 0).any():
        raise ValueError("Each bootstrap sample must contain both outcomes")
    kernel = (score[positive, None] > score[None, negative]).astype(float)
    kernel += 0.5 * (score[positive, None] == score[None, negative])
    return np.sum((wp @ kernel) * wn, axis=1) / denominators


def compare_scores(y, probability, score, weights, reference_draws=None):
    """Paired AUC differences; both scores use exactly the same resampling."""
    y, probability, score = map(np.asarray, (y, probability, score))
    if y.ndim != 1 or probability.shape != y.shape or score.shape != y.shape:
        raise ValueError("Unaligned paired scores")
    if not np.isin(score, [1, 2, 3, 4, 5]).all():
        raise ValueError("PI-RADS scores must be integer categories 1 to 5")
    if (
        not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Model probabilities must be finite and in [0, 1]")
    draws = auc_draws(y, probability, weights)
    reference_draws = (
        auc_draws(y, score, weights) if reference_draws is None else reference_draws
    )
    model_auc, pirads_auc = (
        float(roc_auc_score(y, probability)),
        float(roc_auc_score(y, score)),
    )
    row = dict(
        model_auc=model_auc,
        pirads_auc=pirads_auc,
        delta_roc_auc=model_auc - pirads_auc,
        n_paired_patients=len(y),
        events=int(y.sum()),
        interval_scope=PIRADS_CI_SCOPE,
        inference=INFERENCE,
    )
    for name, samples in [
        ("model_auc", draws),
        ("pirads_auc", reference_draws),
        ("delta_roc_auc", draws - reference_draws),
    ]:
        low, high = np.quantile(samples, [0.025, 0.975])
        row[name + "_low"], row[name + "_high"] = float(low), float(high)
    test = delong_paired(y, probability, score)
    row.update(delong_p_nominal=test["delong_p"], delong_se=test["delong_se"])
    return row


def select_principal_models(best):
    """Inherit winners by original full-cohort performance, never PI-RADS P."""
    rows = []
    for algorithm in ("logistic", "xgboost"):
        for role in ("best_combined", "best_clinical"):
            selected = best[
                (best.algorithm == algorithm)
                & (
                    best.modality.str.endswith("_Clinical")
                    if role == "best_combined"
                    else best.modality.eq("Clinical_Only")
                )
            ]
            if selected.empty:
                raise ValueError("Missing existing principal model")
            row = (
                selected.sort_values(
                    [
                        "roc_auc",
                        "average_precision",
                        "brier",
                        "requested_k",
                        "candidate_label",
                    ],
                    ascending=[False, False, True, True, True],
                    kind="stable",
                )
                .iloc[0]
                .to_dict()
            )
            row["principal_role"] = role
            rows.append(row)
    return pd.DataFrame(rows)


def _model_label(row):
    role = "Clinical" if row["modality"] == "Clinical_Only" else "Combined"
    algorithm = "LR" if row["algorithm"] == "logistic" else "XGBoost"
    return f"{role} {algorithm} (k={int(row['requested_k'])})"


def _figures(output, reference, principal, aligned, summary, distribution, mode):
    figure_dir = output / "figures"
    evaluated = reference[reference.pirads_available]
    y, score = evaluated.y.to_numpy(int), evaluated.pirads_score.to_numpy(float)
    captions = {}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3), sharex=True, sharey=True)
    for ax, algorithm in zip(axes, ("logistic", "xgboost")):
        fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
        ax.plot(
            fpr,
            tpr,
            color=PIRADS_COLOR,
            linewidth=2.4,
            marker="o",
            markersize=4,
            label=f"PI-RADS: AUC {summary['roc_auc']:.3f}",
        )
        for row in principal[principal.algorithm == algorithm].to_dict("records"):
            data = aligned[(row["modality"], row["candidate_id"])]
            fpr, tpr, _ = roc_curve(data.y, data.probability_raw)
            color = "#2563EB" if row["principal_role"] == "best_combined" else "#B45309"
            ax.plot(
                fpr,
                tpr,
                color=color,
                linewidth=2,
                label=f"{_model_label(row)}: AUC {row['model_auc']:.3f}",
            )
        ax.plot([0, 1], [0, 1], linestyle=":", color="#9CA3AF", linewidth=1)
        ax.set(
            xlim=(-0.01, 1.01),
            ylim=(-0.01, 1.03),
            xlabel="1 − specificity",
            title="Logistic regression" if algorithm == "logistic" else "XGBoost",
        )
        ax.legend(loc="lower right", fontsize=9, frameon=False)
        ax.grid(alpha=0.12)
    axes[0].set_ylabel("Sensitivity")
    fig.suptitle(
        f"Model discrimination compared with PI-RADS | {len(y)} patients, {int(y.sum())} csPCa",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    statistics_save_figure(fig, figure_dir, "pirads_roc_comparison", mode)
    captions["pirads_roc_comparison"] = (
        "ROC curves for recorded patient-level ordinal PI-RADS and the previously selected best combined and clinical-only "
        "model within each algorithm. All curves use the same patients with available PI-RADS. PI-RADS is evaluated across "
        "its ordered categories, with ties contributing one-half to AUC; it is not reduced to a single binary cutoff. "
        "Model probabilities remain the unchanged mean of five held-out predictions per patient. Model identities were "
        "selected by the existing full-cohort outer performance, making model comparisons exploratory. Configuration names "
        "describe feature pools; selected features can differ across training folds."
    )

    rows = [
        dict(
            label="PI-RADS",
            auc=summary["roc_auc"],
            low=summary["roc_auc_low"],
            high=summary["roc_auc_high"],
            color=PIRADS_COLOR,
        )
    ]
    for row in principal.to_dict("records"):
        rows.append(
            dict(
                label=_model_label(row),
                auc=row["model_auc"],
                low=row["model_auc_low"],
                high=row["model_auc_high"],
                color="#2563EB"
                if row["principal_role"] == "best_combined"
                else "#B45309",
            )
        )
    fig, ax = plt.subplots(figsize=(10.7, 4.6))
    for index, row in enumerate(rows):
        ax.errorbar(
            row["auc"],
            index,
            xerr=[[row["auc"] - row["low"]], [row["high"] - row["auc"]]],
            fmt="o",
            color=row["color"],
            capsize=4,
            markersize=7,
        )
        ax.text(
            1.02,
            index,
            f"{row['auc']:.3f} ({row['low']:.3f}–{row['high']:.3f})",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=10,
        )
    ax.axvline(
        summary["roc_auc"], color=PIRADS_COLOR, linewidth=1, linestyle="--", alpha=0.45
    )
    ax.set_yticks(range(len(rows)), [row["label"] for row in rows])
    ax.invert_yaxis()
    ax.set(
        xlim=(0.35, 1.0),
        xlabel="ROC AUC with conditional 95% bootstrap interval",
        title="PI-RADS and model discrimination on the same patients",
    )
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout(rect=(0, 0.07, 0.81, 1))
    statistics_save_figure(fig, figure_dir, "pirads_auc_comparison", mode)
    captions["pirads_auc_comparison"] = (
        "AUC and conditional 95% percentile intervals for PI-RADS and the four previously highlighted model procedures. "
        "The same stratified patient bootstrap samples are used for all scores. The dashed line marks the PI-RADS point "
        "estimate. Intervals condition on fixed scores and omit model fitting and selection uncertainty; interval overlap "
        "is not a paired significance test. Paired AUC differences and nominal DeLong P values are in the comparison table."
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(1, 6)
    for offset, column, label, color in [
        (-0.19, "non_cspca", "Without csPCa", "#94A3B8"),
        (0.19, "cspca", "With csPCa", "#B42318"),
    ]:
        values = distribution[column].to_numpy(int)
        bars = ax.bar(x + offset, values, width=0.36, color=color, label=label)
        ax.bar_label(
            bars, labels=[str(value) for value in values], padding=3, fontsize=10
        )
    ax.set(
        xticks=x,
        xlabel="Recorded PI-RADS category",
        ylabel="Patients",
        title="PI-RADS distribution by clinically significant cancer status",
    )
    ax.set_ylim(
        0, max(distribution.non_cspca.max(), distribution.cspca.max()) * 1.19 + 1
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.13)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    statistics_save_figure(fig, figure_dir, "pirads_score_distribution", mode)
    captions["pirads_score_distribution"] = (
        "Counts of patients with and without csPCa in each recorded PI-RADS category. Empty categories are retained. "
        "This displays the score spectrum supporting the ordinal AUC, rather than cancer probabilities assigned to categories."
    )
    return captions


def _p_text(value):
    if not np.isfinite(value):
        return "not estimable"
    return "< .001" if value < 0.001 else f"= {value:.3f}"


def build_pirads_publication(root, output, bootstrap=5000, seed=20261018, mode=None):
    root, output = Path(root), Path(output)
    if bootstrap < 1:
        raise ValueError("At least one bootstrap sample is required")
    plan_path = root / "audit/pirads_addition_plan.json"
    plan = json.loads(plan_path.read_text())
    if bootstrap != plan["bootstrap_samples"] or seed != plan["bootstrap_seed"]:
        raise ValueError("PI-RADS bootstrap settings differ from the frozen plan")
    for name, digest in plan["frozen_sha256"].items():
        if results_sha(root / name) != digest:
            raise ValueError("Frozen PI-RADS comparison input changed: " + name)
    if mode is None:
        mode = authorized_mode(
            results_read_json(root / "audit/publication_status.json"), False
        )
    reference = load_reference(root)
    evaluated = reference[reference.pirads_available]
    y, score = evaluated.y.to_numpy(int), evaluated.pirads_score.to_numpy(float)
    weights = stratified_weights(y, bootstrap, seed)
    reference_draws = auc_draws(y, score, weights)
    # Average precision is another ranking metric, included only to support the
    # existing precision-recall figures; ordinal categories are never risks.
    ap_draws = bootstrap_metrics(y, score, weights)["average_precision"]
    summary = dict(
        n_cohort_patients=len(reference),
        n_patients=len(evaluated),
        events=int(y.sum()),
        non_events=int((y == 0).sum()),
        n_missing_scores=int((~reference.pirads_available).sum()),
        roc_auc=float(roc_auc_score(y, score)),
        average_precision=float(average_precision_score(y, score)),
        score_type="recorded_patient_level_ordinal_PI-RADS",
        bootstrap_samples=bootstrap,
        bootstrap_seed=seed,
        interval_scope=PIRADS_CI_SCOPE,
        analysis_scope=PIRADS_SCOPE,
    )
    for metric, draws in [
        ("roc_auc", reference_draws),
        ("average_precision", ap_draws),
    ]:
        low, high = np.quantile(draws, [0.025, 0.975])
        summary[metric + "_low"], summary[metric + "_high"] = float(low), float(high)
    distribution = []
    for category in range(1, 6):
        part = evaluated[evaluated.pirads_score == category]
        total, events = len(part), int(part.y.sum())
        distribution.append(
            dict(
                pirads_score=category,
                n_patients=total,
                cspca=events,
                non_cspca=total - events,
                cspca_proportion=events / total if total else np.nan,
            )
        )
    distribution = pd.DataFrame(distribution)
    thresholds = pd.DataFrame(
        [ordinal_threshold_metrics(y, score, cutoff) for cutoff in (2, 3, 4, 5)]
    )

    representatives = results_read_csv(output / "tables/representative_performance.csv")
    best = results_read_csv(output / "tables/best_observed_k_registry.csv")
    if (
        representatives.duplicated(PIRADS_KEYS).any()
        or best.duplicated(PIRADS_KEYS).any()
    ):
        raise ValueError("Duplicate frozen candidate registry")
    if len(best) != 14 or best.duplicated(["modality", "algorithm"]).any():
        raise ValueError("Expected 14 best-by-pool and algorithm model procedures")
    wanted = representatives[PIRADS_KEYS].assign(_wanted=True)
    # The full file is frozen; only the already selected representatives enter
    # this analysis. No comparison outcome participates in candidate selection.
    predictions = results_read_csv(output / "curves/patient_averaged_predictions.csv")
    predictions = predictions.merge(wanted, on=PIRADS_KEYS, validate="many_to_one")
    groups = {key: part for key, part in predictions.groupby(PIRADS_KEYS, sort=False)}
    rows, aligned = [], {}
    for record in representatives.to_dict("records"):
        key = (record["modality"], record["candidate_id"])
        if key not in groups:
            raise ValueError("Frozen representative lacks predictions")
        full = groups[key]
        paired = align_predictions(full, reference)
        if not np.isclose(
            roc_auc_score(full.y, full.probability_raw),
            record["roc_auc"],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Frozen model AUC does not match representative registry")
        aligned[key] = paired
        identity = {column: record[column] for column in IDENTITY}
        identity.update(
            full_cohort_model_auc=record["roc_auc"],
            n_missing_scores=summary["n_missing_scores"],
            selection_scope=record.get(
                "selection_scope", "existing_outer_selected_representative"
            ),
        )
        rows.append(
            identity
            | compare_scores(
                y,
                paired.probability_raw.to_numpy(float),
                score,
                weights,
                reference_draws,
            )
        )
    comparisons = pd.DataFrame(rows)
    best_comparisons = best[PIRADS_KEYS].merge(
        comparisons, on=PIRADS_KEYS, validate="one_to_one"
    )
    if len(best_comparisons) != len(best):
        raise ValueError("Best model registry is not a subset of representatives")
    principal_identity = select_principal_models(best)[PIRADS_KEYS + ["principal_role"]]
    principal = principal_identity.merge(
        comparisons, on=PIRADS_KEYS, validate="one_to_one"
    )
    principal["label"] = [_model_label(row) for row in principal.to_dict("records")]

    control_path = output / "curves/all_feature_control_averaged_predictions.csv"
    controls = results_read_csv(control_path)
    control_rows = []
    for (modality, algorithm, candidate), part in controls.groupby(
        ["modality", "algorithm", "candidate_id"]
    ):
        paired = align_predictions(part, reference)
        control_rows.append(
            dict(
                modality=modality,
                algorithm=algorithm,
                candidate_id=candidate,
                requested_k=-1,
                refit_mode="retained_all_features",
                selection_scope="newly_refitted_original_MICE_inner_selected_all_feature_control",
                n_missing_scores=summary["n_missing_scores"],
            )
            | compare_scores(
                y,
                paired.probability_raw.to_numpy(float),
                score,
                weights,
                reference_draws,
            )
        )
    if len(control_rows) != 14:
        raise ValueError(
            "Expected 14 newly refitted original-MICE all-feature controls"
        )
    audit = reference.copy()
    audit["evaluation_status"] = np.where(
        audit.pirads_available, "included", "excluded_missing_PI-RADS_no_imputation"
    )
    tables = dict(
        pirads_summary=pd.DataFrame([summary]),
        pirads_score_distribution=distribution,
        pirads_thresholds=thresholds,
        pirads_vs_representatives=comparisons,
        pirads_vs_best_models=best_comparisons,
        pirads_vs_all_feature_controls=pd.DataFrame(control_rows),
        pirads_principal_comparison=principal,
        pirads_evaluation_audit=audit,
    )
    for folder in ("tables", "figures", "curves", "reports"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame["analysis_scope"] = PIRADS_SCOPE
        export_table(frame, output / "tables" / f"{name}.csv", mode)
    curve_path = output / "curves/pirads_patient_scores.csv"
    export_table(reference, curve_path, mode)
    captions = _figures(
        output, reference, principal, aligned, summary, distribution, mode
    )

    methods = (
        "Recorded patient-level PI-RADS categories were evaluated as an ordinal reference score against the same binary "
        "csPCa outcome used for the prediction models. Scores and outcomes were aligned by patient ID; duplicate IDs, "
        "unexplained extra IDs, inconsistent outcomes, and noninteger scores outside categories 1–5 were rejected. "
        "Missing PI-RADS scores were excluded from paired evaluation without imputation. All model and PI-RADS estimates "
        "within each comparison used exactly the same patients. Model scores were the unchanged mean of five held-out "
        "probabilities per patient. The 14 best-by-configuration and algorithm procedures and all fixed-k representatives "
        "were inherited from the existing full-cohort model registry; PI-RADS comparisons did not change model selection. "
        "The best combined and clinical-only model within each algorithm were highlighted. All-feature controls, "
        "newly refitted using the original completed MICE dataset, were reported separately.\n\n"
        "ROC curves for PI-RADS were obtained by varying the ordinal threshold rather than dichotomizing the score at "
        "one cutoff; ties contributed one-half to the AUC. AUC differences were defined as model minus PI-RADS and tested "
        "with the two-sided paired DeLong method. "
        f"Conditional 95% percentile intervals used {bootstrap:,} paired stratified patient-bootstrap samples (seed {seed}), "
        "with the same sampled patients for both scores and the event and nonevent counts fixed. These intervals did not "
        "repeat model development or selection. P values were nominal and unadjusted for the exploratory comparisons. "
        "Sensitivity, specificity, positive predictive value, and negative predictive value at PI-RADS cutoffs ≥2, ≥3, ≥4, "
        "and ≥5 were reported with Wilson 95% intervals. Average precision was also calculated as a ranking metric for "
        "the existing precision-recall displays. PI-RADS categories were not converted to risk probabilities or used for "
        "Brier scores, calibration, or decision-curve analysis."
    )
    result_lines = [
        f"PI-RADS was available for {len(y)} of {len(reference)} patients, including {int(y.sum())} with csPCa. "
        f"Its AUC was {summary['roc_auc']:.3f} (conditional 95% CI, {summary['roc_auc_low']:.3f}–{summary['roc_auc_high']:.3f})."
    ]
    for row in principal.to_dict("records"):
        role = "clinical-only" if row["modality"] == "Clinical_Only" else "combined"
        algorithm = (
            "logistic regression" if row["algorithm"] == "logistic" else "XGBoost"
        )
        description = f"{role} {algorithm} model (k={int(row['requested_k'])})"
        result_lines.append(
            f"The {description} had an AUC of {row['model_auc']:.3f}; its paired AUC difference from PI-RADS "
            f"was {row['delta_roc_auc']:.3f} (conditional 95% CI, {row['delta_roc_auc_low']:.3f} to {row['delta_roc_auc_high']:.3f}; "
            f"nominal P {_p_text(row['delong_p_nominal'])})."
        )
    for threshold in (3, 4):
        row = thresholds[thresholds.threshold == threshold].iloc[0]
        result_lines.append(
            f"At PI-RADS ≥{threshold}, sensitivity was {row.sensitivity:.1%} ({int(row.tp)}/{int(row.tp + row.fn)}) "
            f"and specificity was {row.specificity:.1%} ({int(row.tn)}/{int(row.tn + row.fp)})."
        )
    results = " ".join(result_lines)
    discussion = (
        "The PI-RADS comparison provides a radiologist-assigned imaging reference alongside the clinical-only comparator. "
        "It assesses discrimination within this cohort and does not test whether adding the model to PI-RADS improves "
        "clinical decisions. The model procedures were selected after inspection of outer performance, whereas PI-RADS "
        "was evaluated as the recorded ordinal score. Accordingly, higher model AUC estimates and nominal P values "
        "should be interpreted as exploratory rather than evidence of validated superiority over radiologists."
    )
    counts = ", ".join(
        f"{int(row.n_patients)} in category {int(row.pirads_score)}"
        for row in distribution.itertuples()
    )
    limitations = (
        f"The observed PI-RADS spectrum was restricted ({counts}). The concentration of patients in a small number of "
        "categories limits separation by the ordinal score and makes its AUC dependent on this cohort's case mix; "
        "comparisons with AUCs from broader external cohorts are therefore indirect. Only 15 csPCa outcomes were "
        "available in the full cohort. Reader identity and expertise, PI-RADS version, reading blinding, and the rule "
        "used to derive the recorded patient-level score were not documented in the available score export. This was "
        "not a controlled multireader study. Paired intervals and DeLong tests condition on frozen predictions and do "
        "not account for the prior search over models, configurations, and feature counts. Multiple nominal tests "
        "are descriptive. The model inputs used whole-dataset, outcome-informed MICE preprocessing before cross-validation; "
        "PI-RADS comparisons do not correct potential optimism introduced by that step. No independent external validation "
        "of superiority or biopsy avoidance was performed."
    )
    references = (
        "DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating "
        "characteristic curves: a nonparametric approach. Biometrics. 1988;44:837–845. https://doi.org/10.2307/2531595"
    )
    report_path = output / "reports/pirads_comparison.txt"
    report_path.write_text(
        "PI-RADS discrimination and paired model comparisons\n\n"
        + methods
        + "\n\n"
        + results
        + "\n\n"
        + discussion
        + "\n\n"
        + limitations
        + "\n\n"
        + references
        + "\n",
        encoding="utf-8",
    )
    sources = [
        Path(__file__).resolve(),
        Path(__file__).resolve(),
        Path(__file__).resolve(),
        plan_path,
        root / "data/pirads.csv",
        root / "data/Clinical_Only.csv",
        output / "tables/representative_performance.csv",
        output / "tables/best_observed_k_registry.csv",
        output / "curves/patient_averaged_predictions.csv",
        control_path,
    ]
    for audit_name in ("pirads_source_audit.json", "pirads_data_audit.json"):
        if (root / "audit" / audit_name).exists():
            sources.append(root / "audit" / audit_name)
    outputs = [output / "tables" / f"{name}.csv" for name in tables] + [
        curve_path,
        report_path,
    ]
    outputs += [
        output / "figures" / f"{name}.{extension}"
        for name in captions
        for extension in ("png", "pdf", "svg")
    ]
    manifest = dict(
        status="complete_exploratory",
        scope=PIRADS_SCOPE,
        n_cohort_patients=len(reference),
        n_patients=len(y),
        events=int(y.sum()),
        n_missing_scores=summary["n_missing_scores"],
        bootstrap_samples=int(bootstrap),
        bootstrap_seed=int(seed),
        bootstrap_unit=PIRADS_CI_SCOPE,
        n_representative_comparisons=len(comparisons),
        n_best_model_comparisons=len(best_comparisons),
        n_principal_comparisons=len(principal),
        n_all_feature_comparisons=len(control_rows),
        outcome="existing_cohort_csPCa_Gleason_sum_at_least_7",
        score="recorded_ordinal_PI-RADS_1_to_5",
        prediction_changes=False,
        model_refitting=False,
        model_reselection=False,
        pirads_imputation=False,
        pirads_probability_conversion=False,
        inference=INFERENCE,
        principal_models=principal[
            PIRADS_KEYS + ["algorithm", "principal_role"]
        ].to_dict("records"),
        source_sha256={str(path.resolve()): results_sha(path) for path in sources},
        output_sha256={str(path.resolve()): results_sha(path) for path in outputs},
    )
    audit_path = root / "audit/pirads_comparison_results.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return dict(
        tables=tables,
        captions=captions,
        methods=methods,
        results=results,
        discussion=discussion,
        limitations=limitations,
        references=references,
        manifest=manifest,
        source_paths=sources + [audit_path],
    )


def pirads_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--prepare-plan", action="store_true")
    args = parser.parse_args()
    if args.prepare_plan:
        plan = pirads_prepare_plan(args.revision)
        print(
            json.dumps(
                dict(status="plan_prepared", frozen_inputs=len(plan["frozen_sha256"]))
            )
        )
        raise SystemExit(0)
    extension = build_pirads_publication(
        args.revision,
        args.output_dir or args.revision / "publication",
        args.bootstrap,
        args.seed,
    )
    print(
        json.dumps(
            {
                key: extension["manifest"][key]
                for key in (
                    "status",
                    "n_patients",
                    "events",
                    "n_representative_comparisons",
                    "bootstrap_samples",
                )
            }
        )
    )


# Sensitivity


SENSITIVITY_SCENARIOS = (
    "imputation_2",
    "imputation_3",
    "imputation_4",
    "imputation_5",
    "complete_case",
)
BASELINE = "imputation_1"


def sensitivity_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sensitivity_read_json(path):
    return json.loads(Path(path).read_text())


def sensitivity_write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, default=utility._json_default, allow_nan=False)
        + "\n"
    )


def choose_plan_targets(metrics):
    """Choose roles once from the new primary analysis, before sensitivity fits."""
    complete = metrics[metrics.status.eq("complete")].copy()
    order = ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"]
    complete = complete.sort_values(
        order, ascending=[False, False, True, True, True], kind="stable"
    )

    def select(algorithm, combined, mode=None):
        keep = complete.algorithm.eq(algorithm)
        keep &= (
            complete.modality.str.endswith("_Clinical")
            if combined
            else complete.modality.eq("Clinical_Only")
        )
        if mode is not None:
            keep &= complete.refit_mode.eq(mode)
        choices = complete[keep]
        if choices.empty:
            raise ValueError(
                "No complete primary candidate for requested sensitivity role"
            )
        return choices.iloc[0]

    combined_lr = select("logistic", True)
    clinical_lr = select("logistic", False)
    clinical = complete[
        complete.algorithm.eq("logistic")
        & complete.modality.eq("Clinical_Only")
        & complete.requested_k.le(min(int(combined_lr.requested_k), 6))
    ]
    if clinical.empty:
        raise ValueError("No complete matched-size clinical reference")
    matched = clinical[clinical.requested_k.eq(clinical.requested_k.max())].iloc[0]
    return [
        ("combined_lr", combined_lr),
        ("clinical_lr", clinical_lr),
        ("clinical_lr_matched_k", matched),
        ("combined_lr_unweighted", select("logistic", True, "unpenalized_unweighted")),
        ("combined_xgb", select("xgboost", True)),
        ("clinical_xgb", select("xgboost", False)),
    ]


def sensitivity_prepare_plan(root, metrics_path):
    root = Path(root).resolve()
    metrics_path = Path(metrics_path).resolve()
    base = root / "sensitivity/missing_data"
    if base.exists() and any(base.rglob("manifest.json")):
        raise ValueError("Cannot change a sensitivity plan after checkpoints exist")
    metrics = pd.read_csv(metrics_path, float_precision="round_trip")
    config = fixed.selection_normalize_config(
        sensitivity_read_json(root / "protocol.json")
    )
    protected = [
        "protocol.json",
        "results/predictions.csv",
        "results/candidate_statuses.csv",
        "results/outer_splits.json",
        "results/aggregation_manifest.json",
        "code/prediction_model.py",
    ]
    targets = []
    selection = []
    fields = (
        "algorithm",
        "refit_mode",
        "requested_k",
        "selector_id",
        "selector_index",
        "selector_parameters",
    )
    for target_id, row in choose_plan_targets(metrics):
        path = root / "results/checkpoints" / row.modality / "outer_000/candidates.json"
        candidate = next(
            r
            for r in sensitivity_read_json(path)
            if r["candidate_id"] == row.candidate_id
        )
        target = {field: candidate[field] for field in fields}
        target.update(
            target_id=target_id,
            modality=str(row.modality),
            candidate_id=str(row.candidate_id),
        )
        targets.append(target)
        selection.append(
            dict(
                target_id=target_id,
                roc_auc=float(row.roc_auc),
                average_precision=float(row.average_precision),
                brier=float(row.brier),
                candidate_id=str(row.candidate_id),
                modality=str(row.modality),
            )
        )
    protected.extend(
        "data/" + config["modalities"][name]
        for name in sorted({r["modality"] for r in targets})
    )
    protected.extend(
        ["source/original_clinical.csv"]
        + [f"source/clinical_imputation_{i}.csv" for i in range(1, 6)]
    )
    if config.get("missing_data_policy") != "fixed_completed_mice":
        raise ValueError(
            "Original MICE sensitivity requires externally completed input policy"
        )
    validate_completed_sources(root)
    clinical = pd.read_csv(
        root / "source/original_clinical.csv", float_precision="round_trip"
    )
    missing = clinical.drop(columns=["patient_id", "y"]).isna().any(axis=1)
    missing_ids = clinical.loc[missing, "patient_id"].tolist()
    if len(missing_ids) != 7 or not clinical.loc[missing, "y"].eq(0).all():
        raise ValueError("Clinical missing-data definition changed")
    plan = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        user_authorization="Prespecified source-analysis workflow: original dataset-level MICE, refitting and sensitivity analyses.",
        analysis_scope="posthoc_sensitivity_of_six_roles_selected_from_original_MICE_imputation1_primary_analysis_no_scenario_winner_search",
        primary_analysis_unchanged=True,
        missing_ids=missing_ids,
        complete_case_records=int((~missing).sum()),
        complete_case_events=int(clinical.loc[~missing, "y"].sum()),
        scenarios=list(SENSITIVITY_SCENARIOS),
        baseline="original_mice_imputation_1_fixed_completed_predictions",
        targets=targets,
        target_selection="primary_auc_desc_average_precision_desc_brier_asc_requested_k_asc_candidate_label_asc; combined roles search all combined pools; matched clinical uses largest available k <= min(combined LR k,6)",
        target_selection_point_estimates=selection,
        target_metrics_path=str(metrics_path),
        target_metrics_sha256=sensitivity_sha(metrics_path),
        matched_clinical_is_exact_k=targets[2]["requested_k"]
        == targets[0]["requested_k"],
        distinct_primary_procedures=len(
            {(r["modality"], r["candidate_id"]) for r in targets}
        ),
        outer_partition_policy="original25assignments_restricted_only_for_complete_case",
        inner_partition_policy="original25inner_assignments_per_outer_selector_restricted_only_for_complete_case",
        imputation_policy="original_completed_MICE_datasets_before_cross_validation_no_further_imputation",
        original_imputation=dict(
            method="MICE_predictive_mean_matching",
            m=5,
            iterations=20,
            seed=42,
            predictors=["Age", "Prostate_Volume", "original_csPCa"],
            original_outcome_positives=32,
            analysis_outcome_positives=15,
            scope="whole_dataset_outcome_informed_before_cross_validation",
            density="imputed_PSA_divided_by_observed_prostate_volume",
        ),
        imputation_interpretation="separate_completed_dataset_sensitivity_no_Rubin_pooled_inference_range_not_confidence_interval",
        ranking="mean_abs_over_all_eligible_inner_fits_including_zeros_desc_feature_name_asc_frequency_descriptive_only",
        final_k_and_mode="fixed_per_target_no_fallback_no_new_selection",
        metric_evaluation="mean_of_five_heldout_probabilities_per_patient_within_each_completed_dataset",
        complete_case_comparator="baseline_current_primary_predictions_restricted_to_same93IDs",
        bootstrap_samples=5000,
        bootstrap_seed=20261018,
        bootstrap_scope="stratified_paired_patient_resampling_fixed_scenario_predictions_omits_retraining_selection_between_imputation_uncertainty",
        protected_input_sha256={
            name: sensitivity_sha(root / name) for name in protected
        },
    )
    sensitivity_write_json(root / "audit/missing_data_sensitivity_plan.json", plan)
    print(
        json.dumps(
            dict(
                status="plan_prepared",
                targets=targets,
                distinct_procedures=plan["distinct_primary_procedures"],
            )
        ),
        flush=True,
    )
    return plan


def partition_for_scenario(split, complete_ids, scenario):
    if scenario not in (*SENSITIVITY_SCENARIOS, BASELINE):
        raise ValueError("Unknown missing-data scenario")
    keep = set(complete_ids)
    return {
        key: [pid for pid in split[key] if scenario != "complete_case" or pid in keep]
        for key in ("training_ids", "evaluation_ids")
    }


def validate_completed_sources(root):
    """Check all five fixed completed inputs against observed source values."""
    root = Path(root)
    original = pd.read_csv(
        root / "source/original_clinical.csv", float_precision="round_trip"
    ).set_index("patient_id")
    names = [name for name in original.columns if name != "y"]
    if original.index.duplicated().any() or len(original) != 100:
        raise ValueError("Original clinical patient coverage differs")
    for number in range(1, 6):
        completed = pd.read_csv(
            root / f"source/clinical_imputation_{number}.csv",
            float_precision="round_trip",
        ).set_index("patient_id")
        if completed.index.duplicated().any() or set(completed.index) != set(
            original.index
        ):
            raise ValueError("Completed clinical patient coverage differs")
        completed = completed.loc[original.index]
        if list(completed.columns) != list(original.columns) or not np.array_equal(
            completed.y, original.y
        ):
            raise ValueError("Completed clinical schema or analysis outcomes differ")
        values = completed[names].to_numpy(float)
        source = original[names].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(
                "Completed MICE input contains missing or nonfinite values"
            )
        observed = np.isfinite(source)
        if not np.array_equal(values[observed], source[observed]):
            raise ValueError("Completed MICE input changed an observed clinical value")
        missing = original.PSA_Total.isna()
        ratios = (
            completed.loc[missing, "PSA_Total"]
            / completed.loc[missing, "Prostate_Volume"]
        )
        if not np.allclose(
            completed.loc[missing, "PSA_Density"], ratios, atol=1e-14, rtol=1e-12
        ):
            raise ValueError(
                "Completed PSA density does not match completed PSA divided by volume"
            )
    return original


def scenario_frame(root, modality, config, scenario):
    """Load a completed dataset without deriving or replacing any values in CV."""
    if scenario not in (*SENSITIVITY_SCENARIOS, BASELINE):
        raise ValueError("Unknown missing-data scenario")
    root = Path(root)
    frame = pd.read_csv(
        root / "data" / config["modalities"][modality], float_precision="round_trip"
    ).set_index("patient_id")
    number = 1 if scenario == "complete_case" else int(scenario.rsplit("_", 1)[1])
    completed = pd.read_csv(
        root / f"source/clinical_imputation_{number}.csv", float_precision="round_trip"
    ).set_index("patient_id")
    if (
        frame.index.duplicated().any()
        or completed.index.duplicated().any()
        or set(frame.index) != set(completed.index)
    ):
        raise ValueError("Clinical and MRI patient IDs differ")
    completed = completed.loc[frame.index]
    if not np.array_equal(frame.y, completed.y):
        raise ValueError("Completed dataset changed analysis outcomes")
    names = [name for name in completed.columns if name != "y"]
    if not set(names).issubset(frame.columns):
        raise ValueError("Clinical features absent from selected modality")
    frame.loc[:, names] = completed[names]
    if not np.isfinite(frame.to_numpy(float)).all():
        raise ValueError("Sensitivity input is not a completed dataset")
    return frame


def fit_preprocessor(X_train, algorithm, config, scenario, filter_features=True):
    """Filter/scale completed values; never fit or apply an imputer."""
    if scenario not in (*SENSITIVITY_SCENARIOS, BASELINE):
        raise ValueError("Unknown missing-data scenario")
    config = utility.core_normalize_config(config)
    if config.get("missing_data_policy") != "fixed_completed_mice":
        raise ValueError(
            "Sensitivity requires fixed_completed_mice policy; no fold-local imputation"
        )
    processor = (
        utility.fit_preprocessor(X_train, algorithm, config)
        if filter_features
        else fixed.fit_outer_preprocessor(X_train, algorithm, config)
    )
    if processor.imputer is not None:
        raise ValueError("Completed MICE sensitivity unexpectedly fitted an imputer")
    processor.metadata.update(
        scenario=scenario,
        filter_features=bool(filter_features),
        n_after_variance=processor.metadata.get(
            "n_after_variance", len(X_train.columns)
        ),
        n_after_correlation=len(processor.feature_names),
        retained_features_sha256=hashlib.sha256(
            json.dumps(processor.feature_names).encode()
        ).hexdigest(),
    )
    return processor


def run_one(root, scenario, target, outer_index, output_base=None):
    root = Path(root)
    plan = sensitivity_read_json(root / "audit/missing_data_sensitivity_plan.json")
    config = fixed.selection_normalize_config(
        sensitivity_read_json(root / "protocol.json")
    )
    base = (
        Path(output_base)
        if output_base
        else root / "sensitivity/missing_data/checkpoints"
    )
    output = base / scenario / target["target_id"] / f"outer_{outer_index:03d}"
    source = (
        root
        / "results/checkpoints"
        / target["modality"]
        / f"outer_{outer_index:03d}/rankings.json"
    )
    data_path = root / "data" / config["modalities"][target["modality"]]
    identity = dict(
        scenario=scenario,
        target=target,
        outer_split=outer_index,
        engine_sha256=sensitivity_sha(__file__),
        utility_sha256=sensitivity_sha(utility.__file__),
        fixed_engine_sha256=sensitivity_sha(fixed.__file__),
        plan_sha256=sensitivity_sha(root / "audit/missing_data_sensitivity_plan.json"),
        data_sha256=sensitivity_sha(data_path),
        original_rankings_sha256=sensitivity_sha(source),
        completed_clinical_sha256=sensitivity_sha(
            root
            / f"source/clinical_imputation_{1 if scenario == 'complete_case' else int(scenario.rsplit('_', 1)[1])}.csv"
        ),
        original_clinical_sha256=sensitivity_sha(root / "source/original_clinical.csv"),
    )
    checkpoint = output / "manifest.json"
    if checkpoint.exists():
        old = sensitivity_read_json(checkpoint)
        if old["identity"] != identity:
            raise ValueError("Stale sensitivity checkpoint; cannot mix procedures")
        for name, digest in old["files"].items():
            if sensitivity_sha(output / name) != digest:
                raise ValueError("Sensitivity checkpoint changed")
        return old
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    frame = scenario_frame(root, target["modality"], config, scenario)
    complete = [pid for pid in frame.index if pid not in plan["missing_ids"]]
    split = sensitivity_read_json(root / "results/outer_splits.json")[outer_index]
    ids = partition_for_scenario(split, complete, scenario)
    train = frame.loc[ids["training_ids"]]
    test = frame.loc[ids["evaluation_ids"]]
    names = [n for n in frame.columns if n != "y"]
    algorithm = target["algorithm"]
    params = target["selector_parameters"]
    original = next(
        r
        for r in sensitivity_read_json(source)
        if r["selector_id"] == target["selector_id"]
    )
    ranking = dict(
        selector_id=target["selector_id"],
        selector_parameters=params,
        inner_fits=[],
        status="complete",
    )
    available = set(ids["training_ids"])
    for inner in original["inner_fits"]:
        training_ids = [pid for pid in inner["training_ids"] if pid in available]
        validation_ids = [pid for pid in inner["validation_ids"] if pid in available]
        part = frame.loc[training_ids]
        processor = fit_preprocessor(part[names], algorithm, config, scenario)
        values = processor.transform(part[names])
        y = part.y.to_numpy(int)
        record = dict(
            inner_split=inner["inner_split"],
            seed=inner["seed"],
            training_ids=training_ids,
            validation_ids=validation_ids,
            training_n=len(part),
            training_events=int(y.sum()),
            preprocessing=processor.metadata,
            top_features=[],
            feature_importances=[],
            status="complete",
            reason="passed",
            warnings=[],
        )
        try:
            model, messages = utility._fit_model(
                algorithm, params, values, y, inner["seed"], config
            )
            record["warnings"] = messages
            if messages:
                record.update(status="unavailable", reason="selector_fit_warning")
            if algorithm == "logistic":
                signed = model.coef_.reshape(-1)
                absolute = np.abs(signed)
            else:
                contributions = model.get_booster().predict(
                    xgb.DMatrix(values), pred_contribs=True
                )[:, :-1]
                signed, absolute = (
                    contributions.mean(axis=0),
                    np.abs(contributions).mean(axis=0),
                )
            record["top_features"] = fixed.per_fit_top_features(
                processor.feature_names, signed, absolute, algorithm, config
            )
            record["feature_importances"] = fixed.per_fit_feature_importances(
                processor.feature_names, signed, absolute
            )
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as error:
            record.update(
                status="unavailable", reason="selector_fit_failed", error=str(error)
            )
        if record["status"] != "complete":
            ranking["status"] = "unavailable"
        ranking["inner_fits"].append(record)
    ranking["aggregate_features"] = fixed.aggregate_rankings(ranking["inner_fits"], 25)
    eligible_ranking = [
        row
        for row in ranking["aggregate_features"]
        if algorithm != "logistic"
        or row["mean_abs_coefficient"] > config["ranking_zero_tolerance"]
    ]
    ranking["ranked_features"] = [
        row["feature"] for row in eligible_ranking[: config["ranking_top_n"]]
    ]
    ranking["aggregation_definition"] = (
        "mean_abs_over_eligible_fits_desc,feature_name_asc;frequency_descriptive_only"
    )
    processor = fit_preprocessor(
        train[names], algorithm, config, scenario, filter_features=False
    )
    values = processor.transform(train[names])
    test_values = processor.transform(test[names])
    y = train.y.to_numpy(int)
    seed = config["seed"] + 200003 + outer_index * 1009
    parameters, estimation = fixed.final_parameters(
        algorithm, params, target["refit_mode"], y, seed, config
    )
    record = dict(
        scenario=scenario,
        **target,
        outer_split=outer_index,
        repeat=split["repeat"],
        fold=split["fold"],
        **ids,
        training_n=len(train),
        training_events=int(y.sum()),
        evaluation_n=len(test),
        evaluation_events=int(test.y.sum()),
        seed=seed,
        parameters=parameters,
        logistic_estimation=estimation,
        preprocessing=processor.metadata,
        selected_features=[],
        status="unavailable",
        reason="not_fitted",
        eligibility={},
        warnings=[],
    )
    pred = pd.DataFrame(
        columns=[
            "patient_id",
            "y",
            "probability_raw",
            "scenario",
            "target_id",
            "outer_split",
            "repeat",
            "fold",
        ]
    )
    if ranking["status"] != "complete":
        record["reason"] = "selector_unavailable"
    elif len(ranking["ranked_features"]) < target["requested_k"]:
        record["reason"] = "insufficient_ranked_features"
    else:
        selected = ranking["ranked_features"][: target["requested_k"]]
        indices = np.array([processor.feature_names.index(n) for n in selected])
        record["selected_features"] = selected
        try:
            if target["refit_mode"].startswith("unpenalized_"):
                diagnostics = utility.unpenalized_design_diagnostics(
                    values[:, indices], y, config
                )
                model, check, messages = utility.fit_unpenalized_compact(
                    values[:, indices],
                    y,
                    target["refit_mode"],
                    seed,
                    config,
                    diagnostics,
                )
            else:
                model, messages = utility._fit_model(
                    algorithm, params, values[:, indices], y, seed, config
                )
                check = dict(
                    eligible=not messages,
                    reason="passed" if not messages else "final_fit_warning",
                )
            record.update(eligibility=check, warnings=messages, reason=check["reason"])
            if check["eligible"]:
                probability = model.predict_proba(test_values[:, indices])[:, 1]
                if not np.isfinite(probability).all():
                    raise ValueError("Nonfinite held-out predictions")
                record["status"] = "complete"
                pred = pd.DataFrame(
                    dict(
                        patient_id=ids["evaluation_ids"],
                        y=test.y.to_numpy(int),
                        probability_raw=probability,
                        scenario=scenario,
                        target_id=target["target_id"],
                        outer_split=outer_index,
                        repeat=split["repeat"],
                        fold=split["fold"],
                    )
                )
                joblib.dump(
                    dict(
                        model=model,
                        processor=processor,
                        selected_indices=indices,
                        selected_features=selected,
                    ),
                    output / "model.joblib",
                    compress=3,
                )
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as error:
            record.update(reason="final_fit_failed", error=str(error))
    sensitivity_write_json(output / "fit.json", record)
    sensitivity_write_json(output / "rankings.json", ranking)
    pred.to_csv(output / "predictions.csv", index=False, float_format="%.17g")
    filenames = ["fit.json", "rankings.json", "predictions.csv"] + (
        ["model.joblib"] if record["status"] == "complete" else []
    )
    manifest = dict(
        identity=identity,
        files={n: sensitivity_sha(output / n) for n in filenames},
        status=record["status"],
        reason=record["reason"],
        elapsed_seconds=time.monotonic() - started,
    )
    sensitivity_write_json(checkpoint, manifest)
    return manifest


def pilot(root):
    root = Path(root)
    plan = sensitivity_read_json(root / "audit/missing_data_sensitivity_plan.json")
    rows = []
    original_predictions = pd.read_csv(
        root / "results/predictions.csv", float_precision="round_trip"
    )
    for target in plan["targets"]:
        result = run_one(
            root, BASELINE, target, 0, root / "sensitivity/missing_data/pilot"
        )
        path = (
            root
            / "sensitivity/missing_data/pilot/imputation_1"
            / target["target_id"]
            / "outer_000"
        )
        new = pd.read_csv(
            path / "predictions.csv", float_precision="round_trip"
        ).set_index("patient_id")
        old = original_predictions[
            (original_predictions.modality == target["modality"])
            & (original_predictions.candidate_id == target["candidate_id"])
            & (original_predictions.outer_split == 0)
        ].set_index("patient_id")
        difference = float(
            np.max(np.abs(new.loc[old.index].probability_raw - old.probability_raw))
        )
        original_fits = sensitivity_read_json(
            root
            / "results/checkpoints"
            / target["modality"]
            / "outer_000/candidates.json"
        )
        original_fit = next(
            r for r in original_fits if r["candidate_id"] == target["candidate_id"]
        )
        same_features = (
            sensitivity_read_json(path / "fit.json")["selected_features"]
            == original_fit["selected_features"]
        )
        if difference > 1e-12 or not same_features or result["status"] != "complete":
            raise ValueError("Imputation-1 pilot does not reproduce primary procedure")
        rows.append(
            dict(
                target_id=target["target_id"],
                max_probability_difference=difference,
                selected_features_identical=same_features,
            )
        )
    record = dict(
        status="passed",
        plan_sha256=sensitivity_sha(root / "audit/missing_data_sensitivity_plan.json"),
        engine_sha256=sensitivity_sha(__file__),
        targets=rows,
    )
    sensitivity_write_json(root / "audit/missing_data_sensitivity_pilot.json", record)
    print(json.dumps(record), flush=True)


def aggregate(root):
    root = Path(root)
    plan = sensitivity_read_json(root / "audit/missing_data_sensitivity_plan.json")
    base = root / "sensitivity/missing_data"
    statuses = []
    predictions = []
    hashes = {}
    for scenario in plan["scenarios"]:
        for target in plan["targets"]:
            for index in range(25):
                path = (
                    base
                    / "checkpoints"
                    / scenario
                    / target["target_id"]
                    / f"outer_{index:03d}"
                )
                manifest = sensitivity_read_json(path / "manifest.json")
                if manifest["identity"]["engine_sha256"] != sensitivity_sha(
                    __file__
                ) or manifest["identity"]["plan_sha256"] != sensitivity_sha(
                    root / "audit/missing_data_sensitivity_plan.json"
                ):
                    raise ValueError("Cannot aggregate stale sensitivity checkpoint")
                for name, digest in manifest["files"].items():
                    if sensitivity_sha(path / name) != digest:
                        raise ValueError("Changed sensitivity artifact")
                hashes[str((path / "manifest.json").resolve())] = sensitivity_sha(
                    path / "manifest.json"
                )
                statuses.append(sensitivity_read_json(path / "fit.json"))
                predictions.append(
                    pd.read_csv(path / "predictions.csv", float_precision="round_trip")
                )
    status = fixed.csv_candidates(statuses)
    nonempty = [p for p in predictions if len(p)]
    prediction = (
        pd.concat(nonempty, ignore_index=True)
        if nonempty
        else pd.DataFrame(
            columns=[
                "patient_id",
                "y",
                "probability_raw",
                "scenario",
                "target_id",
                "outer_split",
                "repeat",
                "fold",
            ]
        )
    )
    patient = []
    for (scenario, target_id), fits in status.groupby(["scenario", "target_id"]):
        part = prediction[
            (prediction.scenario == scenario) & (prediction.target_id == target_id)
        ]
        expected = 93 if scenario == "complete_case" else 100
        if len(fits) != 25 or not fits.status.eq("complete").all():
            continue
        if (
            len(part) != expected * 5
            or part.patient_id.nunique() != expected
            or part.duplicated(["patient_id", "repeat"]).any()
        ):
            raise ValueError("Incomplete prediction coverage")
        grouped = part.groupby("patient_id").agg(
            y=("y", "first"),
            probability_raw=("probability_raw", "mean"),
            n_predictions=("probability_raw", "size"),
        )
        if not grouped.n_predictions.eq(5).all():
            raise ValueError("Fewer than five repeat predictions")
        grouped = grouped.reset_index()
        grouped["scenario"] = scenario
        grouped["target_id"] = target_id
        patient.append(grouped)
    patient_frame = (
        pd.concat(patient, ignore_index=True)
        if patient
        else pd.DataFrame(
            columns=[
                "patient_id",
                "y",
                "probability_raw",
                "n_predictions",
                "scenario",
                "target_id",
            ]
        )
    )
    for name, frame in [
        ("fit_statuses", status),
        ("predictions", prediction),
        ("patient_predictions", patient_frame),
    ]:
        frame.to_csv(base / f"{name}.csv", index=False, float_format="%.17g")
    manifest = dict(
        status="complete",
        scenarios=plan["scenarios"],
        targets=len(plan["targets"]),
        outer_fit_records=len(status),
        successful_outer_fits=int(status.status.eq("complete").sum()),
        unavailable_outer_fits=int(status.status.ne("complete").sum()),
        complete_scenario_procedures=len(patient),
        planned_scenario_procedures=len(plan["scenarios"]) * len(plan["targets"]),
        plan_sha256=sensitivity_sha(root / "audit/missing_data_sensitivity_plan.json"),
        engine_sha256=sensitivity_sha(__file__),
        checkpoint_manifest_sha256=hashes,
        output_sha256={
            str((base / f"{n}.csv").resolve()): sensitivity_sha(base / f"{n}.csv")
            for n in ["fit_statuses", "predictions", "patient_predictions"]
        },
    )
    sensitivity_write_json(base / "results_manifest.json", manifest)
    print(
        json.dumps({k: v for k, v in manifest.items() if not isinstance(v, dict)}),
        flush=True,
    )


def sensitivity_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--prepare-plan", action="store_true")
    parser.add_argument("--candidate-metrics", type=Path)
    args = parser.parse_args()
    root = args.revision.resolve()
    if args.prepare_plan:
        if args.candidate_metrics is None:
            parser.error("--prepare-plan requires --candidate-metrics")
        sensitivity_prepare_plan(root, args.candidate_metrics)
        return
    plan = sensitivity_read_json(root / "audit/missing_data_sensitivity_plan.json")
    for name, digest in plan["protected_input_sha256"].items():
        if sensitivity_sha(root / name) != digest:
            raise ValueError("Protected primary artifact changed: " + name)
    if args.pilot:
        pilot(root)
        return
    evidence = sensitivity_read_json(root / "audit/missing_data_sensitivity_pilot.json")
    if (
        evidence["status"] != "passed"
        or evidence["engine_sha256"] != sensitivity_sha(__file__)
        or evidence["plan_sha256"]
        != sensitivity_sha(root / "audit/missing_data_sensitivity_plan.json")
    ):
        raise ValueError(
            "A current successful imputation-1 reproduction pilot is required"
        )
    if args.aggregate_only:
        aggregate(root)
        return
    tasks = [
        (root, scenario, target, index)
        for scenario in plan["scenarios"]
        for target in plan["targets"]
        for index in range(25)
    ]
    start = time.monotonic()
    complete = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(run_one, *task) for task in tasks]
        for future in as_completed(pending):
            result = future.result()
            complete += 1
            if complete % 10 == 0 or result["status"] != "complete":
                print(
                    json.dumps(
                        dict(
                            completed=complete,
                            total=len(tasks),
                            elapsed_seconds=round(time.monotonic() - start, 1),
                            last_status=result["status"],
                            last_reason=result["reason"],
                        )
                    ),
                    flush=True,
                )
    aggregate(root)


# Sensitivity report


SENSITIVITY_REPORT_SCENARIOS = (
    "imputation_1",
    "imputation_2",
    "imputation_3",
    "imputation_4",
    "imputation_5",
    "imputation_1_complete_case",
    "complete_case",
)
SENSITIVITY_REPORT_LABELS = {
    **{f"imputation_{i}": f"MICE dataset {i} (100)" for i in range(1, 6)},
    "imputation_1_complete_case": "Dataset 1, evaluated on 93",
    "complete_case": "Complete-case refit (93)",
}
SENSITIVITY_REPORT_METRICS = ("roc_auc", "average_precision", "brier")


def target_labels(plan):
    """Describe the frozen procedures without borrowing prior winners' k values."""
    labels = {}
    for target in plan["targets"]:
        role = "Clinical" if target["modality"] == "Clinical_Only" else "Combined"
        algorithm = "LR" if target["algorithm"] == "logistic" else "XGBoost"
        suffix = (
            ", unweighted" if target["refit_mode"] == "unpenalized_unweighted" else ""
        )
        pool = {
            "T2_Clinical": "T2w + clinical",
            "T2_DWI-ADC_Clinical": "T2w + DWI/ADC + clinical",
            "T2_DWI-ADC_DCE_Clinical": "T2w + DWI/ADC + DCE + clinical",
        }.get(target["modality"], "")
        labels[target["target_id"]] = (
            f"{role} {algorithm}, k={target['requested_k']}{suffix}"
            + ("\n" + pool if pool else "")
        )
    return labels


def sensitivity_report_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def aligned(frame, ids):
    """One mean prediction per record, in a common deterministic order."""
    if frame.patient_id.duplicated().any():
        raise ValueError("Duplicate patient prediction")
    if set(frame.patient_id) != set(ids):
        raise ValueError("Different evaluation records")
    result = frame.set_index("patient_id").loc[ids].reset_index()
    if not result.n_predictions.eq(5).all():
        raise ValueError("Exactly five held-out predictions are required")
    return result


def metric_comparison(y, probability, reference, weights):
    """Paired changes on identical records; positive Brier change is worse."""
    y, probability, reference = map(np.asarray, (y, probability, reference))
    if not (y.shape == probability.shape == reference.shape):
        raise ValueError("Unaligned paired predictions")
    values, baseline = metrics(y, probability), metrics(y, reference)
    boot, baseline_boot = (
        bootstrap_metrics(y, probability, weights),
        bootstrap_metrics(y, reference, weights),
    )
    result = {}
    for metric in SENSITIVITY_REPORT_METRICS:
        low, high = np.quantile(boot[metric], [0.025, 0.975])
        dlow, dhigh = np.quantile(boot[metric] - baseline_boot[metric], [0.025, 0.975])
        result.update(
            {
                metric: values[metric],
                metric + "_ci_low": float(low),
                metric + "_ci_high": float(high),
                "baseline_" + metric: baseline[metric],
                "delta_" + metric: values[metric] - baseline[metric],
                "delta_" + metric + "_ci_low": float(dlow),
                "delta_" + metric + "_ci_high": float(dhigh),
            }
        )
    return result


def collect_tables(root):
    plan = load_json(root / "audit/missing_data_sensitivity_plan.json")
    labels = target_labels(plan)
    base = root / "sensitivity/missing_data"
    data = pd.read_csv(
        root / "source/original_clinical.csv", float_precision="round_trip"
    ).sort_values("patient_id")
    missing_ids = set(plan["missing_ids"])
    all_ids = data.patient_id.tolist()
    cc_ids = [pid for pid in all_ids if pid not in missing_ids]
    outcome = data.set_index("patient_id").y
    weights = {
        len(ids): stratified_weights(
            outcome.loc[ids].to_numpy(int),
            plan["bootstrap_samples"],
            plan["bootstrap_seed"],
        )
        for ids in [all_ids, cc_ids]
    }
    original = pd.read_csv(
        root / "results/predictions.csv", float_precision="round_trip"
    )
    sensitivity = pd.read_csv(
        base / "patient_predictions.csv", float_precision="round_trip"
    )
    fits = pd.read_csv(base / "fit_statuses.csv")
    originals, sets = {}, {}
    for target in plan["targets"]:
        target_id = target["target_id"]
        part = original[
            (original.modality == target["modality"])
            & (original.candidate_id == target["candidate_id"])
        ]
        if len(part) != 500 or part.duplicated(["patient_id", "repeat"]).any():
            raise ValueError("Invalid original prediction coverage")
        part = (
            part.groupby("patient_id")
            .agg(
                y=("y", "first"),
                probability_raw=("probability_raw", "mean"),
                n_predictions=("probability_raw", "size"),
            )
            .reset_index()
        )
        originals[target_id] = aligned(part, all_ids)
        sets[("imputation_1", target_id)] = originals[target_id]
        sets[("imputation_1_complete_case", target_id)] = aligned(
            part[part.patient_id.isin(cc_ids)], cc_ids
        )
        for scenario in plan["scenarios"]:
            subgroup = fits[(fits.scenario == scenario) & (fits.target_id == target_id)]
            if len(subgroup) != 25:
                raise ValueError("Missing scenario fit records")
            if subgroup.status.eq("complete").all():
                p = sensitivity[
                    (sensitivity.scenario == scenario)
                    & (sensitivity.target_id == target_id)
                ]
                sets[(scenario, target_id)] = aligned(
                    p, cc_ids if scenario == "complete_case" else all_ids
                )

    performance, changes, availability, stability = [], [], [], []
    for target in plan["targets"]:
        target_id = target["target_id"]
        for scenario in SENSITIVITY_REPORT_SCENARIOS:
            ids = (
                cc_ids
                if scenario in ("complete_case", "imputation_1_complete_case")
                else all_ids
            )
            baseline_scenario = (
                "imputation_1_complete_case" if len(ids) == 93 else "imputation_1"
            )
            reference = sets[(baseline_scenario, target_id)]
            row = dict(
                scenario=scenario,
                target_id=target_id,
                label=labels[target_id],
                modality=target["modality"],
                candidate_id=target["candidate_id"],
                baseline_scenario=baseline_scenario,
                n=len(ids),
                events=int(outcome.loc[ids].sum()),
                status="unavailable",
            )
            if (scenario, target_id) in sets:
                part = sets[(scenario, target_id)]
                if not np.array_equal(part.y, reference.y):
                    raise ValueError("Paired outcomes differ")
                row.update(
                    status="complete",
                    **metric_comparison(
                        part.y,
                        part.probability_raw,
                        reference.probability_raw,
                        weights[len(ids)],
                    ),
                )
                row.update(calibration_estimates(part.y, part.probability_raw))
                if scenario in plan["scenarios"]:
                    for new, old in zip(part.itertuples(), reference.itertuples()):
                        changes.append(
                            dict(
                                scenario=scenario,
                                target_id=target_id,
                                patient_id=new.patient_id,
                                y=int(new.y),
                                originally_missing_psa=new.patient_id in missing_ids,
                                probability_raw=new.probability_raw,
                                baseline_probability_raw=old.probability_raw,
                                probability_change=new.probability_raw
                                - old.probability_raw,
                                n_predictions=int(new.n_predictions),
                                baseline_scenario=baseline_scenario,
                            )
                        )
            performance.append(row)
        for scenario in plan["scenarios"]:
            part = fits[(fits.scenario == scenario) & (fits.target_id == target_id)]
            availability.append(
                dict(
                    scenario=scenario,
                    target_id=target_id,
                    planned_outer_fits=25,
                    successful_outer_fits=int(part.status.eq("complete").sum()),
                    unavailable_outer_fits=int(part.status.ne("complete").sum()),
                    performance_available=(scenario, target_id) in sets,
                    unavailable_reasons=json.dumps(
                        part.loc[part.status.ne("complete"), "reason"]
                        .value_counts()
                        .to_dict(),
                        sort_keys=True,
                    ),
                )
            )
            for outer in range(25):
                old_records = load_json(
                    root
                    / "results/checkpoints"
                    / target["modality"]
                    / f"outer_{outer:03d}/candidates.json"
                )
                old = next(
                    r
                    for r in old_records
                    if r["candidate_id"] == target["candidate_id"]
                )
                new = load_json(
                    base
                    / "checkpoints"
                    / scenario
                    / target_id
                    / f"outer_{outer:03d}/fit.json"
                )
                old_set, new_set = (
                    set(old["selected_features"]),
                    set(new["selected_features"]),
                )
                ok = new["status"] == "complete"
                stability.append(
                    dict(
                        scenario=scenario,
                        target_id=target_id,
                        outer_split=outer,
                        status=new["status"],
                        original_selected_features=json.dumps(old["selected_features"]),
                        selected_features=json.dumps(new["selected_features"]),
                        jaccard=len(old_set & new_set) / len(old_set | new_set)
                        if ok
                        else np.nan,
                        identical_set=(old_set == new_set) if ok else None,
                        identical_order=(
                            old["selected_features"] == new["selected_features"]
                        )
                        if ok
                        else None,
                    )
                )

    comparisons = []
    for scenario in SENSITIVITY_REPORT_SCENARIOS:
        for combined, clinical in [
            ("combined_lr", "clinical_lr"),
            ("combined_lr", "clinical_lr_matched_k"),
            ("combined_lr_unweighted", "clinical_lr"),
            ("combined_xgb", "clinical_xgb"),
        ]:
            row = dict(
                scenario=scenario,
                combined_target_id=combined,
                clinical_target_id=clinical,
                status="unavailable",
            )
            if (scenario, combined) in sets and (scenario, clinical) in sets:
                a, b = sets[(scenario, combined)], sets[(scenario, clinical)]
                if not a.patient_id.equals(b.patient_id) or not a.y.equals(b.y):
                    raise ValueError("Unpaired model comparison")
                row.update(
                    status="complete",
                    n=len(a),
                    events=int(a.y.sum()),
                    **metric_comparison(
                        a.y, a.probability_raw, b.probability_raw, weights[len(a)]
                    ),
                )
            comparisons.append(row)

    patterns = []
    for column in [c for c in data if c not in ["patient_id", "y"]] + [
        "any_clinical_predictor"
    ]:
        missing = (
            data.drop(columns=["patient_id", "y"]).isna().any(axis=1)
            if column == "any_clinical_predictor"
            else data[column].isna()
        )
        patterns.append(
            dict(
                predictor=column,
                n=len(data),
                missing_n=int(missing.sum()),
                missing_percent=float(missing.mean() * 100),
                missing_cspca=int(data.loc[missing, "y"].sum()),
                missing_non_cspca=int((data.loc[missing, "y"] == 0).sum()),
                complete_n=int((~missing).sum()),
                missing_ids="|".join(data.loc[missing, "patient_id"]),
            )
        )
    tables = dict(
        missing_data_pattern=pd.DataFrame(patterns),
        missing_data_sensitivity=pd.DataFrame(performance),
        missing_data_model_comparisons=pd.DataFrame(comparisons),
        missing_data_prediction_changes=pd.DataFrame(changes),
        missing_data_feature_stability=pd.DataFrame(stability),
        missing_data_fit_availability=pd.DataFrame(availability),
    )
    return tables


def sensitivity_report_save_figure(fig, output, name):
    fig.text(
        0.02,
        0.006,
        "Post hoc sensitivity of fixed prior procedures; primary analysis unchanged",
        fontsize=8,
        color="#555555",
    )
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(
            output / "figures" / f"{name}.{extension}", dpi=220, bbox_inches="tight"
        )
    plt.close(fig)


def figures(tables, output):
    performance = tables["missing_data_sensitivity"]
    labels = (
        performance.drop_duplicates("target_id").set_index("target_id").label.to_dict()
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), sharex=True)
    for ax, target in zip(axes.ravel(), labels):
        rows = performance[performance.target_id == target].set_index("scenario")
        for i, scenario in enumerate(SENSITIVITY_REPORT_SCENARIOS):
            row = rows.loc[scenario]
            if row.status != "complete":
                ax.text(0.52, i, "Unavailable", fontsize=8, color="#777777")
                continue
            color = "#777777" if scenario.startswith("imputation_1") else "#176b91"
            ax.errorbar(
                row.roc_auc,
                i,
                xerr=[
                    [row.roc_auc - row.roc_auc_ci_low],
                    [row.roc_auc_ci_high - row.roc_auc],
                ],
                fmt="o",
                color=color,
                capsize=3,
                markersize=4,
            )
            ax.text(0.99, i, f"{row.roc_auc:.3f}", va="center", ha="right", fontsize=8)
        ax.set_yticks(
            range(len(SENSITIVITY_REPORT_SCENARIOS)),
            [SENSITIVITY_REPORT_LABELS[s] for s in SENSITIVITY_REPORT_SCENARIOS],
            fontsize=8,
        )
        ax.invert_yaxis()
        ax.set_xlim(0.35, 1.01)
        ax.set_xlabel("AUC (conditional 95% interval)")
        ax.set_title(labels[target], fontsize=11)
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    sensitivity_report_save_figure(fig, output, "missing_data_auc_sensitivity")

    changes = tables["missing_data_prediction_changes"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True)
    for ax, target in zip(axes, ["combined_lr", "clinical_lr"]):
        part = changes[(changes.target_id == target) & changes.originally_missing_psa]
        for pid, group in part.groupby("patient_id"):
            series = group.set_index("scenario")
            values = [float(group.baseline_probability_raw.iloc[0])] + [
                float(series.loc[s, "probability_raw"]) if s in series.index else np.nan
                for s in [
                    "imputation_2",
                    "imputation_3",
                    "imputation_4",
                    "imputation_5",
                ]
            ]
            ax.plot(
                range(5), values, "o-", alpha=0.7, linewidth=1, markersize=3, label=pid
            )
        ax.set_xticks(range(5), [f"MICE {i}" for i in range(1, 6)], fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(labels[target])
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylabel("Mean held-out probability")
    axes[1].legend(
        fontsize=7,
        loc="lower right",
        title="Patients with missing PSA",
        title_fontsize=8,
        ncol=2,
    )
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    sensitivity_report_save_figure(
        fig, output, "missing_data_missing_record_predictions"
    )
    return dict(
        missing_data_auc_sensitivity="Sensitivity of six fixed primary analysis roles across five original completed MICE datasets. Dataset 1 is the primary analysis. Dataset 1 evaluated on 93 reuses its predictions on the complete cases; complete-case refitting excludes seven patients from training and evaluation. MICE was performed once before cross-validation using an original outcome column; no fold-local imputation was performed. Estimates use the mean of five held-out probabilities. Intervals use 5,000 stratified patient-bootstrap samples conditional on fixed predictions; they omit model development, selection and between-imputation uncertainty. These are separate analyses, not Rubin-pooled inference.",
        missing_data_missing_record_predictions="Mean held-out probabilities for seven patients with originally missing PSA and PSA density, all without the current csPCa outcome. Each line tracks one patient across five original completed MICE datasets. Within each dataset the patient's imputed PSA and PSA density are fixed across all folds. Rankings and models were refitted using each completed dataset. Raw scores are not independently calibrated absolute risks.",
    )


def narratives(tables, plan):
    performance = tables["missing_data_sensitivity"].set_index(
        ["target_id", "scenario"]
    )

    def auc(target, scenario):
        row = performance.loc[(target, scenario)]
        return f"{row.roc_auc:.3f}" if row.status == "complete" else "unavailable"

    def alternatives(target):
        return ", ".join(
            f"dataset {i}: {auc(target, f'imputation_{i}')}" for i in range(2, 6)
        )

    availability = tables["missing_data_fit_availability"]
    unavailable = int((~availability.performance_available).sum())
    methods = (
        "Missing serum total PSA was handled using the five original completed datasets generated in R with mice, predictive mean matching, 20 iterations and seed 42. The imputation model included age, prostate volume and the original csPCa column. PSA density was calculated afterward as completed PSA divided by observed prostate volume. The original csPCa column contained 32 positive values and differed from the current analysis endpoint, which classified 15 patients as having csPCa; model outcomes were not replaced. Imputation was performed on the whole dataset before cross-validation and was outcome-informed. Within each completed dataset, PSA and PSA density were fixed across all cross-validation fits; no further imputation or density recomputation was performed. The first completed dataset was used for the primary analysis, consistent with the original modeling workflow.\n\n"
        "A post hoc sensitivity analysis refitted six procedures selected once from the imputation-1 primary analysis using each of completed datasets 2 through 5. Feature count, selector hyperparameters and refit mode were fixed; a new winner was not selected within each sensitivity dataset. Training-subset filtering, scaling, mean-importance feature ranking and classifier fitting were repeated using each completed dataset. Ranking used only the mean absolute standardized logistic coefficient or mean absolute training SHAP value across inner fits in which the feature survived preprocessing, including fitted zero importances. Frequency was descriptive; exact mean ties were ordered by feature name.\n\n"
        "A secondary complete-case refit excluded seven patients with originally missing PSA, all without csPCa, and included 93 patients with all 15 csPCa cases. Original inner and outer memberships were retained after excluding those seven patients. Every analysis retained five outer folds repeated five times and averaged each patient's five held-out probabilities. Complete-case refitting was compared with the imputation-1 primary predictions evaluated on the same 93 patients. AUC, average precision, Brier score, calibration diagnostics, prediction changes and feature-set agreement were assessed. Paired metric differences used 5,000 stratified paired patient-bootstrap samples (seed 20261018), conditional on each fixed set of predictions. Intervals exclude model refitting, selection and between-imputation uncertainty. Results from the five datasets were reported separately; neither Rubin pooling nor a pooled multiple-imputation AUC was performed. A procedure was unavailable if any required fit failed; incomplete repeats or smaller feature subsets were not substituted."
    )
    results = (
        f"For the highlighted combined logistic model, AUC was {auc('combined_lr', 'imputation_1')} using completed MICE dataset 1; alternative completed datasets yielded {alternatives('combined_lr')}. For the clinical logistic comparator, dataset-1 AUC was {auc('clinical_lr', 'imputation_1')}; alternatives yielded {alternatives('clinical_lr')}. On the same 93 complete cases, imputation-1 primary predictions had AUCs of {auc('combined_lr', 'imputation_1_complete_case')} and {auc('clinical_lr', 'imputation_1_complete_case')}; after complete-case refitting, AUCs were {auc('combined_lr', 'complete_case')} and {auc('clinical_lr', 'complete_case')}, respectively. "
        f"All {len(plan['scenarios']) * len(plan['targets'])} planned sensitivity scenario-role combinations were retained in the availability registry; {unavailable} lacked complete evaluable fits. Tables report conditional intervals and paired differences for both algorithms and the additional logistic references."
    )
    paired = tables["missing_data_model_comparisons"]
    paired = paired[
        (paired.combined_target_id == "combined_lr")
        & (paired.clinical_target_id == "clinical_lr")
    ]
    cc = performance.loc[("combined_lr", "complete_case")]
    if cc.status == "complete":
        results += (
            f" The combined model's matched complete-case AUC change was {cc.delta_roc_auc:+.3f} "
            f"(conditional 95% interval {cc.delta_roc_auc_ci_low:+.3f} to {cc.delta_roc_auc_ci_high:+.3f})."
        )
    if (
        len(paired) == len(SENSITIVITY_REPORT_SCENARIOS)
        and paired.status.eq("complete").all()
    ):
        if (
            (paired.delta_roc_auc_ci_low <= 0) & (paired.delta_roc_auc_ci_high >= 0)
        ).all():
            results += " All conditional intervals for combined-versus-clinical AUC differences included zero."
        else:
            significant = paired[
                (paired.delta_roc_auc_ci_low > 0) | (paired.delta_roc_auc_ci_high < 0)
            ]
            results += (
                " Conditional intervals for combined-versus-clinical AUC differences excluded zero in: "
                + ", ".join(SENSITIVITY_REPORT_LABELS[s] for s in significant.scenario)
                + ". These comparisons remain exploratory and conditional on model selection."
            )
    if plan.get("distinct_primary_procedures", 6) < 6:
        results += (
            f" The six analysis roles corresponded to {plan['distinct_primary_procedures']} distinct procedures; "
            "roles selecting the same procedure are identified explicitly."
        )
    if not plan.get("matched_clinical_is_exact_k", True):
        matched = next(
            t for t in plan["targets"] if t["target_id"] == "clinical_lr_matched_k"
        )
        results += f" The size-comparison clinical reference used k={matched['requested_k']}, the largest available clinical model no larger than the combined model; an exact size match was unavailable."
    discussion = "Differences across completed datasets quantify sensitivity to the original imputed PSA values and the resulting changes in feature ranking and fitted models. They do not quantify the complete uncertainty of the missing-data process. Whole-dataset imputation used an outcome variable before cross-validation, allowing information unavailable at prospective prediction time to influence the inputs. Consequently, the cross-validation estimates do not validate an end-to-end procedure for new patients with missing PSA. Complete-case refitting additionally changes the training sample; its comparison with matched primary predictions cannot isolate an imputation effect."
    limitations = "The analysis used five previously generated completed datasets, with the first designated as primary. The imputation model included the original csPCa column, which was different from the current 15-case endpoint. This outcome-informed preprocessing precedes cross-validation and may produce optimistic performance estimates. Sensitivity refits do not remove that limitation. The analyses were post hoc and restricted to six roles selected in the same small cohort; all intervals condition on selected procedures and fixed predictions, without Rubin pooling or between-imputation variance. The observed range across imputations is not a confidence interval. Complete-case analysis excluded seven non-csPCa patients and changed the prevalence from 15.0% to 16.1%; it is a secondary comparison and is not assumed less biased. Independent validation remains necessary."
    references = "Sterne JAC, White IR, Carlin JB, et al. Multiple imputation for missing data in epidemiological and clinical research: potential and pitfalls. BMJ. 2009;338:b2393. https://www.bmj.com/content/338/bmj.b2393\n\nHoogland J, van Barreveld M, Debray TPA, et al. Handling missing predictor values when validating and applying a prediction model to new patients. Statistics in Medicine. 2020;39(25):3591-3607. https://doi.org/10.1002/sim.8682"
    return dict(
        methods=methods,
        results=results,
        discussion=discussion,
        limitations=limitations,
        references=references,
    )


def build_missing_data_publication(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    require_missing_data_validation(root)
    plan_path = root / "audit/missing_data_sensitivity_plan.json"
    plan = load_json(plan_path)
    for folder in ["tables", "figures", "reports"]:
        (output / folder).mkdir(parents=True, exist_ok=True)
    tables = collect_tables(root)
    for name, table in tables.items():
        table.to_csv(
            output / "tables" / f"{name}.csv", index=False, float_format="%.17g"
        )
    captions = figures(tables, output)
    text = narratives(tables, plan)
    report_path = output / "reports/missing_data_sensitivity.txt"
    report_path.write_text(
        "Missing-data sensitivity analysis\n\n"
        + "\n\n".join(text.values())
        + "\n\n"
        + tables["missing_data_sensitivity"][
            [
                "target_id",
                "scenario",
                "n",
                "status",
                "roc_auc",
                "baseline_roc_auc",
                "delta_roc_auc",
                "delta_roc_auc_ci_low",
                "delta_roc_auc_ci_high",
            ]
        ].to_string(index=False)
        + "\n",
        encoding="utf-8",
    )
    sources = [
        plan_path,
        Path(__file__),
        root / "audit/missing_data_sensitivity_validation.json",
        root / "sensitivity/missing_data/results_manifest.json",
        root / "sensitivity/missing_data/patient_predictions.csv",
        root / "sensitivity/missing_data/fit_statuses.csv",
        root / "results/predictions.csv",
        root / "data/Clinical_Only.csv",
        root / "source/original_clinical.csv",
    ]
    sources += [root / f"source/clinical_imputation_{i}.csv" for i in range(1, 6)]
    outputs = [output / "tables" / f"{name}.csv" for name in tables] + [report_path]
    outputs += [
        output / "figures" / f"{name}.{ext}"
        for name in captions
        for ext in ["png", "pdf", "svg"]
    ]
    manifest = dict(
        status="complete_exploratory",
        primary_analysis_unchanged=True,
        primary_records=100,
        complete_case_records=93,
        events=15,
        missing_psa_records=7,
        missing_psa_events=0,
        procedures=6,
        primary_completed_dataset=1,
        imputation_scope="whole_dataset_outcome_informed_before_CV",
        pooled_inference=False,
        scenarios=plan["scenarios"],
        bootstrap_samples=plan["bootstrap_samples"],
        bootstrap_seed=plan["bootstrap_seed"],
        bootstrap_scope=plan["bootstrap_scope"],
        primary_results_overwritten=False,
        new_winner_selection=False,
        source_sha256={str(p): sensitivity_report_sha(p) for p in sources},
        output_sha256={str(p): sensitivity_report_sha(p) for p in outputs},
    )
    audit_path = root / "audit/missing_data_sensitivity_results.json"
    audit_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return dict(
        tables=tables,
        captions=captions,
        **text,
        manifest=manifest,
        source_paths=sources + [audit_path],
    )


def sensitivity_report_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    args = parser.parse_args()
    result = build_missing_data_publication(
        args.revision, args.revision / "publication"
    )
    print(
        json.dumps(
            {k: v for k, v in result["manifest"].items() if not isinstance(v, dict)}
        )
    )


# Rankings


def rankings_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rankings_read_json(path):
    return json.loads(Path(path).read_text())


def rankings_write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rankings_read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def display_feature(name):
    if "_bottleneck_" in name:
        kind, channel = name.split("_bottleneck_")[1].split("_channel_")
        return (
            {"avg": "Mean", "max": "Maximum", "std": "SD"}[kind]
            + " · channel "
            + channel
        )
    return {
        "PSA_Total": "PSA",
        "PSA_Density": "PSA density",
        "Prostate_Volume": "Prostate volume",
        "Weight_(Kg)": "Weight",
        "Height_(cm)": "Height",
    }.get(name, name)


def target_definitions(root):
    best = rankings_read_csv(root / "publication/tables/best_observed_k_registry.csv")
    if len(best) != 14 or best.duplicated(["modality", "algorithm"]).any():
        raise ValueError("Expected 14 complete pool/algorithm representatives")
    targets = []
    for row in best.sort_values(["algorithm", "modality"]).to_dict("records"):
        targets.append(
            dict(
                target_id=row["modality"] + "__" + row["algorithm"],
                modality=row["modality"],
                algorithm=row["algorithm"],
                selector_id=row["selector_id"],
                candidate_id=row["candidate_id"],
                requested_k=int(row["requested_k"]),
                refit_mode=row["refit_mode"],
                roc_auc=float(row["roc_auc"]),
            )
        )
    highlights = []
    for algorithm in ("logistic", "xgboost"):
        part = best[
            (best.algorithm == algorithm) & best.modality.str.endswith("_Clinical")
        ].sort_values(
            ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
            ascending=[False, False, True, True, True],
        )
        modality = part.iloc[0].modality
        highlights.extend(
            next(
                t for t in targets if t["algorithm"] == algorithm and t["modality"] == m
            )
            for m in (modality, "Clinical_Only")
        )
    return targets, highlights


def score_summary(names, scores, appearances, compact_counts, outer_counts):
    """Use every fitted importance including zeros; never fill filtered values."""
    result = pd.DataFrame({"feature": names}).set_index("feature")
    means = scores.groupby("feature").agg(
        mean_abs_importance_when_eligible=("absolute_importance", "mean"),
        std_abs_importance_when_eligible=("absolute_importance", "std"),
        mean_signed_importance_when_eligible=("signed_importance", "mean"),
        eligible_inner_fits=("feature", "size"),
    )
    counts = (
        pd.Series(appearances, dtype=object).value_counts().rename("inner_top15_count")
    )
    result = result.join(means).join(counts).reset_index()
    for field in ("eligible_inner_fits", "inner_top15_count"):
        result[field] = result[field].fillna(0).astype(int)
    result["inner_top15_frequency"] = result.inner_top15_count / 625
    result["eligible_fraction"] = result.eligible_inner_fits / 625
    result["outer_compact_count"] = (
        result.feature.map(compact_counts).fillna(0).astype(int)
    )
    result["outer_top15_count"] = result.feature.map(outer_counts).fillna(0).astype(int)
    result["importance_rank"] = result.mean_abs_importance_when_eligible.rank(
        method="min", ascending=False
    )
    result["display_feature"] = result.feature.map(display_feature)
    return result.sort_values(
        ["mean_abs_importance_when_eligible", "feature"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)


def collect(root, targets):
    from collections import Counter

    summaries = []
    fold_rows = []
    final_rows = []
    all_scores = []
    sources = []
    config = rankings_read_json(root / "protocol.json")
    for target in targets:
        scores = []
        appearances = []
        compact = Counter()
        outer_top = Counter()
        data_path = root / "data" / config["modalities"][target["modality"]]
        names = [
            x
            for x in rankings_read_csv(data_path).columns
            if x not in ("patient_id", "y")
        ]
        sources.append(data_path)
        for outer in range(25):
            base = (
                root / "results/checkpoints" / target["modality"] / f"outer_{outer:03d}"
            )
            sources.extend((base / "rankings.json", base / "candidates.json"))
            ranking = next(
                x
                for x in rankings_read_json(base / "rankings.json")
                if x["selector_id"] == target["selector_id"]
            )
            if ranking["status"] != "complete" or len(ranking["inner_fits"]) != 25:
                raise ValueError("Incomplete ranking source")
            for fit in ranking["inner_fits"]:
                if fit["status"] != "complete":
                    raise ValueError("Incomplete inner fit")
                top = {row["feature"] for row in fit["top_features"]}
                appearances.extend(top)
                for row in fit["feature_importances"]:
                    scores.append(
                        dict(
                            target_id=target["target_id"],
                            outer_split=outer,
                            inner_split=fit["inner_split"],
                            feature=row["feature"],
                            signed_importance=row["coefficient"],
                            absolute_importance=row["abs_coefficient"],
                            in_inner_top15=row["feature"] in top,
                        )
                    )
            fold_rows.extend(
                dict(target_id=target["target_id"], outer_split=outer, **row)
                for row in ranking["aggregate_features"]
            )
            outer_top.update(ranking["ranked_features"])
            candidate = next(
                x
                for x in rankings_read_json(base / "candidates.json")
                if x["candidate_id"] == target["candidate_id"]
            )
            if candidate["status"] != "complete":
                raise ValueError("Incomplete selected representative")
            compact.update(candidate["selected_features"])
            final_rows.extend(
                dict(
                    target_id=target["target_id"],
                    outer_split=outer,
                    k=target["requested_k"],
                    rank=rank,
                    feature=feature,
                )
                for rank, feature in enumerate(candidate["selected_features"], 1)
            )
        frame = pd.DataFrame(scores)
        if frame.duplicated(["outer_split", "inner_split", "feature"]).any():
            raise ValueError("Repeated feature/fit")
        summary = score_summary(names, frame, appearances, compact, outer_top)
        for field in (
            "target_id",
            "modality",
            "algorithm",
            "selector_id",
            "candidate_id",
            "requested_k",
        ):
            summary[field] = target[field]
        summary["importance_unit"] = (
            "absolute_standardized_logistic_coefficient"
            if target["algorithm"] == "logistic"
            else "training_mean_absolute_TreeSHAP_raw_margin"
        )
        summaries.append(summary)
        all_scores.append(frame)
    return dict(
        rankings=pd.concat(summaries, ignore_index=True),
        outer_fold_rankings=pd.DataFrame(fold_rows),
        final_compact_selections=pd.DataFrame(final_rows),
        all_inner_importances=pd.concat(all_scores, ignore_index=True),
    ), list(dict.fromkeys(sources))


def rankings_save(fig, base, name, pdf):
    fig.text(
        0.015,
        0.005,
        "Mean absolute importance determines selection. Frequencies are descriptive; overlapping fits are not independent.",
        fontsize=8,
        color="#555555",
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(base / "figures" / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def target_label(target):
    return (
        RESULTS_MODALITIES[target["modality"]]
        + " | "
        + RESULTS_ALGORITHMS[target["algorithm"]]
    )


def ranking_figure(summary, targets, base, pdf, frequency=False):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    for ax, target in zip(axes.ravel(), targets):
        part = (
            summary[summary.target_id == target["target_id"]]
            .dropna(subset=["mean_abs_importance_when_eligible"])
            .sort_values(
                ["mean_abs_importance_when_eligible", "feature"],
                ascending=[False, True],
            )
            .head(15)
            .iloc[::-1]
        )
        score = (
            "inner_top15_frequency"
            if frequency
            else "mean_abs_importance_when_eligible"
        )
        ax.barh(
            range(len(part)),
            part[score],
            color=[
                "#C47725" if "_bottleneck_" not in name else "#287A9F"
                for name in part.feature
            ],
        )
        ax.set_yticks(
            range(len(part)),
            [
                f"{int(row.importance_rank)}. {row.display_feature}"
                for row in part.itertuples()
            ],
            fontsize=8.5,
        )
        maximum = max(part[score].max(), 0.01)
        for i, row in enumerate(part.itertuples()):
            value = getattr(row, score)
            label = (
                f"{row.inner_top15_count}/625; eligible {row.eligible_inner_fits}"
                if frequency
                else f"{value:.3f}; n={row.eligible_inner_fits}"
            )
            ax.text(value + maximum * 0.02, i, label, va="center", fontsize=8)
        ax.set_xlim(0, maximum * 1.8 if frequency else maximum * 1.65)
        if frequency:
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel(
            "Inner top-15 frequency; feature order remains mean importance"
            if frequency
            else (
                "Mean |standardized coefficient|"
                if target["algorithm"] == "logistic"
                else "Mean training |SHAP| (raw margin)"
            )
        )
        ax.set_title(target_label(target), fontsize=10.5)
        ax.grid(axis="x", alpha=0.15)
    title = (
        "Frequency diagnostics for the same top 15 importance-ranked predictors"
        if frequency
        else "Top 15 by mean absolute importance only"
    )
    detail = (
        "Frequency does not change ordering, selection or tie-breaking. Counts pool 25 outer × 25 inner fits."
        if frequency
        else "Every eligible fit contributes, including zero importance. n = eligible fits out of 625; filtered values are undefined."
    )
    fig.suptitle(title, fontsize=16, y=0.99)
    fig.text(0.5, 0.955, detail, ha="center", fontsize=9)
    fig.text(
        0.5,
        0.93,
        "Orange: clinical variables. Blue: deep MRI features. Pooled summaries are descriptive.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.925))
    rankings_save(
        fig,
        base,
        "02_frequency_diagnostics" if frequency else "01_mean_importance",
        pdf,
    )


def outer_figure(tables, targets, base, pdf):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, target in zip(axes.ravel(), targets):
        part = tables["outer_fold_rankings"]
        part = (
            part[(part.target_id == target["target_id"]) & (part.outer_split == 0)]
            .sort_values("aggregated_rank")
            .head(15)
            .iloc[::-1]
        )
        ax.barh(range(len(part)), part.mean_abs_coefficient, color="#287A9F")
        ax.set_yticks(
            range(len(part)),
            [
                f"{int(row.aggregated_rank)}. {display_feature(row.feature)}"
                for row in part.itertuples()
            ],
            fontsize=8,
        )
        maximum = max(part.mean_abs_coefficient.max(), 0.01)
        for i, row in enumerate(part.itertuples()):
            ax.text(
                row.mean_abs_coefficient + maximum * 0.015,
                i,
                f"{row.mean_abs_coefficient:.3f}; eligible {row.eligible_count}/25; top15 {row.selected_count}/25",
                fontsize=7.5,
                va="center",
            )
        ax.set_xlim(0, maximum * 2)
        ax.set_xlabel("Mean absolute importance across eligible inner fits")
        ax.set_title(target_label(target), fontsize=10)
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Actual training-only ranking: outer partition 1", fontsize=16, y=0.99)
    fig.text(
        0.5,
        0.95,
        "Order: mean absolute importance descending; exact equal means use feature name only. Frequency has no role.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    rankings_save(fig, base, "03_outer_ranking_example", pdf)


def flow_figure(base, pdf):
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set(xlim=(0, 12), ylim=(0, 9))
    ax.axis("off")

    def box(x, y, w, h, text, color="#E5EFF5"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=.12",
                facecolor=color,
                edgecolor="#527489",
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=10,
            linespacing=1.4,
        )

    def arrow(a, b):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(arrowstyle="->", lw=1.6, color="#527489"),
        )

    box(
        2,
        7.75,
        8,
        0.65,
        "Original MICE completion 1 fixed before CV\nRanking models use each outer training set",
    )
    arrow((6, 7.6), (6, 7.15))
    box(
        2,
        5.85,
        8,
        1.1,
        "25 inner training fits: five folds × five repetitions\nFixed completed values → training-only filtering\nLR: standardize and fit penalized selector; XGBoost: fit selector",
    )
    arrow((4, 5.7), (3, 5.15))
    arrow((8, 5.7), (9, 5.15))
    box(
        0.4,
        3.55,
        5.2,
        1.4,
        "Actual selection rule\nCapture every eligible predictor before top-15 cutoff\nLR: |coefficient|; XGBoost: mean |training SHAP|\nAverage across eligible fits, including zero values\nFiltered predictors are undefined, not zero-filled",
    )
    arrow((3, 3.4), (3, 2.9))
    box(
        6.4,
        3.55,
        5.2,
        1.4,
        "Descriptive diagnostics only\nCount eligibility and inner top-15 appearances\nDisplay frequencies alongside mean importance\nFrequency never changes the ranking\nNo minimum eligibility threshold",
        color="#F6EADB",
    )
    box(
        0.4,
        1.15,
        5.2,
        1.55,
        "Rank by mean absolute importance only\nExact equal means: feature name alphabetically\nLR: exclude means ≤ declared zero tolerance\nTake first k → refit on outer training records\nEvaluate on outer held-out records",
    )
    box(
        6.4,
        1.15,
        5.2,
        1.55,
        "Repeat across 25 outer partitions\nEach record has five held-out probabilities\nAverage probabilities within record\n625-fit feature summaries are descriptive\nFinal compact inclusion: count out of 25 fits",
        color="#F6EADB",
    )
    arrow((5.75, 1.9), (6.2, 1.9))
    fig.suptitle(
        "Mean-importance ranking and separate frequency analysis", fontsize=17, y=0.99
    )
    rankings_save(fig, base, "04_ranking_workflow", pdf)


def compact_figure(tables, targets, base, pdf):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    for ax, target in zip(axes.ravel(), targets):
        part = tables["rankings"]
        part = (
            part[
                (part.target_id == target["target_id"]) & (part.outer_compact_count > 0)
            ]
            .sort_values(
                ["mean_abs_importance_when_eligible", "feature"],
                ascending=[False, True],
            )
            .head(25)
            .iloc[::-1]
        )
        ax.barh(range(len(part)), part.outer_compact_count, color="#589671")
        ax.set_yticks(range(len(part)), part.display_feature, fontsize=7.5)
        for i, count in enumerate(part.outer_compact_count):
            ax.text(count + 0.3, i, f"{count}/25", va="center", fontsize=8)
        ax.set(xlim=(0, 30), xlabel="Final compact-model inclusion count")
        ax.set_title(
            target_label(target) + f" | k={target['requested_k']}", fontsize=10
        )
    fig.suptitle(
        "Final compact inclusion frequency: descriptive analysis", fontsize=16, y=0.99
    )
    fig.text(
        0.5,
        0.95,
        "Features remain ordered by pooled mean importance. Up to 25 included predictors shown; complete counts are in the workbook.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    rankings_save(fig, base, "05_final_compact_frequency", pdf)


def export(root):
    base = root / "feature_rankings"
    for folder in ("figures", "tables"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    targets, highlights = target_definitions(root)
    tables, sources = collect(root, targets)
    for name, frame in tables.items():
        frame.to_csv(base / "tables" / f"{name}.csv", index=False, float_format="%.17g")
    with PdfPages(base / "feature_ranking_illustrations.pdf") as pdf:
        ranking_figure(tables["rankings"], highlights, base, pdf)
        ranking_figure(tables["rankings"], highlights, base, pdf, True)
        outer_figure(tables, highlights, base, pdf)
        flow_figure(base, pdf)
        compact_figure(tables, highlights, base, pdf)
    notes = [
        (
            "Scope",
            "Four illustrated highlights: the best-observed combined model for each algorithm and its clinical-only comparator. Full tables cover one best-observed candidate in each of the 14 predictor-pool/algorithm combinations. Selection of displayed candidates is exploratory.",
        ),
        (
            "Selection",
            "Within each outer training set, rank solely by mean absolute importance across eligible fits among the 25 inner fits. Include fitted zero values. Exact equal means use feature name alphabetically; frequency and best inner rank never break ties. Logistic mean importance at or below 10^-6 is excluded from the selectable prefix.",
        ),
        (
            "Importance units",
            "Absolute standardized coefficients from penalized balanced logistic ranking models; mean absolute training TreeSHAP on the raw-margin scale for XGBoost. These are selector importances, not coefficients from the final compact refit. Different algorithms use different scales.",
        ),
        (
            "Eligibility",
            "A predictor removed by variance/correlation filtering has no fitted importance in that fit. It is omitted from that predictor's mean rather than treated as zero. No minimum eligible-fit threshold is applied; a mean based on few eligible fits may be unstable.",
        ),
        (
            "Frequency",
            "Inner top-15 frequency is a descriptive count out of 625 overlapping fits. The same historical per-fit top-15 definition is retained: LR excludes coefficients at or below its zero tolerance; XGBoost can include zero-SHAP entries. Frequency is not used in feature selection.",
        ),
        (
            "Clinical frequency",
            "Only five or six clinical predictors survive filtering, so a top-15 cutoff provides little frequency discrimination. High frequency does not imply equal predictive importance.",
        ),
        (
            "Pooled versus fitted ranking",
            "The pooled 625-fit summary is descriptive. Actual models use 25 separate outer-specific rankings, each calculated from 25 inner fits. A global pooled ranking is never fitted and evaluated on the same cohort.",
        ),
        (
            "Final inclusion",
            "Final compact-model inclusion is a separate count out of 25 outer fits. The compact subsets can vary across outer partitions even with fixed k.",
        ),
        (
            "No new fitting in this report",
            "All values are read from saved mean-ranking model artifacts. This reporting script does not refit models or alter primary predictions. The main model revision uses original MICE completion 1 fixed before CV. Mean-importance ranking is retained; filtering, scaling and model fitting use training subsets. Original outcome-informed imputation limits independence of validation.",
        ),
    ]
    with pd.ExcelWriter(base / "feature_rankings.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(notes, columns=["Topic", "Explanation"]).to_excel(
            writer, sheet_name="Guide", index=False
        )
        pd.DataFrame(targets).to_excel(
            writer, sheet_name="Selected_procedures", index=False
        )
        tables["rankings"].to_excel(
            writer, sheet_name="All_feature_scores", index=False
        )
        tables["outer_fold_rankings"].to_excel(
            writer, sheet_name="Outer_fold_rankings", index=False
        )
        tables["final_compact_selections"].to_excel(
            writer, sheet_name="Final_compact_selections", index=False
        )
        for i, target in enumerate(targets, 1):
            tables["rankings"][
                tables["rankings"].target_id == target["target_id"]
            ].head(15).to_excel(writer, sheet_name=f"Top15_{i:02d}", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                width = min(
                    68,
                    max(
                        12,
                        max(len(str(cell.value or "")) for cell in list(column)[:200])
                        + 2,
                    ),
                )
                sheet.column_dimensions[column[0].column_letter].width = width
    (base / "feature_ranking_guide.txt").write_text(
        "Mean-importance feature ranking\n\n"
        + "\n\n".join(a + ": " + b for a, b in notes)
        + "\n"
    )
    sources.extend(
        [
            root / "protocol.json",
            root / "results/predictions.csv",
            root / "results/candidate_statuses.csv",
            root / "results/aggregation_manifest.json",
            root / "publication/tables/best_observed_k_registry.csv",
            Path(__file__),
        ]
    )
    manifest = dict(
        status="complete",
        ranking_rule="mean_absolute_importance_over_eligible_inner_fits_including_zero",
        frequency_role="descriptive_only_no_tie_break",
        exact_mean_ties="feature_name_ascending",
        targets=targets,
        illustrated_targets=highlights,
        selector_fits=len(targets) * 625,
        inner_fits_per_target=625,
        outer_fits=25,
        primary_results_changed_by_reporting=False,
        source_sha256={
            str(p.resolve()): rankings_sha(p) for p in dict.fromkeys(sources)
        },
        output_sha256={
            str(p.resolve()): rankings_sha(p)
            for p in sorted(base.rglob("*"))
            if p.is_file() and p.name not in ("manifest.json", "verification.json")
        },
    )
    rankings_write_json(base / "manifest.json", manifest)
    return manifest


def rankings_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Compatibility option; reporting does not fit models",
    )
    root = parser.parse_args().revision.resolve()
    result = export(root)
    print(
        json.dumps(
            dict(
                status=result["status"],
                selector_fits=result["selector_fits"],
                targets=len(result["targets"]),
                illustrated_targets=len(result["illustrated_targets"]),
            )
        )
    )


# Stability


PROBABILITY_EXTREMITY = 1e-6
COEFFICIENT_DESCRIPTIVE_CUTS = (10.0, 25.0, 50.0, 100.0)


def stability_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stability_read_json(path):
    return json.loads(Path(path).read_text())


def load_module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def model_diagnostics(model, values, y, expected_mode, saved):
    """Independent training-score reconstruction; never calls fit()."""
    expected_weight = "balanced" if expected_mode == "unpenalized_balanced" else None
    if expected_mode not in {"unpenalized_balanced", "unpenalized_unweighted"}:
        raise ValueError("Audit only accepts an explicit unpenalized mode")
    if (
        model.penalty is not None
        or model.solver != "lbfgs"
        or model.class_weight != expected_weight
    ):
        raise ValueError("Saved final model differs from the declared unpenalized mode")
    probability = np.asarray(model.predict_proba(values)[:, 1], dtype=float)
    if (
        not np.isfinite(probability).all()
        or not np.isfinite(model.coef_).all()
        or not np.isfinite(model.intercept_).all()
    ):
        raise ValueError(
            "Accepted model has nonfinite parameters or training probabilities"
        )
    weights = compute_sample_weight(model.class_weight, y)
    design = np.column_stack([np.ones(len(y)), values])
    gradient = design.T @ (weights * (probability - y)) / weights.sum()
    maximum_gradient = float(np.max(np.abs(gradient)))
    if not saved["eligible"] or saved["reason"] != "passed":
        raise ValueError("Accepted model has a failed eligibility record")
    if not np.isclose(
        maximum_gradient, saved["weighted_gradient_max_abs"], rtol=1e-9, atol=1e-12
    ):
        raise ValueError("Saved weighted gradient does not reproduce")
    iterations = int(np.max(model.n_iter_))
    if iterations != saved["n_iter"]:
        raise ValueError("Saved iteration count differs from estimator")
    low_count = int(np.sum(probability < PROBABILITY_EXTREMITY))
    high_count = int(np.sum(probability > 1 - PROBABILITY_EXTREMITY))
    return {
        "training_n": len(y),
        "training_events": int(np.sum(y)),
        "max_absolute_coefficient": float(np.max(np.abs(model.coef_))),
        "absolute_intercept": float(np.max(np.abs(model.intercept_))),
        "training_probability_min": float(probability.min()),
        "training_probability_max": float(probability.max()),
        "training_probability_below_1e_minus_6": low_count,
        "training_probability_above_1_minus_1e_minus_6": high_count,
        "extreme_training_probability_count": low_count + high_count,
        "n_iter": iterations,
        "weighted_gradient_max_abs": maximum_gradient,
        "weighted_gradient_tolerance": float(saved["weighted_gradient_tolerance"]),
        "saved_eligibility_passed": bool(saved["eligible"]),
        "saved_design_rank": int(saved["design_rank"]),
        "saved_design_columns": int(saved["design_columns"]),
        "saved_separation_margin_sum": float(saved["separation_margin_sum"]),
    }


def quantiles(values):
    probabilities = (0.0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    return {
        str(probability): float(value)
        for probability, value in zip(
            probabilities, np.quantile(np.asarray(values, float), probabilities)
        )
    }


def summarize(rows):
    result = {"fit_occurrences": len(rows)}
    if not rows:
        return result
    result.update(
        {
            "fits_with_extreme_training_probabilities": sum(
                row["extreme_training_probability_count"] > 0 for row in rows
            ),
            "extreme_training_record_occurrences": sum(
                row["extreme_training_probability_count"] for row in rows
            ),
            "coefficient_exceedance_counts": {
                str(cut): sum(row["max_absolute_coefficient"] > cut for row in rows)
                for cut in COEFFICIENT_DESCRIPTIVE_CUTS
            },
            "all_saved_eligibility_checks_passed": all(
                row["saved_eligibility_passed"] for row in rows
            ),
            "largest_coefficient_fit": max(
                rows, key=lambda row: row["max_absolute_coefficient"]
            )["fit_identifier"],
        }
    )
    for name in (
        "max_absolute_coefficient",
        "absolute_intercept",
        "n_iter",
        "weighted_gradient_max_abs",
        "training_probability_min",
        "training_probability_max",
        "extreme_training_probability_count",
    ):
        result[name + "_quantiles"] = quantiles([row[name] for row in rows])
    return result


def summarize_groups(candidate_rows, unique_rows):
    result = {
        "candidate_occurrences": summarize(candidate_rows),
        "distinct_saved_fits": summarize(unique_rows),
    }
    modes = sorted({row["refit_mode"] for row in candidate_rows})
    modalities = sorted({row["modality"] for row in candidate_rows})
    result["by_mode_and_k"] = [
        {
            "refit_mode": mode,
            "requested_k": k,
            "candidate_occurrences": summarize(
                [
                    r
                    for r in candidate_rows
                    if r["refit_mode"] == mode and r["requested_k"] == k
                ]
            ),
            "distinct_saved_fits": summarize(
                [
                    r
                    for r in unique_rows
                    if r["refit_mode"] == mode and r["requested_k"] == k
                ]
            ),
        }
        for mode in modes
        for k in sorted(
            {r["requested_k"] for r in candidate_rows if r["refit_mode"] == mode}
        )
    ]
    result["by_modality"] = {
        name: {
            "candidate_occurrences": summarize(
                [r for r in candidate_rows if r["modality"] == name]
            ),
            "distinct_saved_fits": summarize(
                [r for r in unique_rows if r["modality"] == name]
            ),
        }
        for name in modalities
    }
    return result


def mark_complete_candidate_coverage(
    candidate_rows, unique_rows, status_counts, accepted_counts, expected_fits
):
    if any(count != expected_fits for count in status_counts.values()):
        raise ValueError("Candidate-fold status coverage is incomplete or duplicated")
    complete = {key for key, count in accepted_counts.items() if count == expected_fits}
    complete_fit_ids = set()
    for row in candidate_rows:
        available = (row["modality"], row["candidate_id"]) in complete
        row["candidate_complete_all_outer_splits"] = available
        if available:
            complete_fit_ids.add(row["fit_identifier"])
    for row in unique_rows:
        row["referenced_by_complete_candidate"] = (
            row["fit_identifier"] in complete_fit_ids
        )
    return complete


def audit(root):
    root = Path(root).resolve()
    utility = load_module("prediction_model", root / "code/prediction_model.py")
    engine = utility
    config = engine.selection_normalize_config(
        stability_read_json(root / "protocol.json")
    )
    datasets = utility.load_and_validate_data(config, root / "data")
    first = next(iter(datasets.values()))
    splits = utility.generate_outer_splits(
        first["y"], config, first["patient_ids"], root / "data"
    )
    expected = {
        (modality, index) for modality in datasets for index in range(len(splits))
    }
    completed = {}
    for path in (root / "results/checkpoints").glob("*/outer_*/manifest.json"):
        manifest = stability_read_json(path)
        identity = manifest["identity"]
        key = identity["modality"], int(identity["outer_split"])
        if key not in expected or key in completed:
            raise ValueError("Unexpected or duplicate checkpoint identity")
        if manifest["status"] == "complete":
            completed[key] = path.parent, manifest
    if set(completed) != expected:
        raise RuntimeError(
            f"Stability audit requires all {len(expected)} checkpoints; {len(expected - set(completed))} pending"
        )
    engine_hash, utility_hash = (
        stability_sha256(root / "code/prediction_model.py"),
        stability_sha256(root / "code/prediction_model.py"),
    )
    sources = {
        "protocol.json": stability_sha256(root / "protocol.json"),
        "code/prediction_model.py": utility_hash,
        "code/analyze_results.py": stability_sha256(Path(__file__)),
    }
    candidate_rows, unique_rows = [], []
    unavailable_reasons = Counter()
    candidate_status_counts, candidate_accepted_counts = Counter(), Counter()
    for (modality, index), (folder, manifest) in sorted(completed.items()):
        dataset = datasets[modality]
        train, test = splits[index]
        identity = manifest["identity"]
        expected_identity = {
            "engine_sha256": engine_hash,
            "utility_engine_sha256": utility_hash,
            "config_hash": utility.stable_hash(config),
            "input_hash": dataset["input_hash"],
            "split_hash": utility.stable_hash(
                {"train": list(map(int, train)), "test": list(map(int, test))}
            ),
        }
        if any(identity[key] != value for key, value in expected_identity.items()):
            raise ValueError(
                "Checkpoint belongs to different code, configuration, inputs or split"
            )
        for name in ("candidates.json", "models.joblib"):
            path = folder / name
            digest = stability_sha256(path)
            if digest != manifest["output_hashes"][name]:
                raise ValueError("Model or candidate metadata integrity failure")
            sources[path.relative_to(root).as_posix()] = digest
        records = [
            r
            for r in stability_read_json(folder / "candidates.json")
            if r["refit_mode"].startswith("unpenalized_")
        ]
        candidate_status_counts.update((modality, r["candidate_id"]) for r in records)
        candidate_accepted_counts.update(
            (modality, r["candidate_id"]) for r in records if r["status"] == "complete"
        )
        unavailable_reasons.update(
            r["reason"] for r in records if r["status"] != "complete"
        )
        bundle = joblib.load(folder / "models.joblib")
        processor = bundle["preprocessors"]["logistic"]
        values = processor.transform(dataset["X"].iloc[train])
        y = dataset["y"][train]
        cache = {}
        for record in records:
            if record["status"] != "complete":
                continue
            if record["training_ids"] != dataset["patient_ids"][train].tolist():
                raise ValueError(
                    "Candidate training membership differs from declared partition"
                )
            artifact = bundle["models"][record["candidate_id"]]
            model, indices = (
                artifact["model"],
                np.asarray(artifact["selected_indices"], int),
            )
            if [processor.feature_names[i] for i in indices] != record[
                "selected_features"
            ] or len(indices) != record["requested_k"]:
                raise ValueError(
                    "Saved model design differs from declared fixed prefix"
                )
            key = id(model), tuple(map(int, indices)), record["refit_mode"]
            base_record = {
                "modality": modality,
                "outer_split": index,
                "repeat": record["repeat"],
                "fold": record["fold"],
                "refit_mode": record["refit_mode"],
                "requested_k": record["requested_k"],
            }
            if key not in cache:
                diagnostic = model_diagnostics(
                    model,
                    values[:, indices],
                    y,
                    record["refit_mode"],
                    record["eligibility"],
                )
                cache[key] = {
                    "fit_identifier": f"{modality}/outer_{index:03d}/fit_{len(cache):04d}",
                    **base_record,
                    **diagnostic,
                }
                unique_rows.append(cache[key])
            else:
                # Reused fitted objects must still have candidate-consistent diagnostics.
                for field in (
                    "weighted_gradient_max_abs",
                    "n_iter",
                    "max_absolute_coefficient",
                ):
                    if not np.isclose(
                        cache[key][field],
                        record["eligibility"][field],
                        rtol=1e-9,
                        atol=1e-12,
                    ):
                        raise ValueError(
                            "Cached estimator has inconsistent candidate diagnostics"
                        )
            candidate_rows.append(
                {
                    "candidate_id": record["candidate_id"],
                    "selector_id": record["selector_id"],
                    **cache[key],
                }
            )
    complete_candidates = mark_complete_candidate_coverage(
        candidate_rows,
        unique_rows,
        candidate_status_counts,
        candidate_accepted_counts,
        len(splits),
    )
    reportable_rows = [
        r for r in candidate_rows if r["candidate_complete_all_outer_splits"]
    ]
    reportable_unique_rows = [
        r for r in unique_rows if r["referenced_by_complete_candidate"]
    ]
    summary = {
        "status": "complete_descriptive_audit",
        "completed_checkpoints": len(completed),
        "eligibility_changed": False,
        "models_refitted": 0,
        "training_probability_extremity_threshold": PROBABILITY_EXTREMITY,
        "descriptive_coefficient_cuts": list(COEFFICIENT_DESCRIPTIVE_CUTS),
        "coefficient_scale": "Log-odds coefficient per one outer-training standard deviation of each selected predictor; absolute intercept is reported separately.",
        "interpretation": "Finite-MLE eligibility and numerical convergence do not guarantee statistical stability or prevent overfitting. Large coefficients or extreme training probabilities do not by themselves prove separation. These descriptions do not estimate coefficient uncertainty or establish out-of-sample overfitting. Thresholds here are descriptive and do not alter eligibility. Counts concern overlapping fit/training-record occurrences, not independent patients. Candidate summaries count cached fits repeatedly; distinct-fit summaries deduplicate saved estimator objects within a checkpoint. Overall accepted-fold summaries include candidates unavailable in another fold; the complete_candidates_only section restricts to candidates eligible across every declared outer split and thus eligible for cohort performance reporting.",
        "planned_unpenalized_global_candidates": len(candidate_status_counts),
        "complete_unpenalized_global_candidates": len(complete_candidates),
        "unavailable_unpenalized_candidate_fold_reasons": dict(unavailable_reasons),
        **summarize_groups(candidate_rows, unique_rows),
        "complete_candidates_only": summarize_groups(
            reportable_rows, reportable_unique_rows
        ),
        "largest_coefficient_distinct_fits": sorted(
            unique_rows, key=lambda r: -r["max_absolute_coefficient"]
        )[:20],
        "largest_coefficient_fits_in_complete_candidates": sorted(
            reportable_unique_rows, key=lambda r: -r["max_absolute_coefficient"]
        )[:20],
        "source_hashes": sources,
    }
    return summary, pd.DataFrame(candidate_rows)


def stability_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    args = parser.parse_args(argv)
    summary, rows = audit(args.revision)
    folder = args.revision.resolve() / "audit"
    folder.mkdir(exist_ok=True)
    csv_path = folder / "fixed_k_stability.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    rows.to_csv(temporary, index=False)
    temporary.replace(csv_path)
    summary.update(
        candidate_diagnostics_csv="audit/fixed_k_stability.csv",
        candidate_diagnostics_csv_sha256=stability_sha256(csv_path),
    )
    json_path = folder / "fixed_k_stability.json"
    temporary = json_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(json_path)
    print(
        json.dumps(
            {
                "audit": str(json_path),
                "candidate_occurrences": len(rows),
                "distinct_saved_fits": summary["distinct_saved_fits"][
                    "fit_occurrences"
                ],
                "models_refitted": 0,
            },
            indent=2,
        )
    )
    return 0


# Imputation

# Agreement


agreement_ROLES = ("combined_lr", "clinical_lr", "combined_xgb", "clinical_xgb")
agreement_SCENARIOS = tuple(f"imputation_{i}" for i in range(1, 6))


def comparison_tables(selections, folds=5):
    """Summarize ordered lists keyed by (role, imputation, outer split)."""
    comparisons, frequencies, changes, replacements = [], [], [], []
    for target in agreement_ROLES:
        indices = sorted(
            index
            for role, scenario, index in selections
            if role == target and scenario == "imputation_1"
        )
        if not indices:
            raise ValueError(f"No primary fits for {target}")
        all_features = set()
        for scenario in agreement_SCENARIOS:
            current = sorted(
                index
                for role, name, index in selections
                if role == target and name == scenario
            )
            if current != indices:
                raise ValueError(
                    "Alternative-imputation fits do not cover every primary split"
                )
            for index in indices:
                selected = selections[target, scenario, index]
                original = selections[target, "imputation_1", index]
                if (
                    not selected
                    or len(set(selected)) != len(selected)
                    or len(selected) != len(original)
                ):
                    raise ValueError(
                        "Selected-feature lists must be unique and retain the fixed k"
                    )
                all_features.update(selected)
                if scenario == "imputation_1":
                    continue
                removed, added = (
                    set(original) - set(selected),
                    set(selected) - set(original),
                )
                category = (
                    "identical"
                    if original == selected
                    else "reordered_only"
                    if not removed
                    else "one_feature_replaced"
                    if len(removed) == 1
                    else "multiple_features_replaced"
                )
                identity = dict(target_id=target, scenario=scenario, outer_split=index)
                comparisons.append(
                    dict(
                        **identity,
                        repeat_one_based=index // folds + 1,
                        fold_one_based=index % folds + 1,
                        category=category,
                        shared_count=len(set(original) & set(selected)),
                        original_selected_features=json.dumps(original),
                        selected_features=json.dumps(selected),
                    )
                )
                for feature in sorted(set(original) | set(selected)):
                    before = (
                        original.index(feature) + 1 if feature in original else np.nan
                    )
                    after = (
                        selected.index(feature) + 1 if feature in selected else np.nan
                    )
                    changes.append(
                        dict(
                            **identity,
                            feature=feature,
                            primary_rank_within_selected=before,
                            alternative_rank_within_selected=after,
                            rank_change=after - before,
                        )
                    )
                if removed:
                    replacements.append(
                        dict(
                            **identity,
                            removed_features=json.dumps(sorted(removed)),
                            added_features=json.dumps(sorted(added)),
                        )
                    )
        for scenario in agreement_SCENARIOS:
            for feature in sorted(all_features):
                ranks = [
                    selections[target, scenario, index].index(feature) + 1
                    for index in indices
                    if feature in selections[target, scenario, index]
                ]
                frequencies.append(
                    dict(
                        target_id=target,
                        scenario=scenario,
                        feature=feature,
                        selected_in_fits=len(ranks),
                        total_fits=len(indices),
                        selected_fraction=len(ranks) / len(indices),
                        ranked_first_in_fits=ranks.count(1),
                        mean_rank_when_selected=np.mean(ranks) if ranks else np.nan,
                        min_rank_when_selected=min(ranks) if ranks else np.nan,
                        max_rank_when_selected=max(ranks) if ranks else np.nan,
                    )
                )
    comparisons = pd.DataFrame(comparisons)
    grouped = comparisons.groupby(["target_id", "scenario"])
    by_imputation = grouped.category.value_counts().unstack(fill_value=0)
    for category in ("identical", "reordered_only", "one_feature_replaced"):
        if category not in by_imputation:
            by_imputation[category] = 0
    by_imputation["fits"] = grouped.size()
    by_imputation["mean_retained_features"] = grouped.shared_count.mean()
    summary = (
        comparisons.groupby("target_id").category.value_counts().unstack(fill_value=0)
    )
    summary["fits"] = comparisons.groupby("target_id").size()
    return {
        "fit_comparisons": comparisons,
        "feature_frequencies": pd.DataFrame(frequencies),
        "by_imputation": by_imputation.reset_index(),
        "model_summary": summary.reset_index(),
        "feature_rank_changes": pd.DataFrame(changes),
        "feature_replacements": pd.DataFrame(replacements),
    }


def build(root):
    root = Path(root).resolve()
    hashes = {}

    def read(path):
        hashes[path.relative_to(root).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        return json.loads(path.read_text())

    plan = read(root / "audit/missing_data_sensitivity_plan.json")
    targets = {row["target_id"]: row for row in plan["targets"]}
    selections = {}
    for role in agreement_ROLES:
        target = targets[role]
        for index in range(25):
            rows = read(
                root
                / "results/checkpoints"
                / target["modality"]
                / f"outer_{index:03d}/candidates.json"
            )
            candidates = [
                row for row in rows if row["candidate_id"] == target["candidate_id"]
            ]
            if len(candidates) != 1 or candidates[0]["status"] != "complete":
                raise ValueError("A primary fit is missing, duplicated or unavailable")
            selections[role, "imputation_1", index] = candidates[0]["selected_features"]
            for scenario in agreement_SCENARIOS[1:]:
                row = read(
                    root
                    / "sensitivity/missing_data/checkpoints"
                    / scenario
                    / role
                    / f"outer_{index:03d}/fit.json"
                )
                if (
                    row["status"] != "complete"
                    or row["candidate_id"] != target["candidate_id"]
                ):
                    raise ValueError(
                        "A sensitivity fit is unavailable or its primary procedure changed"
                    )
                selections[role, scenario, index] = row["selected_features"]
    tables = comparison_tables(selections)
    output = root / "audit/imputation_feature_ranking_breakdown"
    output.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(
        output / "imputation_feature_ranking_breakdown.xlsx", engine="openpyxl"
    ) as book:
        for name, frame in tables.items():
            frame.to_csv(output / f"{name}.csv", index=False)
            frame.to_excel(book, sheet_name=name[:31], index=False)
    (output / "source_manifest.json").write_text(
        json.dumps(
            dict(
                source_sha256=hashes,
                scope="Descriptive matched-fit feature membership/order; no refitting or model selection",
                comparisons=len(tables["fit_comparisons"]),
            ),
            indent=2,
        )
        + "\n"
    )
    return output


def agreement_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    print(build(parser.parse_args().revision))


# Sensitivity


sensitivity_ROOT = Path(__file__).resolve().parents[1]
sensitivity_OUT = sensitivity_ROOT / "publication/imputation_sensitivity_figures"
sensitivity_AUDIT = sensitivity_ROOT / "audit/imputation_feature_ranking_breakdown"
IMPUTATION_COLORS = {
    "identical": "#22577A",
    "reordered_only": "#9DC9DF",
    "one_feature_replaced": "#D68B35",
}
sensitivity_ROLES = ["combined_lr", "clinical_lr", "combined_xgb", "clinical_xgb"]
IMPUTATION_LABELS = {
    "combined_lr": "Logistic regression\nT2w + DWI/ADC + clinical; 6 features",
    "clinical_lr": "Logistic regression\nClinical only; 2 features",
    "combined_xgb": "XGBoost\nT2w + DWI/ADC + DCE + clinical; 4 features",
    "clinical_xgb": "XGBoost\nClinical only; 2 features",
}


def imputation_save(fig, name):
    for ext in ("pdf", "svg", "png", "tiff"):
        kwargs = {"dpi": 600}
        if ext == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(sensitivity_OUT / f"{name}.{ext}", **kwargs)
    fig.savefig(sensitivity_OUT / f"{name}_preview.png", dpi=150)
    plt.close(fig)


def verify_sources():
    fits = pd.read_csv(sensitivity_AUDIT / "fit_comparisons.csv")
    assert len(fits) == 400
    assert set(fits.scenario) == {f"imputation_{i}" for i in range(2, 6)}
    assert set(fits.target_id) == set(sensitivity_ROLES)
    for row in fits.itertuples():
        old, new = (
            json.loads(row.original_selected_features),
            json.loads(row.selected_features),
        )
        expected = (
            "identical"
            if old == new
            else "reordered_only"
            if set(old) == set(new)
            else "one_feature_replaced"
        )
        assert row.category == expected
        assert len(old) == len(new)
        assert len(set(old) - set(new)) in (0, 1)
        assert row.shared_count == len(set(old) & set(new))
    summary = (
        fits.groupby(["target_id", "category"])
        .size()
        .unstack(fill_value=0)
        .reindex(sensitivity_ROLES)
    )
    expected = {
        "combined_lr": (43, 41, 16),
        "clinical_lr": (85, 14, 1),
        "combined_xgb": (62, 23, 15),
        "clinical_xgb": (93, 6, 1),
    }
    for role, counts in expected.items():
        assert (
            tuple(
                summary.loc[
                    role, ["identical", "reordered_only", "one_feature_replaced"]
                ]
            )
            == counts
        )
    performance = pd.read_csv(
        sensitivity_ROOT / "publication/tables/missing_data_sensitivity.csv"
    )
    performance = performance[
        performance.target_id.isin(sensitivity_ROLES)
        & performance.scenario.str.fullmatch("imputation_[1-5]")
    ].copy()
    assert len(performance) == 20 and performance.status.eq("complete").all()
    assert performance.n.eq(100).all()
    return fits, summary, performance


def figure1(summary, performance):
    fig = plt.figure(figsize=(7.35, 6.35))
    ax = fig.add_axes([0.405, 0.565, 0.43, 0.285])
    y = np.arange(4)
    start = np.zeros(4)
    for category in ("identical", "reordered_only", "one_feature_replaced"):
        vals = summary[category].to_numpy()
        ax.barh(
            y,
            vals,
            left=start,
            height=0.61,
            color=IMPUTATION_COLORS[category],
            edgecolor="white",
            linewidth=0.5,
        )
        for i, (left, value) in enumerate(zip(start, vals)):
            if value >= 6:
                ax.text(
                    left + value / 2,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color="white" if category == "identical" else "#182630",
                )
            else:
                ax.annotate(
                    str(value),
                    (left + value / 2, i),
                    xytext=(102.5, i),
                    ha="left",
                    va="center",
                    fontsize=8,
                    color="#925311",
                    annotation_clip=False,
                )
        start += vals
    ax.set(
        yticks=y,
        yticklabels=[IMPUTATION_LABELS[r] for r in sensitivity_ROLES],
        xlim=(0, 100),
        ylim=(3.55, -0.55),
    )
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Matched fits (%)", labelpad=5)
    ax.tick_params(axis="y", length=0, pad=9)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E8EBED", linewidth=0.5)
    for i, role in enumerate(sensitivity_ROLES):
        retain = int(
            summary.loc[role, "identical"] + summary.loc[role, "reordered_only"]
        )
        ax.text(
            1.18,
            i,
            f"{retain}%",
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.text(
        1.18,
        1.05,
        "Same feature\nset retained",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.text(0.035, 0.967, "A", fontsize=12, fontweight="bold")
    fig.text(
        0.075, 0.968, "Agreement in selected features", fontsize=10, fontweight="bold"
    )
    fig.legend(
        handles=[
            Patch(facecolor=IMPUTATION_COLORS["identical"], label="Same set and order"),
            Patch(
                facecolor=IMPUTATION_COLORS["reordered_only"],
                label="Same set, reordered",
            ),
            Patch(
                facecolor=IMPUTATION_COLORS["one_feature_replaced"],
                label="One feature replaced",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.075, 0.94),
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    fig.text(
        0.405,
        0.489,
        "25 corresponding fits × 4 alternative imputed datasets",
        fontsize=7.7,
        color="#4D555B",
    )

    bx = fig.add_axes([0.405, 0.105, 0.43, 0.26])
    for i, role in enumerate(sensitivity_ROLES):
        part = performance[performance.target_id == role].set_index("scenario")
        low, high = part.roc_auc.min(), part.roc_auc.max()
        bx.plot([low, high], [i, i], color="#ADB4B9", linewidth=1.5, zorder=1)
        for imputation, offset in zip(range(2, 6), [-0.15, -0.05, 0.05, 0.15]):
            bx.scatter(
                part.loc[f"imputation_{imputation}", "roc_auc"],
                i + offset,
                s=24,
                color=IMPUTATION_COLORS["identical"],
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
        bx.scatter(
            part.loc["imputation_1", "roc_auc"],
            i,
            marker="D",
            s=29,
            color="#20262B",
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
        bx.text(
            1.18,
            i,
            f"{low:.3f}–{high:.3f}",
            transform=bx.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=8,
        )
    bx.set(
        yticks=y,
        yticklabels=[IMPUTATION_LABELS[r] for r in sensitivity_ROLES],
        xlim=(0.70, 0.82),
        ylim=(3.55, -0.55),
    )
    bx.set_xticks(np.arange(0.70, 0.821, 0.03))
    bx.set_xlabel("AUC", labelpad=4)
    bx.tick_params(axis="y", length=0, pad=9)
    for spine in ("top", "right", "left"):
        bx.spines[spine].set_visible(False)
    bx.grid(axis="x", color="#E8EBED", linewidth=0.5)
    bx.set_axisbelow(True)
    bx.text(
        1.18, 1.055, "Observed range", transform=bx.transAxes, ha="center", fontsize=8
    )
    fig.text(0.035, 0.447, "B", fontsize=12, fontweight="bold")
    fig.text(
        0.075,
        0.448,
        "Discrimination across five imputed datasets",
        fontsize=10,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="D",
                linestyle="none",
                color="#20262B",
                markersize=5,
                label="Primary dataset 1",
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                color=IMPUTATION_COLORS["identical"],
                markersize=5,
                label="Alternative datasets 2–5",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.075, 0.427),
        frameon=False,
        ncol=2,
        fontsize=8,
        handlelength=1,
        columnspacing=1.5,
    )
    fig.text(
        0.405,
        0.025,
        "Lines show observed minima–maxima, not confidence intervals.",
        fontsize=7.7,
        color="#4D555B",
    )
    imputation_save(fig, "figure1_selection_and_auc")


def label_feature(feature):
    if "_bottleneck_" in feature:
        pool, ch = feature.split("_bottleneck_")[1].split("_channel_")
        return {"max": "Max", "avg": "Mean", "std": "SD"}[pool] + f" ch. {ch}"
    return {"PSA_Total": "Total PSA", "PSA_Density": "PSA density", "Age": "Age"}.get(
        feature, feature
    )


def example_panel(ax, before, after, panel_letter, title, detail):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.01, 0.98, panel_letter, fontsize=12, fontweight="bold", va="top")
    ax.text(0.075, 0.98, title, fontsize=9, fontweight="bold", va="top")
    ax.text(0.50, 0.89, detail, fontsize=8, color="#4D555B", ha="center")
    ax.text(
        0.22, 0.80, "Primary dataset 1", fontsize=8.5, ha="center", fontweight="bold"
    )
    ax.text(
        0.78, 0.80, "Imputed dataset 2", fontsize=8.5, ha="center", fontweight="bold"
    )
    yy = np.linspace(0.70, 0.15, 6)
    removed, added = set(before) - set(after), set(after) - set(before)
    for feature in set(before) & set(after):
        y1, y2 = yy[before.index(feature)], yy[after.index(feature)]
        ax.plot(
            [0.425, 0.575],
            [y1, y2],
            color=IMPUTATION_COLORS["identical"],
            linewidth=1.1,
            alpha=0.8,
            zorder=1,
        )
    if removed:
        old, new = next(iter(removed)), next(iter(added))
        ax.annotate(
            "",
            xy=(0.575, yy[after.index(new)]),
            xytext=(0.425, yy[before.index(old)]),
            arrowprops={
                "arrowstyle": "->",
                "color": IMPUTATION_COLORS["one_feature_replaced"],
                "linestyle": "--",
                "lw": 1.3,
            },
            zorder=1,
        )
    for values, x in ((before, 0.015), (after, 0.575)):
        for rank, (feature, y) in enumerate(zip(values, yy), 1):
            changed = feature in removed or feature in added
            patch = FancyBboxPatch(
                (x, y - 0.036),
                0.41,
                0.072,
                boxstyle="round,pad=0.004,rounding_size=0.008",
                facecolor="#FBEAD4" if changed else "#EEF4F7",
                edgecolor=IMPUTATION_COLORS["one_feature_replaced"]
                if changed
                else "#B7CEDC",
                linewidth=0.65,
                zorder=2,
            )
            ax.add_patch(patch)
            ax.text(
                x + 0.025,
                y,
                str(rank),
                fontsize=8,
                va="center",
                color="#526773",
                zorder=3,
            )
            ax.text(
                x + 0.075,
                y,
                label_feature(feature),
                fontsize=8.5,
                va="center",
                zorder=3,
            )
    annotation = (
        "All six features retained" if not removed else "Five of six features retained"
    )
    ax.text(
        0.5,
        0.035,
        annotation,
        fontsize=9,
        fontweight="bold",
        ha="center",
        color=IMPUTATION_COLORS["identical"],
    )


def figure3(fits):
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 4.1), gridspec_kw={"wspace": 0.11})
    fig.subplots_adjust(left=0.025, right=0.975, top=0.82, bottom=0.065)
    fig.text(
        0.035,
        0.965,
        "Ranking changes and feature replacements",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.905,
        "Six-feature logistic regression: T2w + DWI/ADC deep features + clinical variables",
        fontsize=8.5,
    )
    for ax, outer, letter, title in zip(
        axes, [0, 3], ["A", "B"], ["Same features, reordered", "One feature replaced"]
    ):
        row = fits[
            (fits.target_id == "combined_lr")
            & (fits.scenario == "imputation_2")
            & (fits.outer_split == outer)
        ].iloc[0]
        before, after = (
            json.loads(row.original_selected_features),
            json.loads(row.selected_features),
        )
        example_panel(
            ax,
            before,
            after,
            letter,
            title,
            f"Actual fit: repetition 1, fold {outer + 1}",
        )
    imputation_save(fig, "figure3_rank_change_examples")


def sensitivity_main():
    global sensitivity_ROOT, sensitivity_OUT, sensitivity_AUDIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, default=sensitivity_ROOT)
    sensitivity_ROOT = parser.parse_args().revision.resolve()
    sensitivity_OUT = sensitivity_ROOT / "publication/imputation_sensitivity_figures"
    sensitivity_AUDIT = sensitivity_ROOT / "audit/imputation_feature_ranking_breakdown"

    sensitivity_OUT.mkdir(parents=True, exist_ok=True)
    fits, summary, performance = verify_sources()
    summary.to_csv(sensitivity_OUT / "source_selection_summary.csv")
    performance[["target_id", "scenario", "roc_auc"]].to_csv(
        sensitivity_OUT / "source_auc_values.csv", index=False
    )
    example = fits[
        (fits.target_id == "combined_lr")
        & (fits.scenario == "imputation_2")
        & fits.outer_split.isin([0, 3])
    ]
    example.to_csv(sensitivity_OUT / "source_rank_examples.csv", index=False)
    figure1(summary, performance)
    figure3(fits)
    sources = [
        sensitivity_AUDIT / "fit_comparisons.csv",
        sensitivity_ROOT / "publication/tables/missing_data_sensitivity.csv",
    ]
    verification = {
        "status": "passed",
        "scope": "original imputations 1–5 only",
        "matched_fit_comparisons": 400,
        "auc_values": 20,
        "all_membership_changes_replace_one_feature": True,
        "source_sha256": {
            str(p.relative_to(sensitivity_ROOT)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in sources
        },
    }
    (sensitivity_OUT / "figure1_and_3_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )
    print(json.dumps(verification, indent=2))


# Frequency


frequency_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    frequency_ROOT
    / "audit/imputation_feature_ranking_breakdown/feature_frequencies.csv"
)
OUTPUT = frequency_ROOT / "publication/imputation_sensitivity_figures"
frequency_SCENARIOS = [f"imputation_{i}" for i in range(1, 6)]
CLINICAL_LABELS = {
    "Age": "Age",
    "PSA_Density": "PSA density",
    "PSA_Total": "Serum total PSA",
    "Height_(cm)": "Height",
    "Weight_(kg)": "Weight",
    "Weight_(Kg)": "Weight",
    "Prostate_Volume": "Prostate volume",
}


def readable_label(feature: str) -> str:
    if feature in CLINICAL_LABELS:
        return CLINICAL_LABELS[feature]
    match = re.search(r"_bottleneck_(avg|mean|max|std|sd)_channel_(\d+)$", feature)
    if match is None:
        raise ValueError(f"Unrecognized feature name: {feature}")
    statistic = {
        "avg": "Mean",
        "mean": "Mean",
        "max": "Maximum",
        "std": "SD",
        "sd": "SD",
    }[match.group(1)]
    return f"{statistic} channel {int(match.group(2)):03d}"


def matrix_for_target(rows: list[dict[str, str]], target: str, k: int):
    subset = [row for row in rows if row["target_id"] == target]
    assert {row["scenario"] for row in subset} == set(frequency_SCENARIOS)
    counts = {}
    for row in subset:
        key = (row["feature"], row["scenario"])
        assert key not in counts, f"Duplicate table key: {key}"
        assert int(row["total_fits"]) == 25
        count = int(row["selected_in_fits"])
        assert 0 <= count <= 25
        counts[key] = count
    features = sorted({row["feature"] for row in subset})
    assert all(
        (feature, scenario) in counts
        for feature in features
        for scenario in frequency_SCENARIOS
    )
    features = [
        feature
        for feature in features
        if any(counts[feature, scenario] > 0 for scenario in frequency_SCENARIOS)
    ]
    features.sort(
        key=lambda feature: (
            "_bottleneck_" in feature,
            -counts[feature, "imputation_1"],
            readable_label(feature),
        )
    )
    values = np.array(
        [
            [counts[feature, scenario] for scenario in frequency_SCENARIOS]
            for feature in features
        ],
        dtype=int,
    )
    assert np.all(values.sum(axis=0) == 25 * k), (
        "Counts do not sum to fixed-k selections."
    )
    return features, values


def frequency_main():
    global frequency_ROOT, SOURCE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, default=frequency_ROOT)
    frequency_ROOT = parser.parse_args().revision.resolve()
    SOURCE = (
        frequency_ROOT
        / "audit/imputation_feature_ranking_breakdown/feature_frequencies.csv"
    )
    OUTPUT = frequency_ROOT / "publication/imputation_sensitivity_figures"

    with SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["scenario"] for row in rows} == set(frequency_SCENARIOS)
    panels = [
        (
            "A",
            "combined_lr",
            6,
            "Logistic regression, k = 6",
            "T2w + DWI/ADC + clinical",
        ),
        ("B", "combined_xgb", 4, "XGBoost, k = 4", "T2w + DWI/ADC + DCE + clinical"),
    ]
    prepared = [
        (panel, *matrix_for_target(rows, panel[1], panel[2])) for panel in panels
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    cmap = LinearSegmentedColormap.from_list(
        "selection_blue", ["#F5F9FC", "#9DC9DF", "#22577A"]
    )
    norm = Normalize(0, 25)
    figure = plt.figure(figsize=(185 / 25.4, 172 / 25.4))
    top = 0.87
    full_height = 0.61
    max_rows = max(len(features) for _, features, _ in prepared)
    for index, (panel, features, values) in enumerate(prepared):
        letter, target, k, model_title, modality_title = panel
        left = 0.205 + 0.5 * index
        height = full_height * len(features) / max_rows
        ax = figure.add_axes([left, top - height, 0.265, height])
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(5), ["Primary", "2", "3", "4", "5"])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_yticks(
            range(len(features)), [readable_label(feature) for feature in features]
        )
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(features), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.55)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        n_clinical = sum("_bottleneck_" not in feature for feature in features)
        ax.axhline(n_clinical - 0.5, color="#22577A", linewidth=0.8)
        for row_idx in range(values.shape[0]):
            for col_idx in range(values.shape[1]):
                count = values[row_idx, col_idx]
                ax.text(
                    col_idx,
                    row_idx,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color="white" if count >= 17 else "#152B3B",
                )
        title_left = 0.02 + 0.5 * index
        figure.text(
            title_left,
            0.962,
            letter,
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="top",
        )
        figure.text(
            title_left + 0.035,
            0.962,
            model_title,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="top",
        )
        figure.text(
            title_left + 0.035, 0.936, modality_title, fontsize=8.5, ha="left", va="top"
        )
        figure.text(
            left + 0.265 / 2,
            0.901,
            "Imputed dataset",
            fontsize=8.3,
            ha="center",
            va="center",
        )
        print(
            f"{letter}: {target}; {len(features)} features; column totals {values.sum(axis=0).tolist()}; first three rows {features[:3]}"
        )
    cax = figure.add_axes([0.295, 0.16, 0.41, 0.019])
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 5, 10, 15, 20, 25],
    )
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor("#AAB7C0")
    colorbar.ax.tick_params(length=2.5, width=0.5, labelsize=8.3)
    colorbar.set_label(
        "Outer training fits selecting the feature (out of 25)",
        fontsize=8.5,
        labelpad=5,
    )
    figure.text(
        0.02,
        0.075,
        "Rows: clinical features first, then deep MRI features; each group ordered by primary-dataset selection frequency.",
        fontsize=8,
        ha="left",
        va="center",
    )
    figure.text(
        0.02,
        0.05,
        "This descriptive ordering does not represent feature-importance ranks. Primary = imputed dataset 1.",
        fontsize=8,
        ha="left",
        va="center",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "figure2_feature_frequency"
    for extension in ["png", "pdf", "svg", "tiff"]:
        options = {"dpi": 600}
        if extension == "tiff":
            options["pil_kwargs"] = {"compression": "tiff_lzw"}
        figure.savefig(stem.with_suffix(f".{extension}"), **options)
    figure.savefig(OUTPUT / "figure2_feature_frequency_preview.png", dpi=150)
    plt.close(figure)
    print(f"Wrote {stem}.[png,pdf,svg,tiff] and 150-dpi preview. Canvas: 185 x 172 mm.")


# Packaging


packaging_ROOT = Path(__file__).resolve().parents[1]
packaging_OUT = packaging_ROOT / "publication/imputation_sensitivity_figures"
packaging_AUDIT = packaging_ROOT / "audit/imputation_feature_ranking_breakdown"
STEMS = [
    "figure1_selection_and_auc",
    "figure2_feature_frequency",
    "figure3_rank_change_examples",
]
SUMMARY = (
    "Results were broadly consistent across the five imputed datasets. Relative to the primary analysis, "
    "the same feature sets were retained in 84% of matched fits for combined logistic regression, 85% for "
    "combined XGBoost, and 99% for both clinical-only models. Every change in feature membership involved "
    "replacement of a single feature. Although feature order changed more frequently, combined-model AUCs "
    "varied only from 0.770 to 0.795 for logistic regression and from 0.729 to 0.747 for XGBoost. "
    "These analyses did not alter the conclusion that the incremental value of deep MRI features beyond "
    "clinical variables alone remained unconfirmed."
)
CAPTIONS = [
    (
        "Figure 1. Feature-selection agreement and discrimination across imputed datasets.",
        "The highest-AUC combined and clinical-only models identified within each algorithm in the primary "
        "analysis were evaluated across the five original imputed datasets, with their configurations held fixed "
        "and feature selection and fitting repeated. The combined models were six-feature logistic regression "
        "using T2-weighted and DWI/ADC deep features plus clinical variables, and four-feature XGBoost using "
        "T2-weighted, DWI/ADC, and DCE deep features plus clinical variables. Both clinical-only models used "
        "two features. (A) Each of 25 outer fits in datasets 2–5 was compared with the corresponding fit in "
        "primary dataset 1, yielding 100 paired comparisons per model. Categories distinguish an identical "
        "ordered feature list, the same feature set with a different order, and replacement of one feature, "
        "which may also involve reordering. The right-hand column combines the first two categories. "
        "(B) Points show AUCs calculated from each patient's mean held-out probability over five repetitions; "
        "diamonds indicate the primary dataset. Vertical offsets separate alternative-dataset points for "
        "visibility. Lines and displayed ranges indicate observed minima and maxima across five datasets, "
        "not confidence intervals. Repeated cross-validation fits overlap; agreement percentages are descriptive.",
    ),
    (
        "Figure 2. Feature-selection frequencies across five imputed datasets.",
        "(A) Six-feature logistic regression using T2-weighted and DWI/ADC deep features plus clinical variables. "
        "(B) Four-feature XGBoost using T2-weighted, DWI/ADC, and DCE deep features plus clinical variables. "
        "Cells show the number of outer training fits selecting each feature, out of 25; both panels use the "
        "same 0–25 scale. All features selected in at least one fit in any imputed dataset are shown. Clinical "
        "features precede deep MRI features, with each group ordered by decreasing selection frequency in the "
        "primary dataset; ties are ordered alphabetically by display label. This descriptive ordering does not "
        "represent feature-importance ranks. Primary denotes imputed dataset 1; columns 2–5 denote alternative "
        "imputed datasets. Deep-feature labels identify the summary statistic and bottleneck channel. Channels "
        "belong to the joint multisequence representation within each panel and are not directly comparable "
        "between the two MRI configurations.",
    ),
    (
        "Figure 3. Actual examples of reordering and feature replacement.",
        "The two panels show paired fits of the six-feature logistic regression model combining T2-weighted "
        "and DWI/ADC deep features with clinical variables. (A) In repetition 1, fold 1, imputed dataset 2 "
        "retained all six features from primary dataset 1 but moved maximum channel 065 from rank 5 to rank 3; "
        "maximum channels 033 and 207 moved down one position. (B) In repetition 1, fold 4, imputed dataset 2 "
        "replaced maximum channel 158 with maximum channel 207 and retained the other five features. Blue "
        "lines connect the same feature across datasets. The dashed orange arrow marks replacement rather "
        "than identity. Numbers indicate positions in the selected top-six list, determined by mean absolute "
        "standardized coefficients from the penalized inner selector fits. The final six-feature classifier was "
        "unpenalized. Examples illustrate observed changes and are not estimates of their prevalence. "
        "Max, maximum; ch., bottleneck channel.",
    ),
]


def packaging_main():
    global packaging_ROOT, packaging_OUT, packaging_AUDIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, default=packaging_ROOT)
    packaging_ROOT = parser.parse_args().revision.resolve()
    packaging_OUT = packaging_ROOT / "publication/imputation_sensitivity_figures"
    packaging_AUDIT = packaging_ROOT / "audit/imputation_feature_ranking_breakdown"

    (packaging_OUT / "publication_summary.txt").write_text(
        SUMMARY + "\n", encoding="utf-8"
    )
    (packaging_OUT / "figure_captions.txt").write_text(
        "\n\n".join(a + "\n" + b for a, b in CAPTIONS) + "\n", encoding="utf-8"
    )
    doc = Document()
    doc.sections[0].top_margin = Inches(0.7)
    doc.sections[0].bottom_margin = Inches(0.7)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(10)
    doc.add_heading("Imputation sensitivity: results and figure captions", 0)
    doc.add_heading("Results paragraph", 1)
    doc.add_paragraph(SUMMARY)
    for title, caption in CAPTIONS:
        doc.add_heading(title, 1)
        doc.add_paragraph(caption)
    doc.save(packaging_OUT / "publication_text_and_captions.docx")

    merged = fitz.open()
    validation = {
        "status": "passed",
        "scope": "original imputed datasets only",
        "figures": [],
    }
    for stem in STEMS:
        item = {"name": stem}
        with fitz.open(packaging_OUT / f"{stem}.pdf") as source:
            assert len(source) == 1
            page = source[0]
            spans = [
                span
                for block in page.get_text("dict")["blocks"]
                if "lines" in block
                for line in block["lines"]
                for span in line["spans"]
            ]
            clipped = []
            for span in spans:
                box = fitz.Rect(span["bbox"])
                if (
                    box.x0 < -0.8
                    or box.y0 < -0.8
                    or box.x1 > page.rect.width + 0.8
                    or box.y1 > page.rect.height + 0.8
                ):
                    clipped.append(span["text"])
            assert not clipped, (stem, clipped)
            assert spans
            item["pdf_size_points"] = [page.rect.width, page.rect.height]
            item["text_spans_inside_page"] = True
            item["pdf_fonts"] = [list(f[:5]) for f in page.get_fonts()]
            merged.insert_pdf(source)
        for ext in ("png", "tiff"):
            with Image.open(packaging_OUT / f"{stem}.{ext}") as im:
                dpi = im.info.get("dpi", (0, 0))
                assert all(abs(float(value) - 600) < 1 for value in dpi)
                item[ext] = {
                    "size_pixels": list(im.size),
                    "dpi": [float(value) for value in dpi],
                }
        svg = ET.parse(packaging_OUT / f"{stem}.svg")
        assert len(svg.findall(".//{http://www.w3.org/2000/svg}text")) > 10
        item["svg_text_editable"] = True
        validation["figures"].append(item)
    merged.save(packaging_OUT / "all_figures.pdf")
    merged.close()
    frequencies = pd.read_csv(packaging_AUDIT / "feature_frequencies.csv")
    frequencies = frequencies[
        frequencies.target_id.isin(["combined_lr", "combined_xgb"])
    ]
    assert set(frequencies.scenario) == {f"imputation_{i}" for i in range(1, 6)}
    for role, size in [("combined_lr", 6), ("combined_xgb", 4)]:
        totals = (
            frequencies[frequencies.target_id == role]
            .groupby("scenario")
            .selected_in_fits.sum()
        )
        assert (totals == 25 * size).all()
    frequencies.to_csv(packaging_OUT / "source_feature_frequencies.csv", index=False)
    shutil.copy2(
        packaging_AUDIT / "imputation_feature_ranking_breakdown.xlsx",
        packaging_OUT / "supporting_feature_comparisons.xlsx",
    )
    shutil.copy2(
        packaging_AUDIT / "by_imputation.csv",
        packaging_OUT / "source_agreement_by_imputation.csv",
    )
    validation["figure2_column_totals_checked"] = True
    validation["source_files"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(packaging_OUT.glob("source_*.csv"))
    }
    (packaging_OUT / "export_verification.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    readme = (
        "IMPUTATION SENSITIVITY FIGURE PACKAGE\n\n"
        "Scope: five original imputed datasets, with dataset 1 primary.\n"
        "Figure 1: main results figure (selection agreement and AUC).\n"
        "Figure 2: supplementary feature-frequency heatmaps; all selected features shown.\n"
        "Figure 3: explanatory illustration from two actual matched fits.\n\n"
        "Formats: editable vector PDF/SVG, 600-dpi PNG/TIFF (LZW), and 150-dpi previews.\n"
        "all_figures.pdf combines the three vector figures without captions.\n"
        "publication_text_and_captions.docx contains the results paragraph and full captions.\n"
        "Source CSV files and the full comparison workbook are included.\n\n"
        "Interpretation: identical feature membership does not imply identical ordering or fitted weights.\n"
        "The 100 comparisons per model are 25 corresponding outer fits times four alternative datasets.\n"
        "They are overlapping repeated-CV comparisons, not independent experiments.\n"
        "AUC ranges are observed minima/maxima, not confidence intervals or an equivalence test.\n"
        "The figures summarize sensitivity to the existing completed datasets.\n\n"
        "Build from the prepared run directory:\n"
        "python code/analyze_results.py --step imputation --revision .\n"
        "Build scripts use the saved canonical result tables in the project revision.\n"
    )
    (packaging_OUT / "README.txt").write_text(readme)
    zip_path = packaging_OUT / "imputation_sensitivity_publication_package.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(packaging_OUT.iterdir()):
            if p.is_file() and p.suffix != ".zip":
                archive.write(p, p.name)
        archive.write(
            packaging_ROOT / "code/analyze_results.py", "code/analyze_results.py"
        )
        archive.write(
            packaging_ROOT / "code/prediction_model.py", "code/prediction_model.py"
        )
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.testzip() is None
    print(
        json.dumps(
            {
                "status": validation["status"],
                "figures": len(validation["figures"]),
                "zip": str(zip_path),
                "zip_size_bytes": zip_path.stat().st_size,
            },
            indent=2,
        )
    )


def imputation_cli(argv=None):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    """Run one processing step; use STEP --help for its inputs and options."""
    import sys

    parser = argparse.ArgumentParser(
        description="Generate supplementary feature-agreement and imputation-sensitivity figures."
    )
    parser.add_argument(
        "step", choices=["all", "tables", "figures", "heatmap", "package"]
    )
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="Arguments for the selected step"
    )
    args = parser.parse_args(argv)
    actions = {
        "tables": agreement_main,
        "figures": sensitivity_main,
        "heatmap": frequency_main,
        "package": packaging_main,
    }
    previous = sys.argv
    try:
        sys.argv = [previous[0] + " " + args.step, *args.options]
        for step in actions if args.step == "all" else [args.step]:
            actions[step]()
    finally:
        sys.argv = previous


# Reports


def verify_packaging_inputs(root: Path, publication: Path) -> tuple[dict, dict]:
    validation = require_model_validation(root)
    if (
        validation.get("stage") != "models_and_publication"
        or validation.get("publication_verification") is not True
    ):
        raise ValueError(
            "Independent model and publication verification is required before packaging"
        )
    path = publication / "publication_manifest.json"
    manifest = results_read_json(path)
    if manifest.get("analysis_status") != STATUS:
        raise ValueError("Only complete authorized exploratory reports may be packaged")
    hashes = validation.get("publication_file_sha256", {})
    expected = (
        hashes.get(str(path))
        or hashes.get(str(path.resolve()))
        or hashes.get("publication/publication_manifest.json")
        or hashes.get("publication_manifest.json")
    )
    if not expected or expected != results_sha(path):
        raise ValueError("Publication validation is stale")
    for name, value in hashes.items():
        item = (
            Path(name)
            if Path(name).is_absolute()
            else root / name
            if name.startswith("publication/")
            else publication / name
        )
        if not item.is_file() or results_sha(item) != value:
            raise ValueError(f"Validated publication artifact changed: {name}")
    for source in manifest["source_artifacts"]:
        if results_sha(Path(source["path"])) != source["sha256"]:
            raise ValueError(f"Publication source changed: {source['path']}")
    if manifest["builder_sha256"] != results_sha(Path(__file__)) or manifest[
        "statistical_helpers_sha256"
    ] != results_sha(Path(__file__)):
        raise ValueError("Publication generator changed after report construction")
    return manifest, validation


def report_body(reports: Path, name: str) -> str:
    """Read the report section, omitting its status/header paragraph."""
    text = (reports / f"{name}.txt").read_text(encoding="utf-8")
    return text.split("\n\n", 1)[1].strip() if "\n\n" in text else text.strip()


def derivative_docx(
    reports: Path, filename: str, title: str, sections: list[str]
) -> None:
    document = Document()
    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = Pt(10)
    document.sections[0].header.paragraphs[
        0
    ].text = "Exploratory fixed-k reanalysis — original completed MICE data"
    document.add_heading(title, 0)
    document.add_paragraph(SOURCE_CAVEAT)
    for section in sections:
        document.add_heading(section.replace("_", " ").title(), 1)
        for paragraph in report_body(reports, section).split("\n\n"):
            document.add_paragraph(paragraph)
    document.save(reports / filename)


def build_pdf(publication: Path, manifest: dict) -> Path:
    from matplotlib.font_manager import findfont, FontProperties

    for name, weight in (("FixedSans", "normal"), ("FixedSansBold", "bold")):
        pdfmetrics.registerFont(
            TTFont(name, findfont(FontProperties(family="DejaVu Sans", weight=weight)))
        )
    styles = getSampleStyleSheet()
    for name in styles.byName:
        styles[name].fontName = (
            "FixedSansBold"
            if name.startswith("Heading") or name == "Title"
            else "FixedSans"
        )
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12
    styles["BodyText"].spaceAfter = 7
    styles["Normal"].fontSize = 8
    styles["Normal"].leading = 10
    reports = publication / "reports"
    target = reports / "publication_draft.pdf"
    document = SimpleDocTemplate(
        str(target),
        pagesize=(8.27 * inch, 11.69 * inch),
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.7 * inch,
    )
    story = [
        Paragraph(
            "Prostate MRI prediction using original MICE-completed clinical data",
            styles["Title"],
        ),
        Paragraph(escape(SOURCE_CAVEAT), styles["BodyText"]),
    ]
    for section in ("abstract", "methods", "results", "discussion", "limitations"):
        story.append(Paragraph(section.title(), styles["Heading1"]))
        for paragraph in report_body(reports, section).split("\n\n"):
            story.append(Paragraph(escape(paragraph), styles["BodyText"]))
    best = pd.read_csv(publication / "tables/best_observed_k_registry.csv")
    story.extend(
        [
            PageBreak(),
            Paragraph("Best-observed fixed-k candidates", styles["Heading1"]),
            Paragraph(
                "Exploratory maxima selected from outer performance; intervals omit candidate and k selection.",
                styles["BodyText"],
            ),
        ]
    )
    table = [
        [
            Paragraph(x, styles["Normal"])
            for x in (
                "Predictor pool",
                "Algorithm",
                "k / final mode",
                "AUC",
                "AP",
                "Brier",
            )
        ]
    ]
    for _, row in best.iterrows():
        values = [
            RESULTS_MODALITIES[row.modality],
            RESULTS_ALGORITHMS[row.algorithm],
            f"{int(row.requested_k)} / {COMPACT_REFIT_MODES.get(row.refit_mode, row.refit_mode)}",
            f"{row.roc_auc:.3f}",
            f"{row.average_precision:.3f}",
            f"{row.brier:.3f}",
        ]
        table.append(
            [Paragraph(escape(str(value)), styles["Normal"]) for value in values]
        )
    grid = LongTable(
        table,
        colWidths=[
            1.65 * inch,
            1.05 * inch,
            1.7 * inch,
            0.7 * inch,
            0.7 * inch,
            0.7 * inch,
        ],
        repeatRows=1,
        hAlign="LEFT",
    )
    grid.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DFE8EF")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#64748B")),
            ]
        )
    )
    story.append(grid)
    if "pirads_comparison" in manifest:
        reference = pd.read_csv(publication / "tables/pirads_summary.csv").iloc[0]
        comparisons = pd.read_csv(
            publication / "tables/pirads_principal_comparison.csv"
        )
        story.extend(
            [
                PageBreak(),
                Paragraph("PI-RADS comparison", styles["Heading1"]),
                Paragraph(
                    f"Recorded PI-RADS scores: AUC {reference.roc_auc:.3f} (95% CI, {reference.roc_auc_low:.3f}–{reference.roc_auc_high:.3f}); {int(reference.n_patients)} patients. Model comparisons are paired and exploratory, conditional on the selected predictions.",
                    styles["BodyText"],
                ),
            ]
        )
        data = [
            [
                Paragraph(x, styles["Normal"])
                for x in (
                    "Model",
                    "AUC (95% CI)",
                    "ΔAUC vs PI-RADS (95% CI)",
                    "Nominal P",
                )
            ]
        ]
        for row in comparisons.itertuples(index=False):
            label = RESULTS_ALGORITHMS[row.algorithm] + (
                " — combined"
                if row.principal_role == "best_combined"
                else " — clinical"
            )
            values = [
                label,
                f"{row.model_auc:.3f} ({row.model_auc_low:.3f}–{row.model_auc_high:.3f})",
                f"{row.delta_roc_auc:+.3f} ({row.delta_roc_auc_low:+.3f} to {row.delta_roc_auc_high:+.3f})",
                "<.001"
                if row.delong_p_nominal < 0.001
                else f"{row.delong_p_nominal:.3f}",
            ]
            data.append(
                [Paragraph(escape(value), styles["Normal"]) for value in values]
            )
        grid = LongTable(
            data,
            colWidths=[1.8 * inch, 1.55 * inch, 2.05 * inch, 0.8 * inch],
            repeatRows=1,
        )
        grid.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DFE8EF")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(grid)
    cohort = publication / "tables/cohort_characteristics.csv"
    if cohort.exists():
        frame = pd.read_csv(cohort).drop(
            columns=["analysis_status", "source_caveat"], errors="ignore"
        )
        story.extend(
            [PageBreak(), Paragraph("Cohort characteristics", styles["Heading1"])]
        )
        data = [
            [Paragraph(escape(str(value)), styles["Normal"]) for value in frame.columns]
        ] + [
            [
                Paragraph(
                    escape("" if pd.isna(value) else str(value)), styles["Normal"]
                )
                for value in row
            ]
            for row in frame.itertuples(index=False, name=None)
        ]
        table = LongTable(
            data,
            colWidths=[6.5 * inch / len(frame.columns)] * len(frame.columns),
            repeatRows=1,
        )
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DFE8EF")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(table)
    from PIL import Image as PILImage

    for number, (name, caption) in enumerate(manifest["figures"].items(), 1):
        path = publication / "figures" / f"{name}.png"
        width, height = PILImage.open(path).size
        scale = min(6.8 * inch / width, 7.7 * inch / height)
        story.extend(
            [
                PageBreak(),
                Paragraph(
                    f"Figure {number}. {name.replace('_', ' ').title()}",
                    styles["Heading1"],
                ),
                ReportImage(str(path), width=width * scale, height=height * scale),
                Spacer(1, 0.1 * inch),
                Paragraph(escape(caption), styles["BodyText"]),
            ]
        )
    for section in ("references", "author_verification"):
        story.extend(
            [
                PageBreak(),
                Paragraph(section.replace("_", " ").title(), styles["Heading1"]),
            ]
        )
        for paragraph in report_body(reports, section).split("\n\n"):
            story.append(Paragraph(escape(paragraph), styles["BodyText"]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("FixedSans", 7)
        canvas.setFillColor(colors.HexColor("#9A3412"))
        canvas.drawString(
            0.65 * inch,
            0.35 * inch,
            "Exploratory fixed-k reanalysis — original completed MICE data",
        )
        canvas.drawRightString(7.6 * inch, 0.35 * inch, str(doc.page))
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return target


def build_workbook(publication: Path) -> Path:
    target = publication / "tables/analysis_tables.xlsx"
    from openpyxl.styles import Font, PatternFill, Alignment

    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        used = set()
        for path in sorted((publication / "tables").glob("*.csv")):
            name = path.stem[:31]
            counter = 1
            while name in used:
                suffix = f"_{counter}"
                name = path.stem[: 31 - len(suffix)] + suffix
                counter += 1
            used.add(name)
            frame = pd.read_csv(path, float_precision="round_trip")
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="DFE8EF")
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                sheet.column_dimensions[cell.column_letter].width = min(
                    48, max(15, len(str(cell.value)) + 2)
                )
        readme = pd.DataFrame(
            {
                "Scope": [
                    "All planned fixed-candidate procedures are listed in all_candidate_performance; unavailable candidates have no cohort metrics.",
                    "Representative and best-k rows are selected using outer predictions. CIs/P values are conditional, nominal and post-selection; no Holm12 correction.",
                    "Record-level means use five OOF probabilities per record, not 500 independent observations.",
                    SOURCE_CAVEAT,
                    "Full per-fold candidate statuses, selected features and model metadata are in results/candidate_statuses.csv and checkpoint artifacts.",
                ]
            }
        )
        if (publication / "tables/pirads_summary.csv").exists():
            readme.loc[len(readme), "Scope"] = (
                "PI-RADS is an ordinal reference, not a fitted model or absolute risk estimate. PI-RADS comparisons use matched patients and frozen model predictions; nominal DeLong tests are exploratory and not multiplicity-adjusted. PI-RADS≥3 and ≥4 are separate operating-point analyses."
            )
        readme.loc[len(readme), "Scope"] = (
            "Primary: original MICE completion 1 fixed before CV, with no training-fold imputation. Sensitivity: original completions 2–5 and complete-case refitting. Outcome-informed pre-CV imputation limits validation independence; these are not Rubin-pooled estimates."
        )
        readme.to_excel(writer, sheet_name="READ_ME", index=False)
        writer.sheets["READ_ME"].column_dimensions["A"].width = 110
    return target


def resolve_publication_layout(
    root: Path, canonical_only: bool = False, refresh_canonical: bool = False
) -> str:
    marker = root / "audit/publication_layout.json"
    persisted = False
    if marker.exists():
        record = results_read_json(marker)
        if (
            record.get("schema_version") != 1
            or record.get("layout") != "canonical_only"
        ):
            raise ValueError("Unrecognized publication layout marker")
        if (
            Path(record["canonical_publication"]).resolve()
            != (root / "publication").resolve()
        ):
            raise ValueError("Publication layout marker refers to another revision")
        persisted = True
    if refresh_canonical:
        raise ValueError(
            "Legacy alias/mirror refresh is retired in canonical-only layout; omit --refresh-canonical"
        )
    return "canonical_only"


def activate_canonical_layout(root: Path) -> None:
    """Retire compatibility entrypoints in metadata, without moving or deleting them."""
    audit = root / "audit"
    marker = audit / "publication_layout.json"
    if marker.exists():
        resolve_publication_layout(root)
    else:
        snapshots = audit / "retired_compatibility_metadata"
        snapshots.mkdir(parents=True, exist_ok=True)
        preserved = {}
        for name in (
            "fixed_k_packaging.json",
            "current_publication_aliases.json",
            "publication_replacement_plan.json",
            "final_verification.json",
        ):
            source = audit / name
            if source.exists():
                target = snapshots / name
                if target.exists() and results_sha(target) != results_sha(source):
                    raise ValueError(f"Existing retirement snapshot differs: {name}")
                if not target.exists():
                    shutil.copy2(source, target)
                preserved[str(target)] = results_sha(target)
        old = (
            results_read_json(audit / "fixed_k_packaging.json")
            if (audit / "fixed_k_packaging.json").exists()
            else {}
        )
        record = dict(
            schema_version=1,
            layout="canonical_only",
            canonical_publication=str((root / "publication").resolve()),
            retirement_performs_no_file_deletion=True,
            retired_report_aliases=old.get("report_aliases", []),
            retired_mirror_directories=old.get("mirrored_directories", []),
            historical_metadata_sha256=preserved,
            reproduction="Package canonical outputs only; legacy compatibility copies are no longer maintained",
        )
        marker.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (audit / "current_publication_aliases.json").write_text("[]\n", encoding="utf-8")


def require_existing_package(publication: Path, validation: dict) -> None:
    """Allow metadata-only adoption only when all canonical package files were verified."""
    names = [
        "reports/publication_draft.docx",
        "reports/publication_text_only.docx",
        "reports/model_development_summary.docx",
        "reports/methods_explained.docx",
        "reports/publication_draft.pdf",
        "tables/analysis_tables.xlsx",
    ]
    hashes = validation.get("publication_file_sha256", {})
    for name in names:
        path = publication / name
        expected = (
            hashes.get(str(path))
            or hashes.get(str(path.resolve()))
            or hashes.get("publication/" + name)
            or hashes.get(name)
        )
        if not path.is_file() or expected != results_sha(path):
            raise ValueError(
                f"--reuse-existing requires a verified current canonical artifact: {name}"
            )


def reports_cli(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--refresh-canonical",
        action="store_true",
        help="Maintain historical aliases/mirrors, unless retired by a canonical-only layout marker",
    )
    layout.add_argument(
        "--canonical-only",
        action="store_true",
        help="Persist a single canonical publication layout and retire compatibility copies without deleting them",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Canonical-only: adopt already verified package files without regenerating PDF, DOCX or workbook",
    )
    args = parser.parse_args(argv)
    root = args.revision.resolve()
    publication = root / "publication"
    reports = publication / "reports"
    publication_layout = resolve_publication_layout(
        root, args.canonical_only, args.refresh_canonical
    )
    if args.reuse_existing and publication_layout != "canonical_only":
        raise ValueError(
            "--reuse-existing requires --canonical-only or a persisted canonical-only layout"
        )
    manifest, validation = verify_packaging_inputs(root, publication)
    if args.reuse_existing:
        require_existing_package(publication, validation)
    else:
        derivative_docx(
            reports,
            "publication_text_only.docx",
            "Exploratory fixed-k manuscript text",
            [
                "abstract",
                "methods",
                "results",
                "discussion",
                "limitations",
                "figure_captions",
                "references",
            ],
        )
        derivative_docx(
            reports,
            "model_development_summary.docx",
            "Fixed-k model development and results",
            ["abstract", "methods", "results", "limitations"],
        )
        derivative_docx(
            reports,
            "methods_explained.docx",
            "Fixed-k development and evaluation workflow",
            ["methods", "limitations", "author_verification"],
        )
        build_pdf(publication, manifest)
        build_workbook(publication)
    if publication_layout == "canonical_only":
        activate_canonical_layout(root)
    aliases = []
    mirrors = []
    packaged = [
        *reports.glob("*.docx"),
        *reports.glob("*.pdf"),
        *(publication / "tables").glob("*.xlsx"),
    ]
    audit = dict(
        status="complete",
        publication_layout=publication_layout,
        reused_existing_artifacts=args.reuse_existing,
        analysis_status=manifest["analysis_status"],
        publication_manifest_sha256=results_sha(
            publication / "publication_manifest.json"
        ),
        validation_stage=validation["stage"],
        canonical_refreshed=args.refresh_canonical,
        report_aliases=aliases,
        mirrored_directories=mirrors,
        generated_artifact_sha256={str(path): results_sha(path) for path in packaged},
        packager_sha256=results_sha(Path(__file__)),
    )
    (root / "audit/fixed_k_packaging.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                status="complete",
                publication_layout=publication_layout,
                reused_existing_artifacts=args.reuse_existing,
                report_aliases=len(aliases),
                mirrors=len(mirrors),
                generated_artifacts=len(packaged),
            )
        )
    )


# Validation


VALIDATION_KEYS = ["modality", "algorithm", "path"]
IDENTITY_KEYS = VALIDATION_KEYS + ["outer_split"]
VALIDATION_METRICS = ("roc_auc", "average_precision", "brier")
VALIDATION_REFIT_MODES = (
    "penalized_balanced",
    "unpenalized_balanced",
    "unpenalized_unweighted",
)


def validation_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validation_check(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validation_read_json(path: Path):
    return json.loads(path.read_text())


def verify_historical_assignments(history: pd.DataFrame, ids, y, splits) -> dict:
    """Check membership only; historical predictions and settings are not reused."""
    required = {"outer_split", "id", "y_true"}
    validation_check(
        required.issubset(history), "Historical assignment columns are missing"
    )
    historical = history[list(required)].copy()
    numeric_ids = pd.to_numeric(historical["id"], errors="raise")
    validation_check(
        np.equal(numeric_ids, numeric_ids.astype(int)).all(),
        "Historical IDs are not integers",
    )
    historical["patient_id"] = numeric_ids.astype(int).map(
        lambda value: f"case{value:03d}"
    )
    validation_check(
        (historical.groupby(["outer_split", "patient_id"]).y_true.nunique() == 1).all(),
        "Historical outcomes conflict across algorithms",
    )
    historical = historical.drop_duplicates(["outer_split", "patient_id"])
    validation_check(
        set(historical.outer_split) == set(range(1, len(splits) + 1)),
        "Historical split numbering does not cover all 25 one-based partitions",
    )
    labels = dict(zip(ids, y))
    for index, (_, test) in enumerate(splits):
        group = historical[historical.outer_split == index + 1]
        validation_check(
            set(group.patient_id) == set(ids[test]),
            "Historical outer test membership differs",
        )
        validation_check(
            np.array_equal(
                group.y_true.to_numpy(), group.patient_id.map(labels).to_numpy()
            ),
            "Historical endpoints differ from the current target",
        )
    validation_check(
        len(historical) == len(ids) * 5,
        "Historical assignment coverage differs from five repeats",
    )
    return {
        "historical_outer_partitions_match": True,
        "historical_unique_record_split_assignments": len(historical),
        "historical_comparison_scope": "Membership and outcomes only; historical predictions are not reused",
    }


def verify_fixed_inputs(root: Path, config: dict, datasets: dict, splits) -> dict:
    """Check source values, row order and fixed held-out-encoder vectors independently."""
    source_manifest = root / "audit/fixed_feature_inputs.json"
    evidence = validation_read_json(source_manifest)
    previous = Path(evidence["source_revision"])
    prior_clinical = previous / "data/Clinical_Only.csv"
    current_clinical = root / "data" / config["modalities"]["Clinical_Only"]
    validation_check(
        validation_sha256(prior_clinical) == evidence["source_clinical_sha256"],
        "Prior clinical source changed",
    )
    old, new = [
        pd.read_csv(path, float_precision="round_trip", dtype={"patient_id": str})
        .set_index("patient_id")
        .sort_index()
        for path in (prior_clinical, current_clinical)
    ]
    pd.testing.assert_frame_equal(old, new, check_exact=True)
    original_order_path = Path(evidence["original_row_order_source"])
    validation_check(
        validation_sha256(original_order_path)
        == evidence["original_row_order_source_sha256"],
        "Historical row-order source changed",
    )
    original = pd.read_csv(original_order_path, sep=";")
    ordered_ids = (
        original.Study_ID.astype(int).map(lambda value: f"case{value:03d}").tolist()
    )
    first = next(iter(datasets.values()))
    validation_check(
        first["patient_ids"].tolist() == ordered_ids,
        "Original source row order was not preserved",
    )
    validation_check(
        all("outer_datasets" not in data for data in datasets.values()),
        "Repeated-CV run must use one fixed feature table per modality",
    )
    validation_check(
        all(isinstance(filename, str) for filename in config["modalities"].values()),
        "Repeated-CV modality inputs must be fixed CSV filenames",
    )
    input_hashes = {
        str(root / "data" / filename): validation_sha256(root / "data" / filename)
        for filename in config["modalities"].values()
    }
    for item in evidence["outputs"]:
        validation_check(
            validation_sha256(Path(item["path"])) == item["sha256"],
            "Fixed feature-table hash differs from preparation",
        )
    fixed = {
        name: pd.read_csv(
            root / "data" / filename,
            float_precision="round_trip",
            dtype={"patient_id": str},
        ).set_index("patient_id")
        for name, filename in config["modalities"].items()
    }
    expected_cache = {
        (name, patient)
        for name in ("T2", "T2_DWI-ADC", "T2_DWI-ADC_DCE")
        for patient in ordered_ids
    }
    observed_cache = set()
    for item in evidence["source_cache_files"]:
        pair = item["modality"], item["patient_id"]
        validation_check(
            pair not in observed_cache, "Duplicate fixed-vector source record"
        )
        observed_cache.add(pair)
        path = Path(item["source"])
        validation_check(
            validation_sha256(path) == item["sha256"], "Source feature cache changed"
        )
        with np.load(path, allow_pickle=False) as saved:
            validation_check(
                not bool(saved["encoder_training_patient"].item()),
                "Fixed vector is not from the original held-out encoder",
            )
            validation_check(
                int(saved["patient_id"].item()) == int(pair[1].removeprefix("case")),
                "Feature-cache record mismatch",
            )
            vector = saved["features"].reshape(320, 3).T.reshape(-1).astype(np.float64)
        validation_check(np.isfinite(vector).all(), "Nonfinite source feature vector")
        actual = fixed[pair[0]].loc[pair[1]].drop("y").to_numpy(dtype=float)
        validation_check(
            np.array_equal(vector, actual),
            "Fixed-table features differ from source cached values",
        )
        combined = fixed[pair[0] + "_Clinical"]
        validation_check(
            np.array_equal(
                actual,
                combined.loc[pair[1], fixed[pair[0]].columns.drop("y")].to_numpy(float),
            ),
            "Combined-table deep features differ from fixed MRI table",
        )
    validation_check(
        observed_cache == expected_cache,
        "Fixed feature-cache coverage is not 300 vectors",
    )
    for name, frame in fixed.items():
        if name.endswith("_Clinical"):
            pd.testing.assert_frame_equal(
                frame.loc[new.index, new.columns],
                new,
                check_exact=True,
                check_names=False,
            )
    history_path = Path(evidence["historical_prediction_source"])
    validation_check(
        validation_sha256(history_path)
        == evidence["historical_prediction_source_sha256"],
        "Historical assignment source changed",
    )
    history = pd.read_csv(history_path, sep=";")
    return {
        "fixed_feature_inputs_manifest_sha256": validation_sha256(source_manifest),
        "input_file_sha256": input_hashes,
        "fixed_source_vectors_checked": len(observed_cache),
        "clinical_values_and_missingness_unchanged_by_id": True,
        "original_input_row_order_preserved": True,
        "historical_predictions_sha256": validation_sha256(history_path),
        **verify_historical_assignments(
            history, first["patient_ids"], first["y"], splits
        ),
    }


def explicit_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError("Eligibility must be an explicit Boolean")


def verify_final_logistic(
    model, record: dict, params: dict, values, y, config: dict
) -> None:
    mode = record["refit_mode"]
    selector_specification = engine.logistic_estimation_spec(params, y, config)
    validation_check(
        json.dumps(record["selector_logistic_estimation"], sort_keys=True)
        == json.dumps(selector_specification, sort_keys=True),
        "Penalized selector metadata mismatch",
    )
    validation_check(
        model.max_iter == config["logistic_max_iter"]
        and model.tol == config["logistic_tol"],
        "Logistic iteration/tolerance configuration mismatch",
    )
    validation_check(
        np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all(),
        "Nonfinite final logistic coefficients",
    )
    validation_check(
        np.max(model.n_iter_) < model.max_iter,
        "Final logistic fit reached its iteration limit",
    )
    if mode == "penalized_balanced":
        validation_check(
            model.class_weight == selector_specification["class_weight_parameter"]
            and model.C == selector_specification["effective_C"],
            "Logistic weights or effective C mismatch",
        )
        validation_check(
            model.penalty == "elasticnet"
            and model.solver == "saga"
            and model.l1_ratio == params["l1_ratio"],
            "Penalized logistic configuration mismatch",
        )
        validation_check(
            json.dumps(record["logistic_estimation"], sort_keys=True)
            == json.dumps(selector_specification, sort_keys=True),
            "Saved penalized estimation metadata mismatch",
        )
        return
    validation_check(
        record["path"] == "compact" and mode in VALIDATION_REFIT_MODES[1:],
        "Unpenalized fit used outside the authorized compact logistic procedure",
    )
    expected_weight = "balanced" if mode == "unpenalized_balanced" else None
    validation_check(
        model.penalty is None
        and model.solver == "lbfgs"
        and model.class_weight == expected_weight,
        "Final model is not the selected unpenalized/weighting configuration",
    )
    validation_check(
        model.fit_intercept and model.l1_ratio is None,
        "Unexpected unpenalized intercept/penalty settings",
    )
    specification = record["logistic_estimation"]
    validation_check(
        specification["nominal_C"] is None and specification["effective_C"] is None,
        "Unpenalized final estimation incorrectly reports an active C",
    )
    validation_check(
        specification["class_weight_parameter"] == expected_weight,
        "Unpenalized final estimation weight metadata mismatch",
    )
    augmented = np.column_stack([np.ones(len(values)), np.asarray(values)])
    scaled = augmented / np.maximum(np.max(np.abs(augmented), axis=0), 1.0)
    validation_check(
        np.linalg.matrix_rank(scaled) == scaled.shape[1],
        "Selected unpenalized final design is rank deficient",
    )
    target = np.asarray(y, dtype=int)
    signed = (2 * target - 1)[:, None] * scaled
    feasibility = config["unpenalized_lp_feasibility_tol"]
    separation = linprog(
        -signed.sum(axis=0),
        A_ub=-signed,
        b_ub=np.zeros(len(target)),
        bounds=[(-1.0, 1.0)] * signed.shape[1],
        method="highs",
        options={
            "primal_feasibility_tolerance": feasibility,
            "dual_feasibility_tolerance": feasibility,
        },
    )
    validation_check(
        separation.success
        and separation.x is not None
        and np.isfinite(separation.x).all(),
        "Selected final separation check did not solve",
    )
    margins = signed @ separation.x
    validation_check(
        margins.min() >= -10 * feasibility
        and margins.sum() <= config["unpenalized_separation_tol"],
        "Selected unpenalized final design is completely or quasi-separated",
    )
    weights = (
        len(target) / (2 * np.bincount(target)[target])
        if expected_weight == "balanced"
        else np.ones(len(target))
    )
    residual = (model.predict_proba(values)[:, 1] - target) * weights
    score = np.max(np.abs(augmented.T @ residual / weights.sum()))
    tolerance = max(
        config["unpenalized_gradient_tol_floor"],
        config["unpenalized_gradient_tol_multiplier"] * config["logistic_tol"],
    )
    validation_check(
        score <= tolerance,
        "Selected unpenalized final weighted score has not converged",
    )
    diagnostic = record["final_refit_diagnostics"]
    verify_fit_diagnostic(diagnostic, config, require_pass=True)
    validation_check(
        diagnostic["n_iter"] == int(np.max(model.n_iter_)),
        "Final diagnostic iteration count mismatch",
    )
    validation_check(
        abs(diagnostic["weighted_gradient_max_abs"] - score) < 1e-12,
        "Final weighted score diagnostic differs from independent calculation",
    )


def verify_fit_diagnostic(diagnostic: dict, config: dict, require_pass=False) -> None:
    passed = explicit_bool(diagnostic["eligible"])
    validation_check(
        not require_pass or passed, "Selected unpenalized fit is marked ineligible"
    )
    validation_check(
        bool(diagnostic.get("reason")), "Unpenalized eligibility has no recorded reason"
    )
    if passed:
        validation_check(
            diagnostic["reason"] == "passed", "Successful fit has a failure reason"
        )
        validation_check(
            diagnostic["design_rank"] == diagnostic["design_columns"],
            "Eligible fit is rank deficient",
        )
        validation_check(
            diagnostic["lp_status"] == 0
            and diagnostic["minimum_lp_margin"]
            >= -10 * config["unpenalized_lp_feasibility_tol"],
            "Eligible fit has an invalid separation solution",
        )
        validation_check(
            diagnostic["separation_margin_sum"] <= config["unpenalized_separation_tol"],
            "Eligible fit has complete or quasi-separation",
        )
        validation_check(
            diagnostic["finite_coefficients"] and not diagnostic["fit_warnings"],
            "Eligible fit has nonfinite coefficients or warnings",
        )
        validation_check(
            diagnostic["n_iter"]
            < diagnostic["max_iter"]
            == config["logistic_max_iter"],
            "Eligible fit reached its iteration limit",
        )
        tolerance = max(
            config["unpenalized_gradient_tol_floor"],
            config["unpenalized_gradient_tol_multiplier"] * config["logistic_tol"],
        )
        validation_check(
            diagnostic["weighted_gradient_tolerance"] == tolerance
            and np.isfinite(diagnostic["weighted_gradient_max_abs"])
            and diagnostic["weighted_gradient_max_abs"] <= tolerance,
            "Eligible fit has not passed the weighted score criterion",
        )
    else:
        reason = diagnostic["reason"]
        if reason == "rank_deficient_design":
            validation_check(
                diagnostic["design_rank"] < diagnostic["design_columns"],
                "Rank rejection is unsupported",
            )
        elif reason == "complete_or_quasi_separation":
            validation_check(
                diagnostic["separation_margin_sum"]
                > config["unpenalized_separation_tol"],
                "Separation rejection is unsupported",
            )
        elif reason == "fit_warning":
            validation_check(
                bool(diagnostic["fit_warnings"]), "Warning rejection is unsupported"
            )
        elif reason == "selector_fit_warning":
            validation_check(
                bool(diagnostic["selector_warnings"]),
                "Selector-warning rejection is unsupported",
            )
        elif reason == "iteration_limit_reached":
            validation_check(
                diagnostic["n_iter"] >= diagnostic["max_iter"],
                "Iteration rejection is unsupported",
            )
        elif reason == "nonfinite_coefficients":
            validation_check(
                not diagnostic["finite_coefficients"],
                "Nonfinite rejection is unsupported",
            )
        elif reason == "gradient_not_converged":
            value = diagnostic["weighted_gradient_max_abs"]
            validation_check(
                not np.isfinite(value)
                or value > diagnostic["weighted_gradient_tolerance"],
                "Gradient rejection is unsupported",
            )


# Verify results


VERIFY_RESULTS_REFIT_MODES = (
    "penalized_balanced",
    "unpenalized_balanced",
    "unpenalized_unweighted",
)
VERIFY_RESULTS_METRICS = ("roc_auc", "average_precision", "brier")


def verify_results_check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_results_sha256(path):
    return validation_sha256(Path(path))


def verify_results_read_json(path):
    return json.loads(Path(path).read_text())


def verify_results_read_csv(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"patient_id": str})


def assert_hashes(files):
    """A declared hash is an equality check, not merely report metadata."""
    for path, expected in files.items():
        verify_results_check(
            verify_results_sha256(path) == expected,
            f"Input or control hash differs: {path}",
        )


def filesystem_identity(path):
    """Use the OS file identity for case aliases on mounted Windows volumes."""
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino


def assert_named_table_equal(actual, expected):
    """JSON key sorting can reorder CSV columns; named cell values remain exact."""
    verify_results_check(
        actual.columns.is_unique
        and expected.columns.is_unique
        and set(actual.columns) == set(expected.columns),
        "Aggregate column names differ",
    )
    pd.testing.assert_frame_equal(
        actual, expected.loc[:, actual.columns], check_exact=True
    )


def complete_candidate_predictions(frame, ids, y, splits, candidate_id=None):
    """Require exactly one held-out prediction per record in each repeat."""
    required = {
        "candidate_id",
        "patient_id",
        "y",
        "probability_raw",
        "outer_split",
        "repeat",
        "fold",
    }
    verify_results_check(
        required.issubset(frame.columns), "Prediction columns are incomplete"
    )
    verify_results_check(
        len(frame.candidate_id.unique()) == 1, "Candidate identity was mixed"
    )
    if candidate_id is not None:
        verify_results_check(
            frame.candidate_id.eq(candidate_id).all(),
            "Prediction belongs to a different candidate",
        )
    verify_results_check(len(splits) == 25, "Expected exactly 25 outer splits")
    ids = np.asarray(ids, dtype=str)
    y = np.asarray(y, dtype=int)
    verify_results_check(
        len(frame) == len(ids) * 5,
        "Candidate does not have five predictions per record",
    )
    verify_results_check(
        set(frame.outer_split) == set(range(25)), "Candidate lacks an outer split"
    )
    verify_results_check(
        not frame.duplicated(["outer_split", "patient_id"]).any(),
        "Duplicate record/split prediction",
    )
    verify_results_check(
        not frame.duplicated(["repeat", "patient_id"]).any(),
        "Duplicate record/repeat prediction",
    )
    verify_results_check(
        np.array_equal(frame.repeat, frame.outer_split // 5)
        and np.array_equal(frame.fold, frame.outer_split % 5),
        "Repeat/fold indexing differs",
    )
    verify_results_check(
        set(frame.patient_id) == set(ids), "Candidate record coverage differs"
    )
    verify_results_check(
        frame.groupby("patient_id").size().eq(5).all(),
        "Unequal repeated prediction coverage",
    )
    probabilities = frame.probability_raw.to_numpy(float)
    verify_results_check(
        np.isfinite(probabilities).all()
        and ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Candidate probabilities are not finite and within [0,1]",
    )
    labels = dict(zip(ids, y))
    verify_results_check(
        np.array_equal(frame.y, frame.patient_id.map(labels)),
        "Prediction outcomes differ from input",
    )
    for index, (_, test) in enumerate(splits):
        group = frame[frame.outer_split == index]
        verify_results_check(
            set(group.patient_id) == set(ids[test]),
            "Candidate uses different held-out membership",
        )
    patient = frame.groupby("patient_id", sort=True).agg(
        y=("y", "first"), probability_raw=("probability_raw", "mean")
    )
    return patient


def independent_metrics(patient):
    y, probabilities = patient.y.to_numpy(int), patient.probability_raw.to_numpy(float)
    return dict(
        roc_auc=float(roc_auc_score(y, probabilities)),
        average_precision=float(average_precision_score(y, probabilities)),
        brier=float(brier_score_loss(y, probabilities)),
    )


def independent_wilson(successes, total):
    """Binomial Wilson bounds; an empty denominator is undefined, not zero."""
    verify_results_check(
        0 <= successes <= total, "Invalid binomial numerator or denominator"
    )
    if total == 0:
        return float("nan"), float("nan")
    z = float(norm.ppf(0.975))
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, center - half), min(1.0, center + half)


def independent_threshold_summary(y, probabilities, threshold):
    """Reconstruct clinical decisions directly from the unchanged raw scores."""
    y, probabilities = np.asarray(y, dtype=int), np.asarray(probabilities, dtype=float)
    verify_results_check(
        y.shape == probabilities.shape and y.ndim == 1 and len(y) > 0,
        "Threshold inputs have incompatible shapes",
    )
    verify_results_check(np.isin(y, [0, 1]).all(), "Threshold outcomes must be binary")
    verify_results_check(
        np.isfinite(probabilities).all()
        and ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Threshold probabilities must be finite and within [0,1]",
    )
    verify_results_check(
        0 < threshold < 1, "Threshold must be strictly between zero and one"
    )
    positive = probabilities >= threshold
    tp = int(np.count_nonzero(positive & (y == 1)))
    fp = int(np.count_nonzero(positive & (y == 0)))
    fn = int(np.count_nonzero(~positive & (y == 1)))
    tn = int(np.count_nonzero(~positive & (y == 0)))
    n, events = len(y), int(y.sum())
    odds = threshold / (1 - threshold)
    net_benefit = (tp - fp * odds) / n
    all_net_benefit = (events - (n - events) * odds) / n
    result = dict(
        threshold=float(threshold),
        n_records=n,
        events=events,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        biopsies_recommended=tp + fp,
        biopsies_deferred=tn + fn,
        noncspca_biopsies_deferred=tn,
        cspca_missed=fn,
        net_benefit=net_benefit,
        treat_all_net_benefit=all_net_benefit,
        treat_none_net_benefit=0.0,
        net_interventions_avoided_per_100=100 * (net_benefit - all_net_benefit) / odds,
    )
    for name, numerator, denominator in (
        ("sensitivity", tp, tp + fn),
        ("specificity", tn, tn + fp),
        ("ppv", tp, tp + fp),
        ("npv", tn, tn + fn),
        ("cspca_missed_fraction", fn, tp + fn),
    ):
        result[name] = numerator / denominator if denominator else float("nan")
        result[name + "_low"], result[name + "_high"] = independent_wilson(
            numerator, denominator
        )
    return result


def verify_calibration_score_equations(
    y, probabilities, citl, intercept, slope, epsilon=1e-6, tolerance=1e-6
):
    """Check diagnostic likelihood equations without the production fitter."""
    y, probabilities = (
        np.asarray(y, dtype=float),
        np.asarray(probabilities, dtype=float),
    )
    clipped = np.clip(probabilities, epsilon, 1 - epsilon)
    logits = np.log(clipped / (1 - clipped))
    if np.isfinite(citl):
        verify_results_check(
            abs(np.mean(y - expit(float(citl) + logits))) <= tolerance,
            "Calibration-in-the-large does not satisfy its offset score equation",
        )
    if np.isfinite(intercept) and np.isfinite(slope):
        residual = y - expit(float(intercept) + float(slope) * logits)
        verify_results_check(
            abs(np.mean(residual)) <= tolerance
            and abs(np.mean(residual * logits)) <= tolerance,
            "Joint calibration coefficients do not satisfy their score equations",
        )
    return logits


def independent_ranking(rows, n_fits=25, top_rows=None):
    """Mean absolute importance over eligible fits; frequency is descriptive only.

    Every fitted importance, including a genuine zero or a value outside its
    fit's top 15, contributes. A filtered feature has no row and no contribution
    to either the numerator or denominator. Equal means use feature name only.
    """
    required = {
        "inner_split",
        "feature",
        "feature_rank",
        "coefficient",
        "abs_coefficient",
    }
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []
    verify_results_check(
        required.issubset(frame), "Inner ranking evidence is incomplete"
    )
    verify_results_check(
        not frame.duplicated(["inner_split", "feature"]).any(),
        "Feature repeated within inner fit",
    )
    verify_results_check(
        frame.inner_split.between(0, n_fits - 1).all(),
        "Ranking inner split is outside protocol",
    )
    verify_results_check(
        np.isfinite(frame[["coefficient", "abs_coefficient"]]).all().all(),
        "Nonfinite ranking importance",
    )
    verify_results_check(
        frame.abs_coefficient.ge(0).all(), "Negative absolute importance"
    )
    for _, part in frame.groupby("inner_split"):
        ordered = part.sort_values("feature_rank")
        verify_results_check(
            ordered.feature_rank.tolist() == list(range(1, len(ordered) + 1)),
            "Nonconsecutive inner ranks",
        )
        expected = sorted(
            part.to_dict("records"),
            key=lambda row: (-row["abs_coefficient"], row["feature"]),
        )
        verify_results_check(
            ordered.feature.tolist() == [row["feature"] for row in expected],
            "Inner ranking order differs",
        )
    diagnostic = pd.DataFrame(top_rows or [], columns=list(required))
    verify_results_check(
        not diagnostic.duplicated(["inner_split", "feature"]).any(),
        "Diagnostic feature repeated within inner fit",
    )
    if not diagnostic.empty:
        evidence = frame.set_index(["inner_split", "feature"])
        for item in diagnostic.to_dict("records"):
            key = (item["inner_split"], item["feature"])
            verify_results_check(
                key in evidence.index,
                "Diagnostic top15 feature lacks full importance evidence",
            )
            verify_results_check(
                item["coefficient"] == evidence.loc[key, "coefficient"]
                and item["abs_coefficient"] == evidence.loc[key, "abs_coefficient"],
                "Diagnostic importance differs from full evidence",
            )
    output = []
    for feature, part in frame.groupby("feature"):
        appearances = diagnostic[diagnostic.feature.eq(feature)]
        positive, negative, zero = (
            int(part.coefficient.gt(0).sum()),
            int(part.coefficient.lt(0).sum()),
            int(part.coefficient.eq(0).sum()),
        )
        output.append(
            {
                "feature": feature,
                "eligible_count": len(part),
                "eligibility_frequency": len(part) / n_fits,
                "selected_count": len(appearances),
                "selection_frequency": len(appearances) / n_fits,
                "mean_coefficient": float(part.coefficient.mean()),
                "median_coefficient": float(part.coefficient.median()),
                "mean_abs_coefficient": float(part.abs_coefficient.mean()),
                "max_abs_coefficient": float(part.abs_coefficient.max()),
                "mean_rank": float(part.feature_rank.mean()),
                "best_rank": int(part.feature_rank.min()),
                "positive_count": positive,
                "negative_count": negative,
                "zero_count": zero,
                "dominant_sign": "zero"
                if zero == len(part)
                else "positive"
                if positive >= negative
                else "negative",
                "sign_stability": max(positive, negative, zero) / len(part),
                "mean_abs_importance_among_top15": float(
                    appearances.abs_coefficient.mean()
                )
                if len(appearances)
                else None,
            }
        )
    output.sort(key=lambda row: (-row["mean_abs_coefficient"], row["feature"]))
    for index, item in enumerate(output, 1):
        item["aggregated_rank"] = index
    return output


def verify_zero_policy(rows, algorithm, tolerance=1e-6):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    if algorithm == "logistic":
        verify_results_check(
            frame.abs_coefficient.gt(tolerance).all(),
            "LR top15 includes a coefficient below original cutoff",
        )
        verify_results_check(
            np.allclose(
                frame.abs_coefficient, np.abs(frame.coefficient), atol=0, rtol=0
            ),
            "LR absolute importance differs from coefficient",
        )
    else:
        verify_results_check(algorithm == "xgboost", "Unrecognized ranking algorithm")
        # Zero-SHAP features are permitted in the original top15 rule.
        verify_results_check(
            frame.abs_coefficient.ge(0).all(), "Negative mean absolute SHAP"
        )


def verify_results_select_representatives(table):
    """Outer-performance selection is deliberately exploratory, never nested."""
    table = table.copy()
    if "candidate_label" in table:
        table["label"] = table.candidate_label
    if "status" in table and "complete" not in table:
        table["complete"] = table.status.eq("complete")
    required = {
        "modality",
        "algorithm",
        "requested_k",
        "candidate_id",
        "label",
        "complete",
        *VERIFY_RESULTS_METRICS,
    }
    verify_results_check(
        required.issubset(table), "Candidate performance columns are missing"
    )
    verify_results_check(
        not table.duplicated(["modality", "candidate_id"]).any(),
        "Candidate registry has duplicate identities",
    )
    available = table[table.complete.map(explicit_bool)].copy()
    verify_results_check(
        np.isfinite(available[list(VERIFY_RESULTS_METRICS)]).all().all(),
        "Complete candidate has nonfinite metrics",
    )
    verify_results_check(
        table.loc[~table.complete.map(explicit_bool), list(VERIFY_RESULTS_METRICS)]
        .isna()
        .all()
        .all(),
        "Incomplete candidate has reportable performance",
    )
    return available.sort_values(
        [
            "modality",
            "algorithm",
            "requested_k",
            "roc_auc",
            "average_precision",
            "brier",
            "label",
        ],
        ascending=[True, True, True, False, False, True, True],
        kind="stable",
    ).drop_duplicates(["modality", "algorithm", "requested_k"])


def verify_preprocessor(processor, X_train, algorithm, config, apply_filters=True):
    """Reproduce preprocessing numerically from training rows, without fitting models."""
    values = X_train.to_numpy(float)
    verify_results_check(
        processor.feature_names_in == list(X_train.columns),
        "Preprocessor input feature order differs",
    )
    verify_results_check(
        processor.derived_features == config.get("derived_features", {}),
        "Derived-feature rule differs",
    )
    if config.get("missing_data_policy") == "fixed_completed_mice":
        verify_results_check(
            np.isfinite(values).all(),
            "Completed-MICE training inputs contain missing/nonfinite values",
        )
        verify_results_check(
            processor.imputer is None
            and processor.metadata.get("imputation_fitted") is False,
            "Completed-MICE preprocessing fitted an imputer",
        )
        verify_results_check(
            processor.metadata.get("missing_data_policy") == "fixed_completed_mice"
            and processor.metadata.get("completed_input_values_preserved") is True
            and processor.metadata.get("derived_training_imputation_counts") == {},
            "Completed-MICE preprocessing did not preserve fixed completed values",
        )
        filled = values.copy()
    else:
        medians = np.nanmedian(values, axis=0)
        medians[np.isnan(medians)] = 0
        verify_results_check(
            np.allclose(medians, processor.imputer.statistics_, atol=1e-12, rtol=1e-12),
            "Imputer differs from outer-training medians",
        )
        filled = np.where(np.isnan(values), medians, values)
        for name, rule in config.get("derived_features", {}).items():
            if name not in X_train.columns:
                continue
            t, n, d = [
                X_train.columns.get_loc(key)
                for key in (name, rule["numerator"], rule["denominator"])
            ]
            missing = np.isnan(values[:, t]) & (filled[:, d] > 0)
            filled[missing, t] = filled[missing, n] / filled[missing, d]
    variance = filled.var(axis=0)
    varying = np.flatnonzero(
        (variance >= config["variance_threshold"]) & (variance > 0)
    )
    correlations = (
        np.abs(np.corrcoef(filled[:, varying], rowvar=False))
        if len(varying) > 1
        else None
    )
    retained = []
    for position in range(len(varying)):
        if not retained or np.all(
            correlations[position, retained] < config["correlation_threshold"]
        ):
            retained.append(position)
    expected = varying[retained] if apply_filters else np.arange(X_train.shape[1])
    verify_results_check(
        np.array_equal(processor.retained_indices, expected),
        "Training filter order or threshold differs",
    )
    verify_results_check(
        processor.feature_names == list(X_train.columns[expected]),
        "Retained feature names differ",
    )
    if algorithm == "logistic":
        verify_results_check(
            processor.scaler is not None, "Logistic preprocessing lacks scaling"
        )
        verify_results_check(
            np.allclose(
                processor.scaler.mean_,
                filled[:, expected].mean(0),
                atol=1e-12,
                rtol=1e-12,
            )
            and np.allclose(
                processor.scaler.var_,
                filled[:, expected].var(0),
                atol=1e-12,
                rtol=1e-12,
            ),
            "Scaler was not fitted on outer-training rows",
        )
    else:
        verify_results_check(
            processor.scaler is None,
            "XGBoost preprocessing unexpectedly scales predictors",
        )
    transformed = processor.transform(X_train)
    expected_values = filled[:, expected]
    if processor.scaler is not None:
        expected_values = (
            expected_values - processor.scaler.mean_
        ) / processor.scaler.scale_
    verify_results_check(
        np.allclose(transformed, expected_values, atol=1e-12, rtol=1e-12),
        "Preprocessor transform differs from independent completed-value filtering/scaling",
    )
    return transformed


def expected_candidates(config, modality, feature_count):
    """Derive exact candidate identities independently from the frozen protocol."""
    maximum = min(15, feature_count)
    result = {}
    for algorithm in ("logistic", "xgboost"):
        modes = VERIFY_RESULTS_REFIT_MODES if algorithm == "logistic" else ("standard",)
        for selector_id, parameters in enumerate(config[algorithm + "_grid"]):
            for k in range(1, maximum + 1):
                for mode in modes:
                    identity = f"{algorithm}_s{selector_id:02d}_k{k:02d}_{mode}"
                    result[identity] = dict(
                        modality=modality,
                        candidate_id=identity,
                        algorithm=algorithm,
                        selector_id=f"{algorithm}_s{selector_id:02d}",
                        selector_index=selector_id,
                        requested_k=k,
                        refit_mode=mode,
                        selector_parameters=parameters,
                    )
    return result


def verify_candidate_identity(record, expected):
    for key in (
        "modality",
        "candidate_id",
        "algorithm",
        "selector_id",
        "requested_k",
        "refit_mode",
    ):
        verify_results_check(
            record[key] == expected[key], f"Candidate identity differs: {key}"
        )
    verify_results_check(
        record["selector_parameters"] == expected["selector_parameters"],
        "Selector parameters differ from grid",
    )
    forbidden = {
        "probability_calibrated",
        "threshold_raw",
        "threshold_calibrated",
        "calibrator",
        "selection_fallback_used",
        "selected_k",
    }
    verify_results_check(
        not forbidden.intersection(record),
        "Fixed-k record reuses adaptive/calibrated output",
    )


def verify_fixed_prefix(record, ranked_features):
    requested = int(record["requested_k"])
    if record["status"] == "complete":
        verify_results_check(
            len(ranked_features) >= requested,
            "Complete candidate has an insufficient feature ranking",
        )
        verify_results_check(
            record["effective_k"] == requested,
            "Fixed-k candidate silently shrank its feature count",
        )
        verify_results_check(
            record["selected_features"] == ranked_features[:requested],
            "Selected features differ from the exact aggregated ranking prefix",
        )
    verify_results_check(
        len(record["selected_features"]) == len(set(record["selected_features"])),
        "A fixed-k subset contains duplicate features",
    )


def candidate_registry(statuses, predictions, datasets, splits):
    """All candidates remain visible; partial fits never receive aggregate metrics."""
    verify_results_check(
        not statuses.duplicated(["modality", "candidate_id", "outer_split"]).any(),
        "Duplicate candidate-fold status",
    )
    verify_results_check(
        set(statuses.status).issubset({"complete", "unavailable"}), "Unknown fit status"
    )
    groups = {
        key: group
        for key, group in predictions.groupby(["modality", "candidate_id"], sort=False)
    }
    output = []
    for (modality, identity), group in statuses.groupby(
        ["modality", "candidate_id"], sort=True
    ):
        verify_results_check(
            len(group) == 25 and set(group.outer_split) == set(range(25)),
            "Candidate status coverage is incomplete",
        )
        for key in ("algorithm", "selector_id", "requested_k", "refit_mode"):
            verify_results_check(
                group[key].nunique() == 1,
                f"Candidate identity changes between folds: {key}",
            )
        part = groups.pop((modality, identity), predictions.iloc[:0])
        successful = set(group.loc[group.status.eq("complete"), "outer_split"])
        verify_results_check(
            set(part.outer_split) == successful,
            "Predictions exist for failed fits or miss successful fits",
        )
        verify_results_check(
            len(part) == len(successful) * 20,
            "Successful fit does not provide exactly 20 held-out predictions",
        )
        record = {
            key: group.iloc[0][key]
            for key in (
                "modality",
                "candidate_id",
                "algorithm",
                "selector_id",
                "requested_k",
                "refit_mode",
            )
        }
        record["candidate_label"] = group.iloc[0].get("candidate_label", identity)
        record.update(
            complete=len(successful) == 25,
            completed_folds=len(successful),
            prediction_rows=len(part),
            **{metric: np.nan for metric in VERIFY_RESULTS_METRICS},
        )
        if record["complete"]:
            dataset = datasets[modality]
            patient = complete_candidate_predictions(
                part, dataset["patient_ids"], dataset["y"], splits, identity
            )
            record.update(independent_metrics(patient))
        output.append(record)
    verify_results_check(not groups, "Predictions have no candidate status records")
    return pd.DataFrame(output)


def independent_inner_retention(X_train, config):
    """Reconstruct eligible predictor names from training rows without model fitting."""
    values = X_train.to_numpy(float)
    completed = config.get("missing_data_policy") == "fixed_completed_mice"
    if completed:
        verify_results_check(
            np.isfinite(values).all(),
            "Completed-MICE inner inputs contain missing/nonfinite values",
        )
        filled = values.copy()
    else:
        medians = np.nanmedian(values, axis=0)
        medians[np.isnan(medians)] = 0.0
        filled = np.where(np.isnan(values), medians, values)
        for name, rule in config.get("derived_features", {}).items():
            if name not in X_train.columns:
                continue
            target, numerator, denominator = [
                X_train.columns.get_loc(key)
                for key in (name, rule["numerator"], rule["denominator"])
            ]
            missing = np.isnan(values[:, target]) & (filled[:, denominator] > 0)
            filled[missing, target] = (
                filled[missing, numerator] / filled[missing, denominator]
            )
    variance = filled.var(axis=0)
    varying = np.flatnonzero(
        (variance >= config["variance_threshold"]) & (variance > 0)
    )
    correlations = (
        np.abs(np.corrcoef(filled[:, varying], rowvar=False))
        if len(varying) > 1
        else None
    )
    retained = []
    for index in range(len(varying)):
        if not retained or np.all(
            correlations[index, retained] < config["correlation_threshold"]
        ):
            retained.append(index)
    result = dict(
        retained_features=X_train.columns[varying[retained]].tolist(),
        n_input_features=X_train.shape[1],
        n_after_variance=len(varying),
        n_after_correlation=len(retained),
        missing_training_values=int(np.isnan(values).sum()),
    )
    if completed:
        result.update(
            missing_data_policy="fixed_completed_mice",
            imputation_fitted=False,
            completed_input_values_preserved=True,
            derived_training_imputation_counts={},
        )
    return result


def verify_ranking_record(
    record, dataset, train, outer_index, config, preprocessing_cache=None
):
    algorithm = record["algorithm"]
    verify_results_check(
        record["aggregation_definition"]
        == "mean_abs_across_eligible_fits_desc,feature_name_asc",
        "Selector declares a different aggregation rule",
    )
    verify_results_check(
        record["frequency_role"] == "descriptive_only_not_selection_or_tiebreak",
        "Frequency is not exclusively descriptive",
    )
    verify_results_check(
        record["missing_importance_policy"]
        == "filtered_predictor_unavailable_not_zero;true_fitted_zeros_included",
        "Selector importance denominator differs",
    )
    selector_id = int(record["selector_index"])
    verify_results_check(
        record["selector_id"] == f"{algorithm}_s{selector_id:02d}",
        "Ranking selector identity differs",
    )
    verify_results_check(
        record["selector_parameters"] == config[algorithm + "_grid"][selector_id],
        "Ranking selector parameters differ from protocol",
    )
    X, y, ids = (
        dataset["X"].iloc[train],
        dataset["y"][train],
        dataset["patient_ids"][train],
    )
    partitions = list(
        RepeatedStratifiedKFold(
            n_splits=5, n_repeats=5, random_state=config["seed"] + 1001 + outer_index
        ).split(np.zeros(len(y)), y)
    )
    fits = record["inner_fits"]
    verify_results_check(
        len(fits) == 25 and [row["inner_split"] for row in fits] == list(range(25)),
        "Ranking does not contain all25 original inner partitions",
    )
    rows, top_rows = [], []
    preprocessing_cache = {} if preprocessing_cache is None else preprocessing_cache
    for fit, (inner_train, inner_valid) in zip(fits, partitions):
        verify_results_check(
            fit["partition_seed"] == config["seed"] + 1001 + outer_index,
            "Ranking partition seed differs from original workflow",
        )
        verify_results_check(
            fit["seed"]
            == config["seed"] + 7919 + outer_index * 1009 + fit["inner_split"] * 101,
            "Selector estimator seed differs from declared corrected convention",
        )
        verify_results_check(
            fit["training_ids"] == ids[inner_train].tolist()
            and fit["validation_ids"] == ids[inner_valid].tolist(),
            "Ranking membership differs from original inner seed or includes outer evaluation",
        )
        verify_results_check(
            fit["training_n"] == len(inner_train)
            and fit["training_events"] == int(y[inner_train].sum()),
            "Inner training size/events differ",
        )
        verify_results_check(
            set(fit["training_ids"]).isdisjoint(fit["validation_ids"]),
            "Inner training/validation overlap",
        )
        index = fit["inner_split"]
        if index not in preprocessing_cache:
            preprocessing_cache[index] = independent_inner_retention(
                X.iloc[inner_train], config
            )
        expected_preprocessing = preprocessing_cache[index]
        for key, expected_value in expected_preprocessing.items():
            verify_results_check(
                fit["preprocessing"][key] == expected_value,
                f"Inner preprocessing is not derived from its training rows: {key}",
            )
        verify_results_check(
            fit["preprocessing"]["scaled"] == (algorithm == "logistic"),
            "Ranking scaling differs from the algorithm-specific rule",
        )
        verify_results_check(
            "feature_importances" in fit, "Full eligible importance evidence is missing"
        )
        full = fit["feature_importances"]
        if full or fit["status"] == "complete":
            verify_results_check(
                {item["feature"] for item in full}
                == set(expected_preprocessing["retained_features"])
                and len(full) == len(expected_preprocessing["retained_features"]),
                "Full importance evidence omits an eligible predictor or includes a filtered predictor",
            )
        for item in full:
            verify_results_check(
                np.isfinite(item["coefficient"])
                and np.isfinite(item["abs_coefficient"])
                and item["abs_coefficient"] >= 0,
                "Invalid full eligible importance",
            )
            if algorithm == "logistic":
                verify_results_check(
                    item["abs_coefficient"] == abs(item["coefficient"]),
                    "Full LR importance differs from absolute standardized coefficient",
                )
            else:
                verify_results_check(
                    abs(item["coefficient"]) <= item["abs_coefficient"] + 1e-12,
                    "Mean SHAP magnitude is smaller than the absolute signed mean",
                )
            rows.append(dict(item, inner_split=index))
        expected_top = sorted(
            (
                item
                for item in full
                if algorithm != "logistic"
                or item["abs_coefficient"] > config["ranking_zero_tolerance"]
            ),
            key=lambda item: (-item["abs_coefficient"], item["feature"]),
        )[:15]
        expected_top = [
            dict(item, feature_rank=rank) for rank, item in enumerate(expected_top, 1)
        ]
        verify_results_check(
            fit["top_features"] == expected_top,
            "Diagnostic top15 differs from full importance evidence",
        )
        top_rows.extend(dict(item, inner_split=index) for item in fit["top_features"])
        if fit["status"] == "complete":
            verify_results_check(
                not fit["warnings"], "A successful ranking fit has suppressed warnings"
            )
    verify_zero_policy(top_rows, algorithm, config["ranking_zero_tolerance"])
    expected = independent_ranking(rows, top_rows=top_rows)
    actual = record["aggregate_features"]
    verify_results_check(
        [row["feature"] for row in actual] == [row["feature"] for row in expected],
        "Aggregated ranking order differs from mean-absolute-importance/name rule",
    )
    for saved, calculated in zip(actual, expected):
        for key, value in calculated.items():
            if isinstance(value, (int, float)):
                verify_results_check(
                    np.isclose(saved[key], value, atol=1e-12, rtol=1e-12),
                    f"Aggregated ranking statistic differs: {key}",
                )
            else:
                verify_results_check(
                    saved[key] == value, f"Aggregated ranking statistic differs: {key}"
                )
    eligible = [
        row
        for row in expected
        if algorithm != "logistic"
        or row["mean_abs_coefficient"] > config["ranking_zero_tolerance"]
    ]
    verify_results_check(
        record["ranked_features"] == [row["feature"] for row in eligible[:15]],
        "Final top15 ranking differs from eligible mean-importance aggregate",
    )
    verify_results_check(
        set(record["ranked_features"]).issubset(X.columns),
        "Ranking contains absent predictors",
    )
    if record["status"] == "complete":
        verify_results_check(
            all(fit["status"] == "complete" for fit in fits),
            "Available selector contains failed inner fit",
        )
    return record["ranked_features"]


def verify_saved_model(
    artifact, record, processor, X, y_train, training_values, test, config
):
    model, selected = (
        artifact["model"],
        np.asarray(artifact["selected_indices"], dtype=int),
    )
    verify_results_check(
        artifact["candidate_id"] == record["candidate_id"]
        and artifact["algorithm"] == record["algorithm"],
        "Saved model belongs to a different candidate",
    )
    verify_results_check(
        [processor.feature_names[i] for i in selected]
        == record["selected_features"]
        == artifact["selected_features"],
        "Saved model subset differs from fixed prefix",
    )
    verify_results_check(
        len(selected) == record["requested_k"] and len(set(selected)) == len(selected),
        "Saved model feature count differs from fixed k",
    )
    actual = model.get_params()
    for key, value in record["final_parameters"].items():
        verify_results_check(
            base.stable_hash(actual[key]) == base.stable_hash(value),
            f"Saved model configuration differs from record: {key}",
        )
    algorithm, params, mode = (
        record["algorithm"],
        record["selector_parameters"],
        record["refit_mode"],
    )
    if algorithm == "logistic":
        specification = base.logistic_estimation_spec(params, y_train, config)
        adapted = dict(
            record,
            path="compact",
            selector_logistic_estimation=specification,
            final_refit_diagnostics=record["eligibility"],
        )
        verify_final_logistic(
            model, adapted, params, training_values[:, selected], y_train, config
        )
    else:
        verify_results_check(
            mode == "standard"
            and all(actual[key] == value for key, value in params.items()),
            "XGBoost final parameters differ from its paired selector grid",
        )
        verify_results_check(
            actual["n_jobs"] == 1
            and actual["tree_method"] == "hist"
            and actual["device"] == config["device"],
            "XGBoost execution settings differ",
        )
        verify_results_check(
            actual["scale_pos_weight"]
            == (len(y_train) - y_train.sum()) / y_train.sum(),
            "XGBoost training class weight differs",
        )
    probabilities = model.predict_proba(processor.transform(X.iloc[test])[:, selected])[
        :, 1
    ]
    verify_results_check(
        np.isfinite(probabilities).all()
        and ((probabilities >= 0) & (probabilities <= 1)).all(),
        "Saved model produces invalid probabilities",
    )
    return probabilities


def verify_checkpoint(root, modality, index, dataset, train, test, config):
    folder = root / "results/checkpoints" / modality / f"outer_{index:03d}"
    manifest = verify_results_read_json(folder / "manifest.json")
    identity = manifest["identity"]
    verify_results_check(
        manifest["status"] == "complete", "Checkpoint has not completed"
    )
    expected = dict(
        engine_sha256=verify_results_sha256(root / "code/prediction_model.py"),
        utility_engine_sha256=verify_results_sha256(root / "code/prediction_model.py"),
        config_hash=base.stable_hash(config),
        input_hash=dataset["input_hash"],
        split_hash=base.stable_hash(
            {"train": list(map(int, train)), "test": list(map(int, test))}
        ),
        modality=modality,
        outer_split=index,
        repeat=index // 5,
        fold=index % 5,
    )
    for key, value in expected.items():
        verify_results_check(
            identity[key] == value, f"Checkpoint identity differs: {key}"
        )
    files = {
        str(folder / filename): value
        for filename, value in manifest["output_hashes"].items()
    }
    verify_results_check(
        set(manifest["output_hashes"])
        == {
            "candidates.json",
            "candidate_statuses.csv",
            "rankings.json",
            "predictions.csv",
            "models.joblib",
        },
        "Checkpoint output set differs",
    )
    assert_hashes(files)
    records, rankings = (
        verify_results_read_json(folder / "candidates.json"),
        verify_results_read_json(folder / "rankings.json"),
    )
    predictions = verify_results_read_csv(folder / "predictions.csv")
    verify_results_check(
        set(predictions)
        == {
            "patient_id",
            "y",
            "modality",
            "candidate_id",
            "algorithm",
            "selector_id",
            "requested_k",
            "effective_k",
            "refit_mode",
            "outer_split",
            "repeat",
            "fold",
            "probability_raw",
        },
        "Fixed-k predictions contain absent or reused adaptive outputs",
    )
    candidates = expected_candidates(config, modality, dataset["X"].shape[1])
    verify_results_check(
        len(records) == len(candidates)
        and {row["candidate_id"] for row in records} == set(candidates),
        "Checkpoint fixed candidate grid is incomplete or duplicated",
    )
    ranking_keys = {
        (a, i) for a in ("logistic", "xgboost") for i in range(len(config[a + "_grid"]))
    }
    verify_results_check(
        len(rankings) == len(ranking_keys)
        and {(row["algorithm"], row["selector_index"]) for row in rankings}
        == ranking_keys,
        "Checkpoint selector ranking coverage differs",
    )
    rankings_by_id = {row["selector_id"]: row for row in rankings}
    preprocessing_cache = {}
    for ranking in rankings:
        verify_ranking_record(
            ranking, dataset, train, index, config, preprocessing_cache
        )
    bundle = joblib.load(folder / "models.joblib")
    X, y, ids = dataset["X"], dataset["y"], dataset["patient_ids"]
    verify_results_check(
        set(bundle["preprocessors"]) == {"logistic", "xgboost"},
        "Outer preprocessor coverage differs",
    )
    transformed = {
        algorithm: verify_preprocessor(
            processor, X.iloc[train], algorithm, config, False
        )
        for algorithm, processor in bundle["preprocessors"].items()
    }
    prediction_groups = {
        key: part for key, part in predictions.groupby("candidate_id", sort=False)
    }
    complete = set()
    for record in records:
        key, algorithm = record["candidate_id"], record["algorithm"]
        verify_candidate_identity(record, candidates[key])
        verify_results_check(
            record["selector_index"] == candidates[key]["selector_index"],
            "Selector numeric index differs",
        )
        verify_results_check(
            (record["outer_split"], record["repeat"], record["fold"])
            == (index, index // 5, index % 5),
            "Candidate split metadata differs",
        )
        verify_results_check(
            record["training_ids"] == ids[train].tolist()
            and record["evaluation_ids"] == ids[test].tolist(),
            "Candidate training or evaluation membership differs",
        )
        verify_results_check(
            record["training_n"] == len(train)
            and record["training_events"] == int(y[train].sum()),
            "Candidate training counts differ",
        )
        ranking = rankings_by_id[record["selector_id"]]
        verify_fixed_prefix(record, ranking["ranked_features"])
        part = prediction_groups.pop(key, predictions.iloc[:0])
        if record["status"] == "unavailable":
            verify_results_check(
                part.empty and key not in bundle["models"],
                "Unavailable fit has predictions or saved model",
            )
            reason = record["reason"]
            if reason == "selector_unavailable":
                verify_results_check(
                    ranking["status"] == "unavailable",
                    "Unavailable selector reason is unsupported",
                )
            elif reason == "insufficient_ranked_features":
                verify_results_check(
                    len(ranking["ranked_features"]) < record["requested_k"],
                    "Insufficient prefix reason is unsupported",
                )
            else:
                verify_results_check(
                    record["eligibility"]
                    and not explicit_bool(record["eligibility"]["eligible"]),
                    "Unavailable fit lacks a failed eligibility check",
                )
                if record["refit_mode"].startswith("unpenalized_"):
                    verify_fit_diagnostic(record["eligibility"], config)
            continue
        verify_results_check(
            record["status"] == "complete" and ranking["status"] == "complete",
            "Unknown or unsupported fit status",
        )
        verify_results_check(
            not record["warnings"] and explicit_bool(record["eligibility"]["eligible"]),
            "Complete fit has warnings or failed eligibility",
        )
        verify_results_check(
            record["reason"] == "passed", "Complete fit has a failure reason"
        )
        complete.add(key)
        verify_results_check(
            part.patient_id.tolist() == ids[test].tolist()
            and np.array_equal(part.y, y[test]),
            "Held-out prediction IDs/outcomes differ",
        )
        for column in (
            "modality",
            "algorithm",
            "selector_id",
            "requested_k",
            "effective_k",
            "refit_mode",
            "outer_split",
            "repeat",
            "fold",
        ):
            verify_results_check(
                part[column].eq(record[column]).all(),
                f"Prediction metadata differs: {column}",
            )
        reproduced = verify_saved_model(
            bundle["models"][key],
            record,
            bundle["preprocessors"][algorithm],
            X,
            y[train],
            transformed[algorithm],
            test,
            config,
        )
        verify_results_check(
            np.allclose(reproduced, part.probability_raw, atol=1e-12, rtol=1e-12),
            "Saved model does not reproduce held-out predictions",
        )
    verify_results_check(
        not prediction_groups and set(bundle["models"]) == complete,
        "Saved model or prediction has no eligible candidate",
    )
    status = verify_results_read_csv(folder / "candidate_statuses.csv")
    verify_results_check(
        status.candidate_id.tolist() == [row["candidate_id"] for row in records],
        "CSV candidate identities differ from JSON",
    )
    for row, saved in zip(records, status.to_dict("records")):
        for key, value in row.items():
            actual = saved[key]
            if isinstance(value, (dict, list)):
                verify_results_check(
                    json.loads(actual) == value,
                    f"CSV/JSON candidate metadata differs: {key}",
                )
            elif value is None:
                verify_results_check(
                    pd.isna(actual), f"CSV null metadata differs: {key}"
                )
            else:
                verify_results_check(
                    actual == value, f"CSV/JSON candidate value differs: {key}"
                )
    return dict(
        records=records,
        predictions=predictions,
        statuses=status,
        model_count=len(complete),
        ranking_fits=sum(len(row["inner_fits"]) for row in rankings),
        checkpoint_manifest_sha256=verify_results_sha256(folder / "manifest.json"),
    )


def checkpoint_task(arguments):
    return verify_checkpoint(*arguments)


def checkpoint_results(tasks, workers=1):
    """Independent checkpoints may be checked concurrently; retain canonical ordering."""
    if workers == 1:
        yield from map(checkpoint_task, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            yield from executor.map(checkpoint_task, tasks, chunksize=1)


def verify_controls(root, config, datasets, splits):
    manifest_path = root / "results/all_feature_control_manifest.json"
    manifest = verify_results_read_json(manifest_path)
    files = {
        manifest[key]: manifest[key + "_sha256"]
        for key in (
            "source_predictions",
            "imported_predictions",
            "source_selections",
            "imported_selections",
        )
    }
    assert_hashes(files)
    verify_results_check(
        Path(manifest["source_revision"]).samefile(
            root / config["control_reference_revision"]
        ),
        "Control source revision differs from protocol",
    )
    original = pd.read_csv(
        manifest["source_predictions"], dtype=str, keep_default_na=False
    )
    imported = pd.read_csv(
        manifest["imported_predictions"], dtype=str, keep_default_na=False
    )
    original = original[original.path.eq("all_features")].reset_index(drop=True)
    pd.testing.assert_frame_equal(imported, original, check_exact=True)
    selections = verify_results_read_json(manifest["imported_selections"])
    verify_results_check(
        selections
        == [
            row
            for row in verify_results_read_json(manifest["source_selections"])
            if row["path"] == "all_features"
        ],
        "Control selection objects differ",
    )
    frame = verify_results_read_csv(manifest["imported_predictions"])
    procedures = {
        (name, algorithm)
        for name in config["modalities"]
        for algorithm in config["algorithms"]
    }
    verify_results_check(
        len(frame) == 7000 and len(selections) == 350,
        "Control row/fit coverage differs",
    )
    verify_results_check(
        set(map(tuple, frame[["modality", "algorithm"]].drop_duplicates().to_numpy()))
        == procedures,
        "Control procedure coverage differs",
    )
    metrics = []
    for (modality, algorithm), group in frame.groupby(["modality", "algorithm"]):
        data = datasets[modality]
        patient = complete_candidate_predictions(
            group.assign(candidate_id="control"),
            data["patient_ids"],
            data["y"],
            splits,
            "control",
        )
        metrics.append(
            dict(modality=modality, algorithm=algorithm, **independent_metrics(patient))
        )
    refit_verification = {}
    if config.get("missing_data_policy") == "fixed_completed_mice":
        verify_results_check(
            manifest.get("provenance_kind") == "newly_refitted_completed_mice"
            and manifest.get("missing_data_policy") == "fixed_completed_mice",
            "Completed-MICE controls were imported from an older analysis",
        )
        source_root = Path(manifest["source_revision"])
        verify_results_check(
            source_root.samefile(root / "all_feature_controls"),
            "Control source is not the current original-MICE revision",
        )
        control_config = verify_results_read_json(source_root / "protocol.json")
        verify_results_check(
            control_config["paths"] == ["all_features"]
            and control_config["inner_folds"] == 5
            and control_config["inner_repeats"] == 1
            and control_config.get("missing_data_policy") == "fixed_completed_mice",
            "Rerun all-feature control protocol differs",
        )
        verify_results_check(
            control_config["modalities"] == config["modalities"]
            and control_config["logistic_grid"] == config["logistic_grid"]
            and control_config["xgboost_grid"] == config["xgboost_grid"],
            "Control data or tuning grids differ from the declared primary sources",
        )
        verify_results_check(
            manifest["source_engine_sha256"]
            == verify_results_sha256(root / "code/prediction_model.py")
            and manifest["source_protocol_sha256"]
            == verify_results_sha256(source_root / "protocol.json"),
            "Refitted control engine or protocol differs",
        )
        selection_lookup = {
            (row["modality"], row["algorithm"], row["outer_split"]): row
            for row in selections
        }
        verified_models = verified_inner = 0
        for modality, data in datasets.items():
            X, y, ids = data["X"], data["y"], data["patient_ids"]
            for index, (train, test) in enumerate(splits):
                checkpoint = (
                    source_root
                    / "results/checkpoints"
                    / modality
                    / f"outer_{index:03d}"
                )
                saved_manifest = verify_results_read_json(checkpoint / "manifest.json")
                identity = saved_manifest["identity"]
                verify_results_check(
                    saved_manifest["status"] == "complete"
                    and identity["input_hash"] == data["input_hash"]
                    and identity["config_hash"] == base.stable_hash(control_config)
                    and identity["engine_sha256"]
                    == verify_results_sha256(root / "code/prediction_model.py"),
                    "Refitted control checkpoint identity differs",
                )
                assert_hashes(
                    {
                        str(checkpoint / name): value
                        for name, value in saved_manifest["output_hashes"].items()
                    }
                )
                files[str(checkpoint / "manifest.json")] = verify_results_sha256(
                    checkpoint / "manifest.json"
                )
                inner = verify_results_read_json(
                    checkpoint / "inner_preprocessing.json"
                )
                partitions = list(
                    RepeatedStratifiedKFold(
                        n_splits=5,
                        n_repeats=1,
                        random_state=config["seed"] + 7919 + index * 1009,
                    ).split(np.zeros(len(train)), y[train])
                )
                expected_inner = [
                    independent_inner_retention(X.iloc[train].iloc[it], control_config)
                    for it, _ in partitions
                ]
                for algorithm in config["algorithms"]:
                    record = selection_lookup[(modality, algorithm, index)]
                    verify_results_check(
                        record["training_ids"] == ids[train].tolist()
                        and record["evaluation_ids"] == ids[test].tolist(),
                        "Refitted control outer membership differs",
                    )
                    verify_results_check(
                        len(inner[algorithm]) == 5,
                        "Refitted control inner coverage differs",
                    )
                    for saved, expected in zip(inner[algorithm], expected_inner):
                        for key, value in expected.items():
                            verify_results_check(
                                saved[key] == value,
                                f"Refitted control inner preprocessing differs: {key}",
                            )
                        verified_inner += 1
                    artifact = joblib.load(
                        checkpoint / f"{algorithm}_all_features.joblib"
                    )
                    processor = artifact["preprocessor"]
                    verify_preprocessor(
                        processor,
                        X.iloc[train],
                        algorithm,
                        control_config,
                        apply_filters=True,
                    )
                    selected = np.asarray(artifact["selected_indices"], int)
                    verify_results_check(
                        np.array_equal(
                            selected, np.arange(len(processor.feature_names))
                        ),
                        "All-feature control omits a retained feature",
                    )
                    verify_results_check(
                        record["selected_features"] == processor.feature_names,
                        "Refitted control feature names differ",
                    )
                    probabilities = artifact["model"].predict_proba(
                        processor.transform(X.iloc[test])[:, selected]
                    )[:, 1]
                    saved = (
                        frame[
                            (frame.modality == modality)
                            & (frame.algorithm == algorithm)
                            & (frame.outer_split == index)
                        ]
                        .set_index("patient_id")
                        .loc[ids[test]]
                    )
                    verify_results_check(
                        np.allclose(
                            probabilities, saved.probability_raw, atol=1e-12, rtol=1e-12
                        ),
                        "Refitted control saved model does not reproduce held-out predictions",
                    )
                    verified_models += 1
        files[str(source_root / "protocol.json")] = verify_results_sha256(
            source_root / "protocol.json"
        )
        refit_verification = dict(
            refit_provenance="newly_refitted_completed_mice",
            reproduced_models=verified_models,
            independently_verified_inner_preprocessors=verified_inner,
            no_inner_or_outer_imputer_fitted=True,
        )
    return dict(
        procedures=14,
        outer_fits=350,
        prediction_rows=7000,
        exact_csv_tokens=True,
        exact_selection_objects=True,
        metrics=metrics,
        manifest_sha256=verify_results_sha256(manifest_path),
        source_artifact_sha256=files,
        **refit_verification,
    )


def verify_original_mice_inputs(root, config, datasets, splits):
    """Verify original completions and restrict changes to seven PSA/PSAD pairs."""
    evidence_path = root / "audit/original_mice_inputs.json"
    evidence = verify_results_read_json(evidence_path)
    if evidence.get("preparation_mode") == "portable_publication_inputs":
        from prediction_model import verify_portable_inputs

        return verify_portable_inputs(root, config, datasets)
    verify_results_check(
        evidence["status"] == "verified_original_completed_inputs"
        and evidence["primary_imputation"] == config.get("primary_imputation") == 1,
        "Original-MICE primary completion is not the authorized dataset 1",
    )
    previous = Path(evidence["previous_revision"])
    old_config = base.core_normalize_config(
        verify_results_read_json(previous / "protocol.json")
    )
    old_datasets = base.load_and_validate_data(old_config, previous / "data")
    legacy = verify_fixed_inputs(previous, old_config, old_datasets, splits)
    original = verify_results_read_csv(root / "source/original_clinical.csv").set_index(
        "patient_id"
    )
    old_clinical = verify_results_read_csv(
        previous / "data/Clinical_Only.csv"
    ).set_index("patient_id")
    pd.testing.assert_frame_equal(original, old_clinical, check_exact=True)
    missing = original.PSA_Total.isna()
    verify_results_check(
        missing.sum() == 7
        and original.loc[missing, "y"].sum() == 0
        and original.PSA_Density.isna().equals(missing)
        and set(original.index[missing]) == set(evidence["missing_ids"]),
        "Original missingness or endpoint differs",
    )
    files = {
        str(evidence_path): verify_results_sha256(evidence_path),
        str(root / "source/original_clinical.csv"): verify_results_sha256(
            root / "source/original_clinical.csv"
        ),
    }
    completions = {}
    verify_results_check(
        len(evidence["original_completed_datasets"]) == 5,
        "Five original MICE sources are required",
    )
    for source in evidence["original_completed_datasets"]:
        for path_key in ("original", "copied", "prepared"):
            path = Path(source[path_key])
            digest = source[path_key + "_sha256"]
            verify_results_check(
                verify_results_sha256(path) == digest,
                "Original MICE source hash differs",
            )
            files[str(path)] = digest
        completed = verify_results_read_csv(source["prepared"]).set_index("patient_id")
        verify_results_check(
            completed.index.equals(original.index)
            and completed.columns.equals(original.columns),
            "Prepared MICE patient or feature order differs",
        )
        verify_results_check(
            np.isfinite(completed.to_numpy(float)).all(),
            "Prepared MICE dataset is not complete",
        )
        observed = original.notna()
        verify_results_check(
            np.array_equal(
                original.to_numpy()[observed.to_numpy()],
                completed.to_numpy()[observed.to_numpy()],
            ),
            "Prepared MICE dataset changed an observed value",
        )
        workbook = pd.read_excel(source["copied"], sheet_name="Folds")
        numeric_ids = pd.to_numeric(workbook.Study_ID, errors="coerce")
        workbook = workbook.loc[numeric_ids.notna()].copy()
        workbook.index = (
            numeric_ids[numeric_ids.notna()]
            .astype(int)
            .map(lambda value: f"case{value:03d}")
        )
        verify_results_check(
            workbook.index.is_unique and set(workbook.index) == set(original.index),
            "Original MICE workbook patient identities differ",
        )
        for column in ("PSA_Total", "PSA_Density"):
            verify_results_check(
                np.array_equal(
                    completed.loc[missing, column].to_numpy(),
                    workbook.loc[original.index[missing], column].to_numpy(float),
                ),
                "Prepared completion differs from original workbook values",
            )
        verify_results_check(
            np.allclose(
                completed.loc[missing, "PSA_Density"],
                completed.loc[missing, "PSA_Total"]
                / completed.loc[missing, "Prostate_Volume"],
                rtol=0,
                atol=1e-15,
            ),
            "Original imputed PSA density is inconsistent",
        )
        completions[source["imputation"]] = completed
    verify_results_check(
        set(completions) == set(range(1, 6)),
        "Original MICE imputation identities differ",
    )
    verify_results_check(
        len(evidence["files"]) == 9, "Original-MICE input file coverage differs"
    )
    for record in evidence["files"]:
        old_path, new_path = (
            previous / "data" / record["name"],
            root / "data" / record["name"],
        )
        verify_results_check(
            verify_results_sha256(old_path) == record["previous_sha256"]
            and verify_results_sha256(new_path) == record["sha256"],
            "Prepared MICE input file hash differs",
        )
        files[str(old_path)], files[str(new_path)] = (
            record["previous_sha256"],
            record["sha256"],
        )
        if record["changed_cells"] == 0:
            verify_results_check(
                record["previous_sha256"] == record["sha256"],
                "Supposedly unchanged input bytes differ",
            )
            continue
        verify_results_check(
            record["changed_cells"] == 14, "Unexpected number of completed input values"
        )
        old, new = (
            verify_results_read_csv(old_path).set_index("patient_id"),
            verify_results_read_csv(new_path).set_index("patient_id"),
        )
        verify_results_check(
            old.index.equals(new.index) and old.columns.equals(new.columns),
            "Completed feature-table structure differs",
        )
        expected = old.copy()
        for column in ("PSA_Total", "PSA_Density"):
            expected.loc[original.index[missing], column] = completions[1].loc[
                missing, column
            ]
        pd.testing.assert_frame_equal(new, expected, check_exact=True)
    first = next(iter(datasets.values()))
    verify_results_check(
        first["patient_ids"].tolist()
        == next(iter(old_datasets.values()))["patient_ids"].tolist(),
        "Original patient ordering changed",
    )
    for modality, data in datasets.items():
        verify_results_check(
            np.isfinite(data["X"].to_numpy()).all(),
            "Primary completed input contains missing/nonfinite values",
        )
        verify_results_check(
            np.array_equal(data["y"], old_datasets[modality]["y"]),
            "Model endpoint changed",
        )
    verify_results_check(
        config["original_mice"]["completed_data_before_cv"] is True
        and config["original_mice"]["imputation_features"]
        == ["Age", "Prostate_Volume", "csPCa"],
        "Original pre-CV outcome-informed imputation provenance was altered",
    )
    return {
        **legacy,
        "input_file_sha256": {**legacy["input_file_sha256"], **files},
        "clinical_values_and_missingness_unchanged_by_id": False,
        "original_completed_mice_workbooks_verified": 5,
        "observed_values_and_all_deep_features_preserved": True,
        "changed_clinical_cells_per_table": 14,
        "missing_data_policy": "fixed_completed_mice",
        "pre_cv_outcome_informed_imputation": True,
    }


def verify_design(root, config, datasets):
    for key, value in dict(
        seed=42,
        outer_folds=5,
        outer_repeats=5,
        inner_folds=5,
        inner_repeats=5,
        ranking_top_n=15,
        fixed_k_max=15,
        ranking_zero_tolerance=1e-6,
    ).items():
        verify_results_check(config[key] == value, f"Fixed-k protocol differs: {key}")
    verify_results_check(
        config["fixed_k_seed_policy"] == "original_inner_partition_corrected_fit",
        "Inner seed policy differs",
    )
    verify_results_check(
        config["fixed_k_policy"]["ranking_aggregation"]
        == [
            "mean_absolute_importance_across_eligible_fits_descending",
            "feature_name_ascending",
        ],
        "Protocol ranking differs from mean absolute importance with name-only exact ties",
    )
    verify_results_check(
        config["fixed_k_policy"]["frequency_role"]
        == "Descriptive only; never a ranking criterion, tie-break or eligibility threshold",
        "Protocol incorrectly uses frequency for selection",
    )
    verify_results_check(
        tuple(config["compact_logistic_refit_modes"]) == VERIFY_RESULTS_REFIT_MODES,
        "LR final modes differ",
    )
    verify_results_check(
        len(config["logistic_grid"]) == 9 and len(config["xgboost_grid"]) == 6,
        "Selector grid size differs",
    )
    verify_results_check(
        len(datasets) == 7
        and config["paths"] == ["compact"]
        and config["compact_evaluation"] == "fixed_k",
        "Modality/path coverage differs",
    )
    first = next(iter(datasets.values()))
    ids, y = first["patient_ids"], first["y"]
    verify_results_check(
        len(ids) == len(set(ids)) == 100 and int(y.sum()) == 15,
        "Cohort size or outcome count differs",
    )
    splits = list(
        RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(
            np.zeros(100), y
        )
    )
    saved = verify_results_read_json(root / "results/outer_splits.json")
    verify_results_check(len(saved) == 25, "Saved split coverage differs")
    for index, ((train, test), row) in enumerate(zip(splits, saved)):
        verify_results_check(
            (row["outer_split"], row["repeat"], row["fold"])
            == (index, index // 5, index % 5),
            "Saved split indexing differs",
        )
        verify_results_check(
            row["training_ids"] == ids[train].tolist()
            and row["evaluation_ids"] == ids[test].tolist(),
            "Outer split differs from independent reconstruction",
        )
    if config.get("missing_data_policy") == "fixed_completed_mice":
        evidence = verify_original_mice_inputs(root, config, datasets, splits)
        if evidence.get("preparation_mode") == "portable_publication_inputs":
            return splits, {**evidence, "original_method_sources_verified": False}
        original = verify_results_read_json(
            root / "audit/original_method_evidence.json"
        )
        assert_hashes({row["path"]: row["sha256"] for row in original["sources"]})
        return splits, {**evidence, "original_method_sources_verified": True}
    evidence = verify_results_read_json(root / "audit/unchanged_input_files.json")
    files = {}
    for row in evidence["files"]:
        for folder in (root, Path(evidence["previous_revision"])):
            files[str(folder / "data" / row["name"])] = row["sha256"]
    verify_results_check(
        len(evidence["files"]) == 9, "Input file manifest is incomplete"
    )
    assert_hashes(files)
    original = verify_results_read_json(root / "audit/original_method_evidence.json")
    assert_hashes({row["path"]: row["sha256"] for row in original["sources"]})
    fixed_sources = verify_fixed_inputs(root, config, datasets, splits)
    return splits, {
        **fixed_sources,
        "input_file_sha256": {**files, **fixed_sources["input_file_sha256"]},
        "original_method_sources_verified": True,
    }


def independent_delong(y, first, second):
    """Direct Mann-Whitney placements, independent of the reporting midrank code."""
    y = np.asarray(y, int)
    placements = []
    for scores in (first, second):
        scores = np.asarray(scores, float)
        differences = scores[y == 1, None] - scores[None, y == 0]
        concordance = (differences > 0).astype(float) + 0.5 * (differences == 0)
        placements.append(
            (concordance.mean(1), concordance.mean(0), concordance.mean())
        )
    positive_delta = placements[0][0] - placements[1][0]
    negative_delta = placements[0][1] - placements[1][1]
    variance = positive_delta.var(ddof=1) / len(positive_delta) + negative_delta.var(
        ddof=1
    ) / len(negative_delta)
    delta = placements[0][2] - placements[1][2]
    error = np.sqrt(max(variance, 0))
    p_value = (
        float(2 * norm.sf(abs(delta) / error))
        if error > 0
        else (1.0 if delta == 0 else 0.0)
    )
    return dict(delta=float(delta), standard_error=float(error), p_value=p_value)


def independent_feature_composition(statuses, representatives, clinical_names):
    """Count actual fitted predictors; a combined input pool does not imply a combined subset."""
    clinical_names = set(clinical_names)
    selected = statuses.merge(
        representatives[["modality", "candidate_id"]],
        on=["modality", "candidate_id"],
        how="inner",
        validate="many_to_one",
    )
    result = []
    for (modality, identity), part in selected.groupby(["modality", "candidate_id"]):
        verify_results_check(
            len(part) == 25
            and set(part.outer_split) == set(range(25))
            and part.status.eq("complete").all(),
            "Composition requires25 completed outer refits",
        )
        clinical, deep = [], []
        for row in part.itertuples(index=False):
            names = (
                json.loads(row.selected_features)
                if isinstance(row.selected_features, str)
                else row.selected_features
            )
            verify_results_check(
                isinstance(names, list)
                and all(isinstance(name, str) for name in names),
                "Selected feature list is malformed",
            )
            verify_results_check(
                len(names) == len(set(names)) == row.requested_k,
                "Composition feature count differs from fixedk",
            )
            count = sum(name in clinical_names for name in names)
            clinical.append(count)
            deep.append(len(names) - count)
        clinical, deep = np.asarray(clinical), np.asarray(deep)
        result.append(
            dict(
                modality=modality,
                candidate_id=identity,
                n_outer_fits=25,
                clinical_count_min=int(clinical.min()),
                clinical_count_max=int(clinical.max()),
                clinical_count_mean=float(clinical.mean()),
                deep_count_min=int(deep.min()),
                deep_count_max=int(deep.max()),
                deep_count_mean=float(deep.mean()),
                folds_with_both_types=int(((clinical > 0) & (deep > 0)).sum()),
                folds_clinical_only=int((deep == 0).sum()),
                folds_deep_only=int((clinical == 0).sum()),
            )
        )
    verify_results_check(
        len(result) == len(representatives), "Composition omits a representative"
    )
    return pd.DataFrame(result)


def verify_clinical_utility_legends(root, targets):
    """Read actual SVG legend groups and compare their labels with current targets."""
    expected = set()
    for role, pool in (
        ("primary_combined", "Combined"),
        ("primary_clinical", "Clinical"),
    ):
        rows = targets[targets.roles.map(lambda value: role in str(value).split("|"))]
        verify_results_check(
            len(rows) == 1, "Clinical figure has no unique target role: " + role
        )
        row = rows.iloc[0]
        verify_results_check(
            row.algorithm in {"logistic", "xgboost"},
            "Clinical figure has an unknown model algorithm",
        )
        algorithm = "LR" if row.algorithm == "logistic" else "XGBoost"
        expected.add(f"{pool} {algorithm}, k={int(row.requested_k)}")
    verified = {}
    for name, required_legends in (
        ("decision_curve_primary_comparison", 1),
        ("biopsy_deferral_and_missed_cspca", 2),
    ):
        path = Path(root) / "publication/figures" / (name + ".svg")
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        svg = ET.fromstring(path.read_text(encoding="utf-8"), parser=parser)
        found = 0
        for group in svg.iter():
            if (
                not isinstance(group.tag, str)
                or group.tag.rsplit("}", 1)[-1] != "g"
                or not group.attrib.get("id", "").startswith("legend_")
            ):
                continue
            labels = set()
            for element in group.iter():
                if element.tag is ET.Comment:
                    labels.add((element.text or "").strip())
                elif (
                    isinstance(element.tag, str)
                    and element.tag.rsplit("}", 1)[-1] == "text"
                ):
                    labels.add("".join(element.itertext()).strip())
            model_labels = {
                label
                for label in labels
                if label.startswith(("Combined ", "Clinical "))
            }
            if model_labels:
                verify_results_check(
                    model_labels == expected,
                    f"Clinical figure legend differs from current selected models: {name} ({sorted(model_labels)})",
                )
                found += 1
        verify_results_check(
            found == required_legends,
            "Clinical figure is missing its model legend: " + name,
        )
        verified[str(path)] = verify_results_sha256(path)
    return dict(expected_labels=sorted(expected), verified_svg_sha256=verified)


def verify_clinical_utility(root, predictions=None):
    """Verify new diagnostic outputs without importing their implementation."""
    root = Path(root)
    plan = verify_results_read_json(root / "audit/clinical_utility_plan.json")
    verify_results_check(
        plan["no_recalibration_applied"] is True,
        "Clinical assessment changes model probabilities",
    )
    verify_results_check(
        plan["bootstrap_samples"] == 5000, "Clinical assessment bootstrap count differs"
    )
    verify_results_check(
        plan["threshold_grid"] == [i / 100 for i in range(1, 51)]
        and plan["reported_thresholds"] == [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50],
        "Clinical assessment threshold grid changed",
    )
    assert_hashes(
        {
            str(root / path): value
            for path, value in plan["protected_input_sha256"].items()
        }
    )
    tables, curves = root / "publication/tables", root / "publication/curves"
    required = [
        tables / (name + ".csv")
        for name in (
            "clinical_utility_targets",
            "calibration_summary",
            "calibration_repeat_summary",
            "calibration_points",
            "decision_curve_summary",
            "clinical_thresholds",
        )
    ]
    required += [
        curves / (name + ".csv")
        for name in ("calibration_curves", "clinical_utility_predictions")
    ]
    for path in required:
        verify_results_check(
            path.is_file(), f"Clinical assessment output is missing: {path.name}"
        )
    audit_path = root / "audit/clinical_utility_results.json"
    audit = verify_results_read_json(audit_path)
    verify_results_check(
        audit["status"] == "complete_exploratory"
        and audit["prediction_changes"] is False
        and audit["threshold_optimization"] is False
        and audit["externally_validated_thresholds"] is False,
        "Clinical assessment scope or prediction status differs",
    )
    verify_results_check(
        audit["bootstrap_samples"] == plan["bootstrap_samples"]
        and audit["bootstrap_seed"] == plan["bootstrap_seed"],
        "Clinical assessment bootstrap differs from its frozen plan",
    )
    assert_hashes(audit["source_sha256"])
    assert_hashes(audit["output_sha256"])
    verify_results_check(
        {filesystem_identity(path) for path in required}.issubset(
            {filesystem_identity(path) for path in audit["output_sha256"]}
        ),
        "Clinical assessment output hashes omit a required result",
    )
    targets = verify_results_read_csv(tables / "clinical_utility_targets.csv")
    verify_results_check(
        not targets.model_id.duplicated().any(),
        "Clinical assessment has duplicate targets",
    )
    best = verify_results_read_csv(tables / "best_observed_k_registry.csv")
    expected_keys = set(zip(best.modality, best.candidate_id))
    matched = verify_results_read_csv(tables / "top_combined_vs_clinical.csv").iloc[0]
    expected_keys.add(("Clinical_Only", matched.clinical_candidate_id))
    original = verify_results_read_csv(
        tables / "original_final_fit_best_observed_k.csv"
    )
    original = (
        original[original.modality.str.endswith("_Clinical")]
        .sort_values(
            ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
            ascending=[False, False, True, True, True],
            kind="stable",
        )
        .iloc[0]
    )
    expected_keys.add((original.modality, original.candidate_id))
    actual_keys = set(zip(targets.modality, targets.candidate_id))
    verify_results_check(
        actual_keys == expected_keys,
        "Clinical assessment changes the locked target candidates",
    )
    verify_results_check(
        targets.model_id.eq(targets.modality + "|" + targets.candidate_id).all(),
        "Clinical assessment model identifier differs",
    )
    strongest = verify_results_read_csv(tables / "top_model_vs_best_clinical.csv").iloc[
        0
    ]
    for role, modality, candidate in (
        ("primary_combined", strongest.modality, strongest.candidate_id),
        ("primary_clinical", "Clinical_Only", strongest.clinical_candidate_id),
    ):
        selected = targets[
            targets.roles.map(lambda value: role in str(value).split("|"))
        ]
        verify_results_check(
            len(selected) == 1
            and (selected.iloc[0].modality, selected.iloc[0].candidate_id)
            == (modality, candidate),
            "Clinical figure target role differs from the highlighted comparison",
        )
    legend_verification = verify_clinical_utility_legends(root, targets)
    if predictions is None:
        predictions = verify_results_read_csv(root / "results/predictions.csv")
    saved = verify_results_read_csv(curves / "clinical_utility_predictions.csv")
    verify_results_check(
        set(saved.model_id) == set(targets.model_id),
        "Clinical assessment prediction targets differ",
    )
    verify_results_check(
        not saved.duplicated(["model_id", "patient_id"]).any(),
        "Clinical assessment duplicates record-level predictions",
    )
    calibration = verify_results_read_csv(tables / "calibration_summary.csv").set_index(
        "model_id"
    )
    repeat_calibration = verify_results_read_csv(
        tables / "calibration_repeat_summary.csv"
    )
    calibration_points = verify_results_read_csv(tables / "calibration_points.csv")
    calibration_curves = verify_results_read_csv(curves / "calibration_curves.csv")
    threshold_table = verify_results_read_csv(tables / "clinical_thresholds.csv")
    decision = verify_results_read_csv(tables / "decision_curve_summary.csv")
    verify_results_check(
        calibration.index.is_unique and set(calibration.index) == set(targets.model_id),
        "Clinical assessment calibration targets differ",
    )
    for frame in (threshold_table, decision):
        verify_results_check(
            set(frame.model_id) == set(targets.model_id)
            and not frame.duplicated(["model_id", "threshold"]).any(),
            "Clinical assessment threshold rows are duplicated or missing",
        )
    cohort = verify_results_read_csv(root / "data/Clinical_Only.csv").sort_values(
        "patient_id"
    )
    cohort_y = cohort.y.to_numpy(int)
    rng = np.random.default_rng(plan["bootstrap_seed"])
    bootstrap_counts = rng.multinomial(
        len(cohort),
        np.full(len(cohort), 1 / len(cohort)),
        size=plan["bootstrap_samples"],
    )
    bootstrap_events = bootstrap_counts @ cohort_y
    verify_results_check(
        audit["bootstrap_degenerate_outcome_samples"]
        == int(((bootstrap_events == 0) | (bootstrap_events == len(cohort))).sum()),
        "Clinical assessment degenerate bootstrap count differs",
    )
    threshold_grid = np.asarray(plan["threshold_grid"])
    odds = threshold_grid / (1 - threshold_grid)
    clinical_key = targets[
        targets.roles.str.contains("primary_clinical")
    ].model_id.tolist()
    verify_results_check(
        len(clinical_key) == 1, "Clinical assessment has no unique clinical comparator"
    )
    clinical_p = (
        saved[saved.model_id == clinical_key[0]]
        .set_index("patient_id")
        .loc[cohort.patient_id, "probability_raw"]
        .to_numpy(float)
    )
    clinical_scores = (clinical_p[:, None] >= threshold_grid) * np.where(
        cohort_y[:, None] == 1, 1.0, -odds
    )
    bootstrap_clinical_nb = bootstrap_counts @ clinical_scores / len(cohort)
    bootstrap_all_nb = (
        bootstrap_events[:, None] - (len(cohort) - bootstrap_events[:, None]) * odds
    ) / len(cohort)
    metric_mapping = {
        "tp": "tp",
        "fp": "fp",
        "tn": "tn",
        "fn": "fn",
        "n": "n_records",
        "events": "events",
        "biopsies_recommended_n": "biopsies_recommended",
        "biopsies_deferred_n": "biopsies_deferred",
        "non_cspca_biopsies_deferred_n": "noncspca_biopsies_deferred",
        "cspca_missed_n": "cspca_missed",
        "net_benefit": "net_benefit",
        "net_benefit_all": "treat_all_net_benefit",
        "net_benefit_none": "treat_none_net_benefit",
        "net_interventions_avoided_per100": "net_interventions_avoided_per_100",
    }
    for metric in ("sensitivity", "specificity", "ppv", "npv"):
        for suffix in ("", "_low", "_high"):
            metric_mapping[metric + suffix] = metric + suffix
    score_equations = threshold_checks = 0
    for target in targets.itertuples(index=False):
        raw = predictions[
            (predictions.modality == target.modality)
            & (predictions.candidate_id == target.candidate_id)
        ]
        verify_results_check(
            raw.algorithm.eq(target.algorithm).all()
            and raw.requested_k.eq(target.requested_k).all(),
            "Clinical assessment target algorithm or k differs from its fitted predictions",
        )
        verify_results_check(
            len(raw) == 500
            and raw.patient_id.nunique() == 100
            and not raw.duplicated(["patient_id", "repeat"]).any()
            and raw.groupby("patient_id").size().eq(5).all()
            and raw.groupby("patient_id").y.nunique().eq(1).all(),
            "Clinical assessment target lacks five consistent predictions per record",
        )
        averaged = raw.groupby("patient_id", sort=True).agg(
            y=("y", "first"), probability_raw=("probability_raw", "mean")
        )
        actual = (
            saved[saved.model_id == target.model_id]
            .set_index("patient_id")
            .sort_index()
        )
        pd.testing.assert_frame_equal(
            averaged,
            actual[["y", "probability_raw"]],
            check_exact=False,
            atol=1e-14,
            rtol=1e-14,
        )
        y, p = averaged.y.to_numpy(int), averaged.probability_raw.to_numpy(float)
        row = calibration.loc[target.model_id]
        for field, value in {
            "n": len(y),
            "events": y.sum(),
            "mean_predicted_risk": p.mean(),
            "observed_prevalence": y.mean(),
            "observed_expected_ratio": y.sum() / p.sum(),
        }.items():
            verify_results_check(
                np.isclose(row[field], value, atol=1e-12, rtol=1e-12),
                f"Clinical calibration summary differs: {field}",
            )
        epsilon = plan["logit_clipping_epsilon"]
        verify_results_check(
            row.logit_clipped_n == int(((p < epsilon) | (p > 1 - epsilon)).sum()),
            "Clinical calibration logit clipping count differs",
        )
        verify_calibration_score_equations(
            y,
            p,
            row.calibration_intercept,
            row.calibration_intercept_joint,
            row.calibration_slope,
            epsilon,
        )
        for name, fields in (
            ("citl", ["calibration_intercept"]),
            ("joint", ["calibration_intercept_joint", "calibration_slope"]),
        ):
            valid = int(row["bootstrap_" + name + "_valid"])
            failed = int(row["bootstrap_" + name + "_failed"])
            verify_results_check(
                valid >= 0
                and failed >= 0
                and valid + failed == plan["bootstrap_samples"],
                "Clinical calibration bootstrap counts are incomplete",
            )
            verify_results_check(
                (row["status_" + name] == "complete")
                == bool(np.isfinite(row[fields].to_numpy(float)).all()),
                "Clinical calibration coefficient availability differs from its status",
            )
        verify_results_check(
            row.spline_bootstrap_valid + row.spline_bootstrap_failed
            == plan["bootstrap_samples"],
            "Spline calibration bootstrap failure counts are incomplete",
        )
        diagnostics = repeat_calibration[repeat_calibration.model_id == target.model_id]
        verify_results_check(
            len(diagnostics) == 5 and set(diagnostics["repeat"]) == set(range(5)),
            "Per-repeat calibration coverage differs",
        )
        for diagnostic in diagnostics.itertuples(index=False):
            sample = raw[raw["repeat"] == diagnostic.repeat]
            verify_calibration_score_equations(
                sample.y,
                sample.probability_raw,
                diagnostic.calibration_intercept,
                diagnostic.calibration_intercept_joint,
                diagnostic.calibration_slope,
                epsilon,
            )
            verify_results_check(
                diagnostic.n == len(sample)
                and diagnostic.events == sample.y.sum()
                and np.isclose(
                    diagnostic.mean_predicted_risk, sample.probability_raw.mean()
                )
                and np.isclose(
                    diagnostic.brier, np.mean((sample.y - sample.probability_raw) ** 2)
                ),
                "Per-repeat calibration summary differs",
            )
        logistic_curve = calibration_curves[
            (calibration_curves.model_id == target.model_id)
            & calibration_curves.curve.eq("logistic")
        ]
        verify_results_check(
            len(logistic_curve) == 101, "Logistic calibration curve grid is incomplete"
        )
        curve_logits = np.log(
            logistic_curve.predicted_probability
            / (1 - logistic_curve.predicted_probability)
        )
        verify_results_check(
            np.allclose(
                logistic_curve.observed_probability,
                expit(
                    row.calibration_intercept_joint
                    + row.calibration_slope * curve_logits
                ),
                atol=1e-12,
                rtol=1e-12,
                equal_nan=True,
            ),
            "Logistic calibration curve differs from reported diagnostic coefficients",
        )
        verify_results_check(
            logistic_curve.bootstrap_valid.eq(row.bootstrap_joint_valid).all(),
            "Logistic calibration curve bootstrap count differs",
        )
        logits = np.log(
            np.clip(p, epsilon, 1 - epsilon) / (1 - np.clip(p, epsilon, 1 - epsilon))
        )
        knots = np.quantile(logits, [0.1, 0.5, 0.9])
        verify_results_check(
            np.allclose(
                json.loads(row.spline_knots_logit), knots, atol=1e-12, rtol=1e-12
            ),
            "Spline calibration knots differ from the fixed score quantiles",
        )
        spline_curve = calibration_curves[
            (calibration_curves.model_id == target.model_id)
            & calibration_curves.curve.eq("restricted_cubic_spline_3knots")
        ]
        if row.spline_status == "complete":
            verify_results_check(
                len(spline_curve) == 101
                and spline_curve.bootstrap_valid.eq(row.spline_bootstrap_valid).all(),
                "Spline calibration grid or bootstrap count differs",
            )
            a, b, c = knots

            def natural_spline_basis(values):
                # A differently scaled natural cubic basis spans the same three-dimensional space.
                difference = (
                    np.maximum(values - a, 0) ** 3 - np.maximum(values - c, 0) ** 3
                ) / (c - a) - (
                    np.maximum(values - b, 0) ** 3 - np.maximum(values - c, 0) ** 3
                ) / (c - b)
                return np.column_stack([np.ones(len(values)), values, difference])

            evaluated = spline_curve.observed_probability.to_numpy(float)
            grid_logits = np.log(
                spline_curve.predicted_probability.to_numpy(float)
                / (1 - spline_curve.predicted_probability.to_numpy(float))
            )
            finite_logit = (evaluated > 0) & (evaluated < 1)
            basis = natural_spline_basis(grid_logits)
            coefficient = np.linalg.lstsq(
                basis[finite_logit],
                np.log(evaluated[finite_logit] / (1 - evaluated[finite_logit])),
                rcond=None,
            )[0]
            verify_results_check(
                np.allclose(
                    expit(basis @ coefficient), evaluated, atol=1e-9, rtol=1e-9
                ),
                "Reported spline curve is not in the declared natural cubic spline space",
            )
            training_basis = natural_spline_basis(logits)
            residual = y - expit(training_basis @ coefficient)
            score = training_basis.T @ residual / len(y)
            scale = np.maximum(1.0, np.max(np.abs(training_basis), axis=0))
            verify_results_check(
                np.all(np.abs(score) / scale < 1e-6),
                "Reported spline calibration curve does not satisfy its likelihood score equations",
            )
        bins = pd.qcut(p, 5, labels=False, duplicates="drop")
        if np.all(pd.isna(bins)):
            bins = np.zeros(len(p))
        published_bins = calibration_points[
            calibration_points.model_id == target.model_id
        ].set_index("bin")
        verify_results_check(
            set(published_bins.index) == {int(group) + 1 for group in np.unique(bins)},
            "Calibration quantile group coverage differs",
        )
        for group in np.unique(bins):
            mask = bins == group
            n, events = int(mask.sum()), int(y[mask].sum())
            observed = published_bins.loc[int(group) + 1]
            expected_low, expected_high = independent_wilson(events, n)
            verify_results_check(
                observed.n == n
                and observed.events == events
                and np.isclose(observed.mean_predicted_probability, p[mask].mean())
                and np.isclose(observed.observed_fraction, events / n)
                and np.isclose(observed.low, expected_low)
                and np.isclose(observed.high, expected_high),
                "Calibration quantile group or Wilson interval differs",
            )
        score_equations += 1
        for frame, grid in (
            (threshold_table, plan["reported_thresholds"]),
            (decision, plan["threshold_grid"]),
        ):
            selected = frame[frame.model_id == target.model_id].sort_values("threshold")
            verify_results_check(
                np.allclose(
                    selected.threshold.to_numpy(), np.asarray(grid), atol=1e-14, rtol=0
                ),
                "Clinical assessment threshold coverage differs",
            )
            for reported in selected.to_dict("records"):
                expected = independent_threshold_summary(y, p, reported["threshold"])
                fields = (
                    metric_mapping
                    if frame is threshold_table
                    else {
                        field: metric_mapping[field]
                        for field in (
                            "net_benefit",
                            "net_benefit_all",
                            "net_benefit_none",
                            "net_interventions_avoided_per100",
                        )
                    }
                )
                for field, expected_field in fields.items():
                    verify_results_check(
                        np.isclose(
                            reported[field],
                            expected[expected_field],
                            atol=1e-12,
                            rtol=1e-12,
                            equal_nan=True,
                        ),
                        f"Clinical threshold result differs: {field}",
                    )
                if frame is threshold_table:
                    verify_results_check(
                        np.isclose(
                            reported["biopsies_deferred_pct"],
                            100 * expected["biopsies_deferred"] / len(y),
                        )
                        and np.isclose(
                            reported["cspca_missed_pct"], 100 * expected["fn"] / y.sum()
                        ),
                        "Deferred-biopsy or missed-cancer percentage uses the wrong denominator",
                    )
                threshold_checks += 1
        verify_results_check(
            np.array_equal(y, cohort_y)
            and averaged.index.tolist() == cohort.patient_id.tolist(),
            "Clinical assessment bootstrap record ordering differs",
        )
        scores = (p[:, None] >= threshold_grid) * np.where(y[:, None] == 1, 1.0, -odds)
        bootstrap_nb = bootstrap_counts @ scores / len(y)
        reported_decision = decision[decision.model_id == target.model_id].sort_values(
            "threshold"
        )
        expected_deltas = {
            "delta_net_benefit_vs_clinical": reported_decision.net_benefit.to_numpy()
            - clinical_scores.mean(axis=0),
            "delta_net_benefit_vs_all": reported_decision.net_benefit.to_numpy()
            - reported_decision.net_benefit_all.to_numpy(),
        }
        for field, values in expected_deltas.items():
            verify_results_check(
                np.allclose(reported_decision[field], values, atol=1e-12, rtol=1e-12),
                f"Paired clinical utility point comparison differs: {field}",
            )
        for field, draws in {
            "net_benefit": bootstrap_nb,
            "net_benefit_all": bootstrap_all_nb,
            "delta_net_benefit_vs_clinical": bootstrap_nb - bootstrap_clinical_nb,
            "delta_net_benefit_vs_all": bootstrap_nb - bootstrap_all_nb,
            "net_interventions_avoided_per100": 100
            * (bootstrap_nb - bootstrap_all_nb)
            / odds,
        }.items():
            low, high = np.quantile(draws, [0.025, 0.975], axis=0)
            # The per-100 conversion at t=.01 amplifies arithmetic cancellation by 9,900.
            absolute_tolerance = (
                1e-10 if field == "net_interventions_avoided_per100" else 1e-12
            )
            verify_results_check(
                np.allclose(
                    reported_decision[field + "_low"],
                    low,
                    atol=absolute_tolerance,
                    rtol=1e-12,
                )
                and np.allclose(
                    reported_decision[field + "_high"],
                    high,
                    atol=absolute_tolerance,
                    rtol=1e-12,
                ),
                f"Independent paired-bootstrap interval differs: {field}",
            )
    pd.testing.assert_frame_equal(
        threshold_table.sort_values(["model_id", "threshold"]).reset_index(drop=True),
        decision[decision.threshold.isin(plan["reported_thresholds"])]
        .sort_values(["model_id", "threshold"])
        .reset_index(drop=True),
        check_exact=True,
    )
    return dict(
        status="passed",
        targets=len(targets),
        unchanged_averaged_predictions=len(saved),
        calibration_score_equation_checks=score_equations,
        clinical_threshold_checks=threshold_checks,
        independently_reproduced_bootstrap_draws=plan["bootstrap_samples"],
        audit_sha256=verify_results_sha256(audit_path),
        verifier_code_sha256=verify_results_sha256(Path(__file__)),
        figure_legend_verification=legend_verification,
        output_sha256={str(path): verify_results_sha256(path) for path in required},
        scope="Independent raw prediction averaging, fixed target identity, calibration and spline likelihood scores, confusion counts, Wilson intervals and paired decision-curve bootstrap intervals",
    )


def verify_missing_data_primary_preserved(root, plan):
    """Verify frozen primary sources; compare an earlier publication when one exists."""
    verify_results_check(
        plan.get("primary_analysis_unchanged") is True,
        "Sensitivity plan alters the primary analysis",
    )
    assert_hashes(
        {
            str(root / name): value
            for name, value in plan["protected_input_sha256"].items()
        }
    )
    if "backup_path" not in plan:
        # A separate revision has no earlier publication to archive. Its primary
        # predictions and fitting inputs were frozen before sensitivity refits;
        # primary tables and clinical utility are verified independently above.
        config = verify_results_read_json(root / "protocol.json")
        current_completed = (
            config.get("protocol_version") == "2026-10-20-original-completed-mice-v1"
            and config.get("missing_data_policy") == "fixed_completed_mice"
            and plan.get("baseline")
            == "original_mice_imputation_1_fixed_completed_predictions"
        )
        legacy_median = (
            config.get("protocol_version") == "2026-10-18-mean-absolute-importance-v1"
            and plan.get("baseline")
            == "current_mean_importance_training_median_imputation_predictions"
        )
        verify_results_check(
            current_completed or legacy_median,
            "A missing publication backup requires the new mean-importance or original-MICE revision's frozen primary baseline",
        )
        required = {
            "protocol.json",
            "results/predictions.csv",
            "results/candidate_statuses.csv",
            "results/outer_splits.json",
            "results/aggregation_manifest.json",
            "code/prediction_model.py",
            "code/prediction_model.py",
            "data/Clinical_Only.csv",
        }
        required.update(
            "data/" + config["modalities"][target["modality"]]
            for target in plan["targets"]
        )
        verify_results_check(
            required.issubset(plan["protected_input_sha256"]),
            "Fresh-revision sensitivity plan omits required frozen primary inputs",
        )
        return dict(plan["protected_input_sha256"])
    backup = Path(plan["backup_path"])
    verify_results_check(
        verify_results_sha256(backup) == plan["backup_sha256"],
        "Pre-sensitivity publication backup changed",
    )
    names = ["tables/all_candidate_performance.csv"]
    utility_names = [
        "tables/clinical_utility_targets.csv",
        "tables/calibration_summary.csv",
        "tables/calibration_repeat_summary.csv",
        "tables/calibration_points.csv",
        "tables/decision_curve_summary.csv",
        "tables/clinical_thresholds.csv",
        "curves/calibration_curves.csv",
        "curves/clinical_utility_predictions.csv",
    ]
    checked = {}
    with zipfile.ZipFile(backup) as archive:
        if "publication/tables/clinical_utility_targets.csv" in archive.namelist():
            names.extend(utility_names)
        for name in names:
            member = "publication/" + name
            verify_results_check(
                member in archive.namelist(),
                "Pre-sensitivity backup omits required primary results",
            )
            saved = pd.read_csv(
                io.BytesIO(archive.read(member)),
                float_precision="round_trip",
                dtype={"patient_id": str},
            )
            current = verify_results_read_csv(root / "publication" / name)
            pd.testing.assert_frame_equal(current, saved, check_exact=True)
            checked[name] = verify_results_sha256(root / "publication" / name)
    return checked


def independent_missing_data_bootstrap(y, probabilities, counts):
    """Weighted score-group counts, independently checked against expanded samples."""
    y, p = np.asarray(y, int), np.asarray(probabilities, float)
    counts = np.asarray(counts, float)
    levels = np.unique(p)
    membership = p[:, None] == levels[None, :]
    positive = counts @ (membership * y[:, None])
    negative = counts @ (membership * (1 - y[:, None]))
    positive_total, negative_total = positive.sum(1), negative.sum(1)
    below = np.cumsum(negative, axis=1) - negative
    auc = (positive * (below + 0.5 * negative)).sum(1) / (
        positive_total * negative_total
    )
    tp = np.cumsum(positive[:, ::-1], axis=1)
    total = np.cumsum((positive + negative)[:, ::-1], axis=1)
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    ap = (positive[:, ::-1] * precision).sum(1) / positive_total
    return dict(
        roc_auc=auc, average_precision=ap, brier=counts @ ((p - y) ** 2) / counts.sum(1)
    )


def verify_missing_data_metric_row(
    row, current, reference, boot_current, boot_reference
):
    """Verify each estimate and paired change on the exact same evaluation records."""
    verify_results_check(
        current.index.equals(reference.index) and current.y.equals(reference.y),
        "Sensitivity comparison uses unmatched records or outcomes",
    )
    verify_results_check(
        row["status"] == "complete"
        and row["n"] == len(current)
        and row["events"] == int(current.y.sum()),
        "Sensitivity metric cohort differs",
    )
    first, second = independent_metrics(current), independent_metrics(reference)
    for metric in VERIFY_RESULTS_METRICS:
        expected = {
            metric: first[metric],
            "baseline_" + metric: second[metric],
            "delta_" + metric: first[metric] - second[metric],
        }
        low, high = np.quantile(boot_current[metric], [0.025, 0.975])
        dlow, dhigh = np.quantile(
            boot_current[metric] - boot_reference[metric], [0.025, 0.975]
        )
        expected.update(
            {
                metric + "_ci_low": low,
                metric + "_ci_high": high,
                "delta_" + metric + "_ci_low": dlow,
                "delta_" + metric + "_ci_high": dhigh,
            }
        )
        for field, value in expected.items():
            verify_results_check(
                np.isclose(row[field], value, atol=1e-12, rtol=1e-12),
                "Independent sensitivity estimate or interval differs: " + field,
            )


def verify_missing_data_publication(root):
    """Verify additive sensitivity reports without the production summary module."""
    root = Path(root)
    plan_path = root / "audit/missing_data_sensitivity_plan.json"
    validation_path = root / "audit/missing_data_sensitivity_validation.json"
    manifest_path = root / "sensitivity/missing_data/results_manifest.json"
    audit_path = root / "audit/missing_data_sensitivity_results.json"
    plan, validation, results_manifest, audit = map(
        verify_results_read_json,
        [plan_path, validation_path, manifest_path, audit_path],
    )
    verify_results_check(
        validation.get("status") == "passed" and not validation.get("errors"),
        "Missing-data model verification has not passed",
    )
    verify_results_check(
        validation["plan_sha256"] == verify_results_sha256(plan_path)
        and validation["results_manifest_sha256"]
        == verify_results_sha256(manifest_path)
        and validation["engine_sha256"]
        == verify_results_sha256(root / "code/analyze_results.py"),
        "Missing-data model verification is stale",
    )
    assert_hashes(validation["artifact_sha256"])
    assert_hashes(validation["source_sha256"])
    assert_hashes(validation["output_sha256"])
    assert_hashes(results_manifest["output_sha256"])
    verify_results_check(
        audit["status"] == "complete_exploratory"
        and audit["primary_analysis_unchanged"] is True
        and audit["primary_results_overwritten"] is False
        and audit["new_winner_selection"] is False,
        "Missing-data publication changes its declared analysis scope",
    )
    verify_results_check(
        audit["primary_records"] == 100
        and audit["complete_case_records"] == 93
        and audit["events"] == 15
        and audit["missing_psa_records"] == 7
        and audit["missing_psa_events"] == 0
        and audit["procedures"] == 6
        and audit["scenarios"] == plan["scenarios"]
        and audit["bootstrap_samples"] == plan["bootstrap_samples"] == 5000
        and audit["bootstrap_seed"] == plan["bootstrap_seed"]
        and audit["bootstrap_scope"] == plan["bootstrap_scope"],
        "Missing-data publication population or bootstrap settings differ",
    )
    assert_hashes(audit["source_sha256"])
    assert_hashes(audit["output_sha256"])
    preserved = verify_missing_data_primary_preserved(root, plan)
    names = [
        "missing_data_pattern",
        "missing_data_sensitivity",
        "missing_data_model_comparisons",
        "missing_data_prediction_changes",
        "missing_data_feature_stability",
        "missing_data_fit_availability",
    ]
    paths = {name: root / "publication/tables" / f"{name}.csv" for name in names}
    verify_results_check(
        {filesystem_identity(path) for path in paths.values()}.issubset(
            {filesystem_identity(path) for path in audit["output_sha256"]}
        ),
        "Missing-data publication hashes omit required tables",
    )
    tables = {name: verify_results_read_csv(path) for name, path in paths.items()}
    completed_mice = (
        plan.get("baseline") == "original_mice_imputation_1_fixed_completed_predictions"
    )
    clinical_source = root / (
        "source/original_clinical.csv" if completed_mice else "data/Clinical_Only.csv"
    )
    data = verify_results_read_csv(clinical_source).set_index("patient_id").sort_index()
    missing = data.drop(columns="y").isna().any(axis=1)
    ids, cc_ids = data.index, data.index[~missing]
    verify_results_check(
        len(ids) == 100
        and len(cc_ids) == 93
        and data.y.sum() == 15
        and set(ids[missing]) == set(plan["missing_ids"])
        and data.loc[missing, "y"].sum() == 0,
        "Sensitivity missingness pattern differs",
    )
    full_baseline = "imputation_1" if completed_mice else "median_full"
    cc_baseline = (
        "imputation_1_complete_case" if completed_mice else "median_complete_case"
    )
    expected_scenarios = (
        [
            "imputation_2",
            "imputation_3",
            "imputation_4",
            "imputation_5",
            "complete_case",
        ]
        if completed_mice
        else ["mean", "q25", "q75", "complete_case"]
    )
    scenarios = [full_baseline, *expected_scenarios[:-1], cc_baseline, "complete_case"]
    verify_results_check(
        plan["scenarios"] == expected_scenarios, "Sensitivity scenario grid differs"
    )
    targets = {target["target_id"]: target for target in plan["targets"]}
    verify_results_check(
        len(targets) == 6, "Sensitivity target identities are duplicated"
    )
    original = verify_results_read_csv(root / "results/predictions.csv")
    saved = verify_results_read_csv(
        root / "sensitivity/missing_data/patient_predictions.csv"
    )
    fits = verify_results_read_csv(root / "sensitivity/missing_data/fit_statuses.csv")
    verify_results_check(
        not saved.duplicated(["scenario", "target_id", "patient_id"]).any(),
        "Duplicate sensitivity mean prediction",
    )
    verify_results_check(
        not fits.duplicated(["scenario", "target_id", "outer_split"]).any(),
        "Duplicate sensitivity fit status",
    )
    groups = {}
    for target_id, target in targets.items():
        raw = original[
            (original.modality == target["modality"])
            & (original.candidate_id == target["candidate_id"])
        ]
        verify_results_check(
            len(raw) == 500 and not raw.duplicated(["patient_id", "repeat"]).any(),
            "Original sensitivity baseline lacks five repeats",
        )
        means = raw.groupby("patient_id", sort=True).agg(
            y=("y", "first"),
            probability_raw=("probability_raw", "mean"),
            n_predictions=("probability_raw", "size"),
        )
        verify_results_check(
            means.index.equals(ids)
            and means.n_predictions.eq(5).all()
            and np.array_equal(means.y, data.y),
            "Original sensitivity baseline differs from primary records",
        )
        groups[(full_baseline, target_id)] = means
        groups[(cc_baseline, target_id)] = means.loc[cc_ids]
        for scenario in plan["scenarios"]:
            part = fits[(fits.scenario == scenario) & (fits.target_id == target_id)]
            verify_results_check(
                len(part) == 25 and set(part.outer_split) == set(range(25)),
                "Sensitivity fit grid is incomplete",
            )
            prediction = (
                saved[(saved.scenario == scenario) & (saved.target_id == target_id)]
                .set_index("patient_id")
                .sort_index()
            )
            if part.status.eq("complete").all():
                expected_ids = cc_ids if scenario == "complete_case" else ids
                verify_results_check(
                    prediction.index.equals(expected_ids)
                    and prediction.n_predictions.eq(5).all()
                    and np.array_equal(prediction.y, data.loc[expected_ids, "y"]),
                    "Sensitivity means use the wrong evaluation cohort",
                )
                groups[(scenario, target_id)] = prediction
            else:
                verify_results_check(
                    prediction.empty,
                    "Unavailable sensitivity procedure pools partial predictions",
                )
    count_by_n = {}
    for cohort_ids in (ids, cc_ids):
        y = data.loc[cohort_ids, "y"].to_numpy(int)
        rng = np.random.default_rng(plan["bootstrap_seed"])
        counts = np.zeros((plan["bootstrap_samples"], len(y)), float)
        for event in (0, 1):
            locations = np.flatnonzero(y == event)
            counts[:, locations] = rng.multinomial(
                len(locations),
                np.full(len(locations), 1 / len(locations)),
                size=len(counts),
            )
        count_by_n[len(y)] = counts
    bootstrap = {
        key: independent_missing_data_bootstrap(
            part.y, part.probability_raw, count_by_n[len(part)]
        )
        for key, part in groups.items()
    }
    performance = tables["missing_data_sensitivity"]
    verify_results_check(
        not performance.duplicated(["scenario", "target_id"]).any()
        and set(zip(performance.scenario, performance.target_id))
        == {(s, t) for s in scenarios for t in targets},
        "Sensitivity performance registry differs",
    )

    def unavailable(row):
        verify_results_check(
            row["status"] == "unavailable",
            "Unavailable sensitivity procedure has reported performance",
        )
        numeric = [
            key
            for key in row
            if any(
                key == m
                or key.startswith(m + "_")
                or key.startswith("baseline_" + m)
                or key.startswith("delta_" + m)
                for m in VERIFY_RESULTS_METRICS
            )
        ]
        verify_results_check(
            all(pd.isna(row[key]) for key in numeric),
            "Unavailable sensitivity procedure has numerical performance",
        )

    expected_changes = []
    for row in performance.to_dict("records"):
        key = row["scenario"], row["target_id"]
        target = targets[row["target_id"]]
        n = 93 if row["scenario"] in ("complete_case", cc_baseline) else 100
        reference_key = (cc_baseline if n == 93 else full_baseline, row["target_id"])
        verify_results_check(
            row["modality"] == target["modality"]
            and row["candidate_id"] == target["candidate_id"]
            and row["baseline_scenario"] == reference_key[0]
            and row["n"] == n
            and row["events"] == 15,
            "Sensitivity candidate, cohort or baseline identity differs",
        )
        if key not in groups:
            unavailable(row)
            continue
        current, reference = groups[key], groups[reference_key]
        verify_missing_data_metric_row(
            row, current, reference, bootstrap[key], bootstrap[reference_key]
        )
        y, p = current.y.to_numpy(), current.probability_raw.to_numpy()
        for field, value in dict(
            mean_predicted_risk=p.mean(),
            observed_prevalence=y.mean(),
            observed_expected_ratio=y.sum() / p.sum(),
            logit_clipped_n=((p < 1e-6) | (p > 1 - 1e-6)).sum(),
        ).items():
            verify_results_check(
                np.isclose(row[field], value, atol=1e-12, rtol=1e-12),
                "Sensitivity calibration descriptive statistic differs",
            )
        verify_calibration_score_equations(
            y,
            p,
            row["calibration_intercept"],
            row["calibration_intercept_joint"],
            row["calibration_slope"],
        )
        for kind, fields in [
            ("citl", ["calibration_intercept"]),
            ("joint", ["calibration_intercept_joint", "calibration_slope"]),
        ]:
            finite = np.isfinite([row[field] for field in fields]).all()
            verify_results_check(
                (row["status_" + kind] == "complete") == finite,
                "Sensitivity calibration availability differs",
            )
        if key[0] in plan["scenarios"]:
            for pid in current.index:
                expected_changes.append(
                    dict(
                        scenario=key[0],
                        target_id=key[1],
                        patient_id=pid,
                        y=int(current.loc[pid, "y"]),
                        originally_missing_psa=pid in plan["missing_ids"],
                        probability_raw=current.loc[pid, "probability_raw"],
                        baseline_probability_raw=reference.loc[pid, "probability_raw"],
                        probability_change=current.loc[pid, "probability_raw"]
                        - reference.loc[pid, "probability_raw"],
                        n_predictions=5,
                        baseline_scenario=reference_key[0],
                    )
                )
    pairs = [
        ("combined_lr", "clinical_lr"),
        ("combined_lr", "clinical_lr_matched_k"),
        ("combined_lr_unweighted", "clinical_lr"),
        ("combined_xgb", "clinical_xgb"),
    ]
    comparisons = tables["missing_data_model_comparisons"]
    verify_results_check(
        not comparisons.duplicated(
            ["scenario", "combined_target_id", "clinical_target_id"]
        ).any()
        and set(
            zip(
                comparisons.scenario,
                comparisons.combined_target_id,
                comparisons.clinical_target_id,
            )
        )
        == {(s, a, b) for s in scenarios for a, b in pairs},
        "Sensitivity model-comparison family differs",
    )
    for row in comparisons.to_dict("records"):
        a, b = (
            (row["scenario"], row["combined_target_id"]),
            (row["scenario"], row["clinical_target_id"]),
        )
        if a not in groups or b not in groups:
            unavailable(row)
            continue
        verify_missing_data_metric_row(
            row, groups[a], groups[b], bootstrap[a], bootstrap[b]
        )
    changes = tables["missing_data_prediction_changes"]
    sort = ["scenario", "target_id", "patient_id"]
    expected_changes = (
        pd.DataFrame(expected_changes).sort_values(sort).reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        changes.sort_values(sort).reset_index(drop=True),
        expected_changes,
        check_exact=False,
        atol=1e-14,
        rtol=1e-14,
    )
    patterns = tables["missing_data_pattern"].set_index("predictor")
    verify_results_check(
        patterns.index.is_unique
        and set(patterns.index)
        == set(data.columns) - {"y"} | {"any_clinical_predictor"},
        "Missingness table predictor coverage differs",
    )
    for column, row in patterns.iterrows():
        absent = missing if column == "any_clinical_predictor" else data[column].isna()
        expected = dict(
            n=len(data),
            missing_n=int(absent.sum()),
            missing_percent=100 * absent.mean(),
            missing_cspca=data.loc[absent, "y"].sum(),
            missing_non_cspca=(data.loc[absent, "y"] == 0).sum(),
            complete_n=int((~absent).sum()),
        )
        for field, value in expected.items():
            verify_results_check(
                np.isclose(row[field], value, atol=1e-12, rtol=1e-12),
                "Missingness count or denominator differs",
            )
        recorded_ids = "" if pd.isna(row["missing_ids"]) else row["missing_ids"]
        verify_results_check(
            recorded_ids == "|".join(data.index[absent]),
            "Missingness record identifiers differ",
        )
    availability = tables["missing_data_fit_availability"].set_index(
        ["scenario", "target_id"]
    )
    verify_results_check(
        availability.index.is_unique
        and set(availability.index)
        == {(s, t) for s in plan["scenarios"] for t in targets},
        "Sensitivity availability coverage differs",
    )
    for key, row in availability.iterrows():
        part = fits[(fits.scenario == key[0]) & (fits.target_id == key[1])]
        success = int(part.status.eq("complete").sum())
        verify_results_check(
            row.planned_outer_fits == 25
            and row.successful_outer_fits == success
            and row.unavailable_outer_fits == 25 - success
            and explicit_bool(row.performance_available) == (key in groups)
            and json.loads(row.unavailable_reasons)
            == part.loc[part.status.ne("complete"), "reason"].value_counts().to_dict(),
            "Sensitivity availability counts differ",
        )
    stability = tables["missing_data_feature_stability"].set_index(
        ["scenario", "target_id", "outer_split"]
    )
    verify_results_check(
        stability.index.is_unique
        and set(stability.index)
        == {(s, t, k) for s in plan["scenarios"] for t in targets for k in range(25)},
        "Sensitivity feature-stability coverage differs",
    )
    originals = {}
    for key, row in stability.iterrows():
        scenario, target_id, outer = key
        target = targets[target_id]
        source_key = target["modality"], outer
        if source_key not in originals:
            originals[source_key] = verify_results_read_json(
                root
                / "results/checkpoints"
                / target["modality"]
                / f"outer_{outer:03d}/candidates.json"
            )
        old = next(
            item
            for item in originals[source_key]
            if item["candidate_id"] == target["candidate_id"]
        )
        new = fits[
            (fits.scenario == scenario)
            & (fits.target_id == target_id)
            & (fits.outer_split == outer)
        ].iloc[0]
        a, b = old["selected_features"], json.loads(new.selected_features)
        verify_results_check(
            json.loads(row.original_selected_features) == a
            and json.loads(row.selected_features) == b
            and row.status == new.status,
            "Feature-stability selected lists differ",
        )
        if new.status == "complete":
            verify_results_check(
                np.isclose(row.jaccard, len(set(a) & set(b)) / len(set(a) | set(b)))
                and explicit_bool(row.identical_set) == (set(a) == set(b))
                and explicit_bool(row.identical_order) == (a == b),
                "Feature-stability agreement differs",
            )
        else:
            verify_results_check(
                pd.isna(row.jaccard)
                and pd.isna(row.identical_set)
                and pd.isna(row.identical_order),
                "Unavailable fit has feature-stability estimate",
            )
    return dict(
        status="passed",
        validation_sha256=verify_results_sha256(validation_path),
        results_manifest_sha256=verify_results_sha256(manifest_path),
        audit_sha256=verify_results_sha256(audit_path),
        performance_rows=len(performance),
        model_comparison_rows=len(comparisons),
        independently_reproduced_bootstrap_draws=plan["bootstrap_samples"],
        prediction_changes=len(changes),
        feature_stability_rows=len(stability),
        primary_preservation_sha256=preserved,
        primary_preservation_scope=(
            "frozen_primary_inputs_and_existing_publication_backup"
            if "backup_path" in plan
            else "frozen_primary_inputs; freshly_generated_primary_and_clinical_utility_values_independently_verified"
        ),
        output_sha256={
            str(path): verify_results_sha256(path) for path in paths.values()
        },
        scope="Independent same-cohort point metrics and stratified paired bootstrap intervals, prediction changes, missingness and availability counts, feature stability, and preservation of frozen primary inputs; prior publication values compared when a backup exists",
    )


def verify_prior_ranking_comparisons(root, performance, best, manifest):
    """Reconstruct the declared prior/current contrast from original revision sources."""
    root = Path(root)
    config = verify_results_read_json(root / "protocol.json")
    mice = config.get("missing_data_policy") == "fixed_completed_mice"
    configured = (
        config.get("prior_comparison_revision")
        if mice
        else config["analysis_scope"].get("previous_frequency_revision")
    )
    if not configured:
        verify_results_check(
            not any(
                name.startswith("prior_median_vs_original_mice")
                for name in manifest["generated_tables"]
            ),
            "Historical comparison tables require declared prior inputs",
        )
        return {
            "status": "not_requested",
            "reason": "Historical comparison inputs were not supplied",
        }
    previous = (root / configured).resolve()
    old_suffix, new_suffix = (
        ("_fold_median", "_fixed_mice")
        if mice
        else ("_frequency_first", "_mean_importance")
    )
    table_prefix = (
        "prior_median_vs_original_mice" if mice else "prior_frequency_vs_mean"
    )
    matched_name = table_prefix if mice else table_prefix + "_importance"
    comparison_scope = (
        "same_candidate_settings; imputation_change_includes_downstream_ranking_fit_and_availability_changes"
        if mice
        else "same_candidate_settings; ranking_change_includes_downstream_fit_and_availability_changes"
    )
    verify_results_check(
        not previous.samefile(root),
        "Ranking comparison cannot use the current revision as its prior source",
    )
    source_paths = [
        previous / "publication/tables/all_candidate_performance.csv",
        previous / "publication/tables/best_observed_k_registry.csv",
    ]
    prior_validation = verify_results_read_json(
        previous / "audit/fixed_k_validation.json"
    )
    verify_results_check(
        prior_validation.get("status") == "passed"
        and prior_validation.get("publication_verification") is True,
        "Prior comparison publication lacks passed verification",
    )
    validated_hashes = {
        filesystem_identity(name): value
        for name, value in prior_validation["publication_file_sha256"].items()
    }
    declared_hashes = {
        filesystem_identity(item["path"]): item["sha256"]
        for item in manifest["source_artifacts"]
    }
    for path in source_paths:
        key = filesystem_identity(path)
        verify_results_check(
            key in validated_hashes
            and verify_results_sha256(path) == validated_hashes[key],
            "Prior comparison source changed after its verification",
        )
        verify_results_check(
            key in declared_hashes and declared_hashes[key] == validated_hashes[key],
            "Publication manifest omits the verified prior comparison source",
        )
    old, old_best = [verify_results_read_csv(path) for path in source_paths]
    keys = ["modality", "candidate_id"]
    definition = ["algorithm", "requested_k", "refit_mode"]
    fields = keys + definition + ["status", *VERIFY_RESULTS_METRICS]
    verify_results_check(
        not old.duplicated(keys).any() and not performance.duplicated(keys).any(),
        "Ranking comparison candidate identities are duplicated",
    )
    matched = old[fields].merge(
        performance[fields],
        on=keys,
        how="outer",
        suffixes=(old_suffix, new_suffix),
        validate="one_to_one",
        indicator=True,
    )
    verify_results_check(
        matched._merge.eq("both").all(),
        "Ranking comparison candidate families differ between revisions",
    )
    matched = matched.drop(columns="_merge")
    for name in definition:
        verify_results_check(
            matched[name + old_suffix].equals(matched[name + new_suffix]),
            "Ranking comparison changes candidate settings: " + name,
        )
    for metric in VERIFY_RESULTS_METRICS:
        matched[metric + "_difference"] = (
            matched[metric + new_suffix] - matched[metric + old_suffix]
        )
    matched["comparison_scope"] = comparison_scope

    def independent_best(frame):
        representatives = verify_results_select_representatives(frame)
        return representatives.sort_values(
            ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
            ascending=[False, False, True, True, True],
            kind="stable",
        ).drop_duplicates(["modality", "algorithm"])

    fields = [
        "modality",
        "algorithm",
        "candidate_id",
        "requested_k",
        "refit_mode",
        *VERIFY_RESULTS_METRICS,
    ]
    pair = ["modality", "algorithm"]
    old_expected, current_expected = (
        independent_best(old),
        independent_best(performance),
    )
    for reported, expected, name in (
        (old_best, old_expected, "Prior"),
        (best, current_expected, "Current"),
    ):
        verify_results_check(
            not reported.duplicated(pair).any(),
            name + " best-model registry has duplicate pool/algorithm entries",
        )
        try:
            pd.testing.assert_frame_equal(
                reported[fields].sort_values(pair).reset_index(drop=True),
                expected[fields].sort_values(pair).reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                atol=1e-12,
                rtol=1e-12,
            )
        except AssertionError as error:
            raise ValueError(
                name + " best-model registry differs from independently selected maxima"
            ) from error
    maxima = old_expected[fields].merge(
        current_expected[fields],
        on=pair,
        how="outer",
        suffixes=(old_suffix, new_suffix),
        validate="one_to_one",
        indicator=True,
    )
    verify_results_check(
        maxima._merge.eq("both").all(),
        "Ranking comparison omits a pool/algorithm maximum",
    )
    maxima = maxima.drop(columns="_merge")
    for metric in VERIFY_RESULTS_METRICS:
        maxima[metric + "_difference"] = (
            maxima[metric + new_suffix] - maxima[metric + old_suffix]
        )
    maxima["comparison_scope"] = (
        "independently_outer_selected_maxima; candidate_identity_may_differ; descriptive_not_selection_adjusted"
    )
    tables = {matched_name: (matched, keys), table_prefix + "_best": (maxima, pair)}
    output_hashes = {}
    for name, (expected, sort) in tables.items():
        path = root / "publication/tables" / (name + ".csv")
        actual = verify_results_read_csv(path)
        for metadata in ("analysis_status", "source_caveat"):
            if metadata in manifest:
                expected[metadata] = manifest[metadata]
        verify_results_check(
            set(actual) == set(expected), "Ranking comparison columns differ: " + name
        )
        verify_results_check(
            not actual.duplicated(sort).any(),
            "Ranking comparison has duplicate rows: " + name,
        )
        try:
            pd.testing.assert_frame_equal(
                actual[expected.columns].sort_values(sort).reset_index(drop=True),
                expected.sort_values(sort).reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                atol=1e-12,
                rtol=1e-12,
            )
        except AssertionError as error:
            raise ValueError(
                "Ranking comparison values, availability or scope differ: " + name
            ) from error
        verify_results_check(
            name in manifest["generated_tables"],
            "Publication manifest omits ranking comparison table: " + name,
        )
        output_hashes[str(path)] = verify_results_sha256(path)
    verify_results_check(
        matched_name in manifest["figures"],
        "Publication manifest omits the ranking comparison illustration",
    )
    return dict(
        status="passed",
        identical_candidate_rows=len(matched),
        separately_selected_maxima=len(maxima),
        previous_revision=str(previous),
        source_sha256={str(path): verify_results_sha256(path) for path in source_paths},
        output_sha256=output_hashes,
        scope="Independent same-candidate values and availability; independent per-revision outer-selected maxima; current-minus-prior metric differences; preserved prior verified sources",
    )


def verify_publication(root, report):
    tables = root / "publication/tables"
    independent = verify_results_read_csv(
        root / "audit/fixed_k_independent_candidate_metrics.csv"
    )
    performance = verify_results_read_csv(tables / "all_candidate_performance.csv")
    identity = ["modality", "candidate_id"]
    verify_results_check(
        not performance.duplicated(identity).any(),
        "Publication candidate identities are duplicated",
    )
    merged = independent.merge(
        performance,
        on=identity,
        how="outer",
        suffixes=("_checked", "_published"),
        indicator=True,
        validate="one_to_one",
    )
    verify_results_check(
        merged._merge.eq("both").all(), "Publication omits or adds candidate identities"
    )
    for key in (
        "algorithm",
        "selector_id",
        "requested_k",
        "refit_mode",
        "candidate_label",
    ):
        verify_results_check(
            merged[key + "_checked"].equals(merged[key + "_published"]),
            f"Publication candidate identity differs: {key}",
        )
    complete = merged.complete.map(explicit_bool)
    verify_results_check(
        np.array_equal(complete, merged.status.eq("complete")),
        "Publication candidate completeness differs",
    )
    verify_results_check(
        np.array_equal(merged.completed_folds, merged.n_complete_outer_fits),
        "Published successful-fit counts differ",
    )
    for metric in VERIFY_RESULTS_METRICS:
        verify_results_check(
            np.allclose(
                merged[metric + "_checked"],
                merged[metric + "_published"],
                atol=1e-12,
                rtol=1e-12,
                equal_nan=True,
            ),
            f"Published patient-mean {metric} differs",
        )
    expected = verify_results_select_representatives(performance)
    representatives = verify_results_read_csv(tables / "representative_registry.csv")
    key = ["modality", "algorithm", "requested_k"]
    chosen = expected[key + ["candidate_id"]].merge(
        representatives[key + ["candidate_id"]],
        on=key,
        how="outer",
        suffixes=("_expected", "_actual"),
        indicator=True,
        validate="one_to_one",
    )
    verify_results_check(
        chosen._merge.eq("both").all()
        and chosen.candidate_id_expected.eq(chosen.candidate_id_actual).all(),
        "Representative selection does not follow patient-mean AUC/AP/Brier/label ordering",
    )
    verify_results_check(
        representatives.selection_scope.str.contains("posthoc_outer_selected").all(),
        "Representative selection is not identified as post hoc",
    )
    statuses = pd.read_csv(
        root / "results/candidate_statuses.csv",
        float_precision="round_trip",
        usecols=[
            "modality",
            "candidate_id",
            "outer_split",
            "status",
            "requested_k",
            "selected_features",
        ],
    )
    composition = independent_feature_composition(
        statuses,
        representatives,
        verify_results_read_json(root / "protocol.json")["clinical_features"],
    )
    composition_report = verify_results_read_csv(
        tables / "representative_feature_composition.csv"
    )
    composition_columns = list(composition.columns.drop(identity))
    pd.testing.assert_frame_equal(
        composition.set_index(identity)[composition_columns].sort_index(),
        composition_report.set_index(identity)[composition_columns].sort_index(),
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )
    verify_results_check(
        composition_report.composition_scope.eq(
            "selected_features_of_25_completed_outer_refits"
        ).all(),
        "Composition scope differs from fitted subsets",
    )
    best = verify_results_read_csv(tables / "best_observed_k_registry.csv")
    expected_best = expected.sort_values(
        ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
        ascending=[False, False, True, True, True],
        kind="stable",
    ).drop_duplicates(["modality", "algorithm"])
    pd.testing.assert_frame_equal(
        best.set_index(["modality", "algorithm"])[["candidate_id"]].sort_index(),
        expected_best.set_index(["modality", "algorithm"])[
            ["candidate_id"]
        ].sort_index(),
        check_exact=True,
    )
    predictions = verify_results_read_csv(root / "results/predictions.csv")
    selected = predictions.merge(
        expected[identity], on=identity, how="inner", validate="many_to_one"
    )
    average = selected.groupby(identity + ["patient_id"], sort=True).agg(
        y=("y", "first"), probability_raw=("probability_raw", "mean")
    )
    paired = verify_results_read_csv(tables / "paired_representatives_vs_clinical.csv")
    verify_results_check(
        not any("holm" in str(column).lower() for column in paired),
        "Fixed-k report reuses a Holm family",
    )
    expected_comparisons = expected[expected.modality.str.endswith("_Clinical")]
    tested_keys = set()
    for row in paired.itertuples(index=False):
        model = expected[
            (expected.modality == row.modality)
            & (expected.candidate_id == row.candidate_id)
        ]
        verify_results_check(
            len(model) == 1 and row.modality.endswith("_Clinical"),
            "Paired test uses a nonrepresentative model",
        )
        clinical = expected[
            (expected.modality == "Clinical_Only")
            & (expected.algorithm == row.algorithm)
            & (expected.requested_k <= min(int(row.requested_k), 6))
        ]
        verify_results_check(
            not clinical.empty, "Paired test has no available clinical reference"
        )
        reference = clinical.sort_values("requested_k", ascending=False).iloc[0]
        verify_results_check(
            row.clinical_candidate_id == reference.candidate_id
            and row.clinical_k == reference.requested_k,
            "Paired comparison carries forward the wrong clinical k",
        )
        verify_results_check(
            explicit_bool(row.clinical_carried_forward)
            == (row.clinical_k != row.requested_k),
            "Clinical carry-forward disclosure differs",
        )
        a, b = (
            average.loc[(row.modality, row.candidate_id)],
            average.loc[("Clinical_Only", row.clinical_candidate_id)],
        )
        verify_results_check(
            a.index.equals(b.index) and np.array_equal(a.y, b.y) and len(a) == 100,
            "Paired comparison does not use the same100 records",
        )
        test = independent_delong(a.y, a.probability_raw, b.probability_raw)
        verify_results_check(
            abs(row.delong_p_nominal - test["p_value"]) < 1e-10
            and abs(row.delong_se - test["standard_error"]) < 1e-12
            and abs(row.delta_roc_auc - test["delta"]) < 1e-12,
            "Descriptive DeLong result differs",
        )
        verify_results_check(
            "postselection" in row.inference and "not_confirmatory" in row.inference,
            "Paired inference scope is not disclosed",
        )
        tested_keys.add((row.modality, row.candidate_id))
    eligible_comparisons = set()
    for row in expected_comparisons.itertuples(index=False):
        if (
            (expected.modality == "Clinical_Only")
            & (expected.algorithm == row.algorithm)
            & (expected.requested_k <= min(int(row.requested_k), 6))
        ).any():
            eligible_comparisons.add((row.modality, row.candidate_id))
    verify_results_check(
        tested_keys == eligible_comparisons and len(paired) == len(tested_keys),
        "Paired comparison coverage differs",
    )
    top = verify_results_read_csv(tables / "top_combined_vs_clinical.csv")
    expected_top = expected_comparisons.sort_values(
        ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
        ascending=[False, False, True, True, True],
        kind="stable",
    ).iloc[0]
    verify_results_check(
        len(top) == 1
        and (top.iloc[0].modality, top.iloc[0].candidate_id)
        == (expected_top.modality, expected_top.candidate_id),
        "Top combined highlight differs from declared ordering",
    )
    verify_results_check(
        "conditional_fixed_chosen_predictions" in top.iloc[0].interval_scope,
        "Post-selection interval scope differs",
    )
    strongest = verify_results_read_csv(tables / "top_model_vs_best_clinical.csv")
    verify_results_check(
        len(strongest) == 1, "Best-clinical comparison coverage differs"
    )
    row = strongest.iloc[0]
    reference = expected_best[
        (expected_best.modality == "Clinical_Only")
        & (expected_best.algorithm == expected_top.algorithm)
    ].iloc[0]
    verify_results_check(
        (row.modality, row.candidate_id)
        == (expected_top.modality, expected_top.candidate_id)
        and row.clinical_candidate_id == reference.candidate_id
        and row.clinical_k == reference.requested_k,
        "Best-clinical comparison uses a different highlighted model or clinical winner",
    )
    a, b = (
        average.loc[(row.modality, row.candidate_id)],
        average.loc[("Clinical_Only", row.clinical_candidate_id)],
    )
    test = independent_delong(a.y, a.probability_raw, b.probability_raw)
    verify_results_check(
        abs(row.delong_p_nominal - test["p_value"]) < 1e-10
        and abs(row.delta_roc_auc - test["delta"]) < 1e-12,
        "Best-clinical descriptive comparison differs",
    )
    original = verify_results_select_representatives(
        performance[
            (performance.algorithm == "logistic")
            & (performance.refit_mode == "unpenalized_unweighted")
        ]
    )
    original_report = verify_results_read_csv(
        tables / "original_final_fit_representatives.csv"
    )
    pd.testing.assert_frame_equal(
        original.set_index(key)[["candidate_id"]].sort_index(),
        original_report.set_index(key)[["candidate_id"]].sort_index(),
        check_exact=True,
    )
    original_best = original.sort_values(
        ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
        ascending=[False, False, True, True, True],
        kind="stable",
    ).drop_duplicates(["modality", "algorithm"])
    pd.testing.assert_frame_equal(
        original_best.set_index(["modality", "algorithm"])[
            ["candidate_id"]
        ].sort_index(),
        verify_results_read_csv(tables / "original_final_fit_best_observed_k.csv")
        .set_index(["modality", "algorithm"])[["candidate_id"]]
        .sort_index(),
        check_exact=True,
    )
    repeat_rows = []
    for repeat_key, part in selected.groupby(identity + ["repeat"]):
        verify_results_check(
            len(part) == part.patient_id.nunique() == 100,
            "Repeat metrics treat folds as independent records",
        )
        repeat_rows.append(
            dict(zip(identity + ["repeat"], repeat_key), **independent_metrics(part))
        )
    expected_repeat = (
        pd.DataFrame(repeat_rows).set_index(identity + ["repeat"]).sort_index()
    )
    published_repeat = (
        verify_results_read_csv(tables / "representative_repeat_performance.csv")
        .set_index(identity + ["repeat"])
        .sort_index()
    )
    pd.testing.assert_frame_equal(
        expected_repeat[list(VERIFY_RESULTS_METRICS)],
        published_repeat[list(VERIFY_RESULTS_METRICS)],
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )
    repeat_summary = verify_results_read_csv(
        tables / "representative_repeat_summary.csv"
    ).set_index(identity)
    verify_results_check(
        repeat_summary.n_repeats.eq(5).all()
        and repeat_summary.scope.str.contains("not_independent").all(),
        "Repeat summary independence disclosure differs",
    )
    for repeat_key, part in expected_repeat.reset_index().groupby(identity):
        summary = repeat_summary.loc[repeat_key]
        for metric in VERIFY_RESULTS_METRICS:
            for suffix, value in {
                "mean": part[metric].mean(),
                "sd": part[metric].std(ddof=1),
                "min": part[metric].min(),
                "max": part[metric].max(),
            }.items():
                verify_results_check(
                    abs(summary[metric + "_" + suffix] - value) < 1e-12,
                    "Repeat summary statistic differs",
                )
    control_metrics = (
        pd.DataFrame(report["controls"]["metrics"])
        .set_index(["modality", "algorithm"])
        .sort_index()
    )
    published_controls = (
        verify_results_read_csv(tables / "all_feature_control_performance.csv")
        .set_index(["modality", "algorithm"])
        .sort_index()
    )
    pd.testing.assert_frame_equal(
        control_metrics[list(VERIFY_RESULTS_METRICS)],
        published_controls[list(VERIFY_RESULTS_METRICS)],
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )
    current_config = verify_results_read_json(root / "protocol.json")
    if current_config.get("missing_data_policy") == "fixed_completed_mice":
        verify_results_check(
            published_controls.source.eq(
                "newly_refitted_completed_mice_all_feature_control"
            ).all()
            and published_controls.inner_design.eq("5_folds_1_repeat").all(),
            "Publication control source or inner design is stale",
        )
    for filename in (
        "representative_performance.csv",
        "top_combined_vs_clinical.csv",
        "top_model_vs_best_clinical.csv",
    ):
        table = verify_results_read_csv(tables / filename)
        for column in table:
            if column.endswith("_low"):
                high = column[:-4] + "_high"
                verify_results_check(
                    np.isfinite(table[[column, high]]).all().all()
                    and table[column].le(table[high]).all(),
                    "Invalid reported conditional interval",
                )
    manifest_path = root / "publication/publication_manifest.json"
    verify_results_check(manifest_path.is_file(), "Publication manifest is missing")
    publication_manifest = verify_results_read_json(manifest_path)
    assert_hashes(
        {
            item["path"]: item["sha256"]
            for item in publication_manifest["source_artifacts"]
        }
    )
    verify_results_check(
        publication_manifest["probability"] == "raw_only"
        and publication_manifest["validation"]["n_records"] == 100
        and publication_manifest["validation"]["events"] == 15,
        "Publication manifest population or probability type differs",
    )
    if current_config.get("missing_data_policy") == "fixed_completed_mice":
        verify_results_check(
            publication_manifest.get("missing_data_policy") == "fixed_completed_mice"
            and publication_manifest.get("primary_imputation")
            == current_config["primary_imputation"]
            == 1
            and publication_manifest.get("original_mice")
            == current_config["original_mice"]
            and publication_manifest.get("all_feature_control_inner_design")
            == "refitted_5_folds_1_repeat"
            and publication_manifest.get("imputation_inference_scope")
            == "outcome_informed_completed_data_before_CV; no_nested_imputation; sensitivity_not_Rubin_pooled",
            "Publication manifest omits or changes original-MICE imputation and control provenance",
        )
    ranking_comparison = None
    if verify_results_read_json(root / "protocol.json").get("protocol_version") in {
        "2026-10-18-mean-absolute-importance-v1",
        "2026-10-20-original-completed-mice-v1",
    }:
        verify_results_check(
            publication_manifest.get("feature_ranking_rule")
            == "mean_absolute_importance_across_eligible_inner_fits_including_zero; exact_ties_feature_name_only; frequency_descriptive_only",
            "Publication manifest does not disclose the mean-only feature-ranking rule",
        )
        verify_results_check(
            publication_manifest.get("fixed_k_inner_design")
            == "5_folds_5_repeats_25_ranking_fits",
            "Publication manifest declares a different ranking fit design",
        )
        ranking_comparison = verify_prior_ranking_comparisons(
            root, performance, best, publication_manifest
        )
    clinical_utility = None
    if (root / "audit/clinical_utility_plan.json").is_file():
        verify_results_check(
            "clinical_utility" in publication_manifest,
            "Publication omits the clinical assessment manifest",
        )
        verify_results_check(
            publication_manifest["clinical_utility"]
            == verify_results_read_json(root / "audit/clinical_utility_results.json"),
            "Publication clinical assessment manifest differs from its audited results",
        )
        clinical_utility = verify_clinical_utility(root, predictions)
    missing_data = None
    if (root / "audit/missing_data_sensitivity_plan.json").is_file():
        verify_results_check(
            "missing_data_sensitivity" in publication_manifest,
            "Publication omits planned missing-data sensitivity",
        )
        verify_results_check(
            publication_manifest["missing_data_sensitivity"]
            == verify_results_read_json(
                root / "audit/missing_data_sensitivity_results.json"
            ),
            "Publication missing-data manifest differs from its audited results",
        )
        missing_data = verify_missing_data_publication(root)
    pirads = None
    if (root / "audit/pirads_addition_plan.json").is_file():
        verify_results_check(
            "pirads_comparison" in publication_manifest,
            "Publication omits the requested PI-RADS comparison",
        )

        packaged = (root / "publication/reports/publication_draft.pdf").is_file() and (
            root / "publication/tables/analysis_tables.xlsx"
        ).is_file()
        pirads = verify_pirads(root, include_packaged=packaged)
        verify_results_check(
            pirads.get("status") == "passed",
            "Independent PI-RADS comparison verification failed",
        )
    hashes = {
        str(path): verify_results_sha256(path)
        for path in sorted((root / "publication").rglob("*"))
        if path.is_file()
    }
    return dict(
        publication_verification=True,
        publication_file_sha256=hashes,
        publication_candidates=len(performance),
        publication_representatives=len(representatives),
        independent_descriptive_delong_comparisons=len(paired),
        highest_observed_combined=dict(
            modality=expected_top.modality,
            candidate_id=expected_top.candidate_id,
            roc_auc=float(expected_top.roc_auc),
        ),
        clinical_utility_verification=clinical_utility,
        missing_data_sensitivity_verification=missing_data,
        pirads_comparison_verification=pirads,
        prior_frequency_comparison_verification=ranking_comparison,
        interval_verification="Finite ordered bounds and disclosed conditional scope; bootstrap draws are not independently refitted",
    )


def write_report(root, report):
    (root / "audit").mkdir(exist_ok=True)
    base._atomic_json(root / "audit/fixed_k_validation.json", report)


def verify_results_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, type=Path)
    parser.add_argument("--require-publication", action="store_true")
    parser.add_argument("--publication-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args(argv)
    root, started = args.revision.resolve(), time.monotonic()
    report = dict(
        status="running",
        errors=[],
        publication_verification=False,
        validation_scope="Computational validation of exploratory fixed candidates; source independence and unbiased performance after outcome-informed pre-CV imputation are not certified",
    )
    try:
        if args.publication_only:
            report = verify_results_read_json(root / "audit/fixed_k_validation.json")
            verify_results_check(
                report["status"] == "passed",
                "Publication-only validation requires a passed model validation",
            )
            assert_hashes(report["artifact_sha256"])
            report.update(
                verify_publication(root, report),
                status="passed",
                stage="models_and_publication",
            )
            report["publication_validation_elapsed_seconds"] = (
                time.monotonic() - started
            )
            write_report(root, report)
            print(
                json.dumps(
                    {
                        key: report[key]
                        for key in ("status", "stage", "publication_verification")
                    }
                ),
                flush=True,
            )
            return 0
        import prediction_model as fixed

        config = fixed.selection_normalize_config(
            verify_results_read_json(root / "protocol.json")
        )
        verify_results_check(
            base.stable_hash(
                verify_results_read_json(root / "results/resolved_config.json")
            )
            == base.stable_hash(config),
            "Resolved configuration differs from protocol",
        )
        datasets = base.load_and_validate_data(config, root / "data")
        splits, input_evidence = verify_design(root, config, datasets)
        controls = verify_controls(root, config, datasets, splits)
        all_predictions, all_statuses, all_records = [], [], []
        model_count = ranking_fits = 0
        checkpoint_hashes = {}
        tasks = [
            (root, modality, index, datasets[modality], train, test, config)
            for modality in sorted(datasets)
            for index, (train, test) in enumerate(splits)
        ]
        for arguments, result in zip(tasks, checkpoint_results(tasks, args.workers)):
            modality, index = arguments[1:3]
            all_predictions.append(result["predictions"])
            all_statuses.append(result["statuses"])
            all_records.extend(result["records"])
            model_count += result["model_count"]
            ranking_fits += result["ranking_fits"]
            checkpoint_hashes[
                str(
                    root
                    / "results/checkpoints"
                    / modality
                    / f"outer_{index:03d}/manifest.json"
                )
            ] = result["checkpoint_manifest_sha256"]
            if index == 24:
                print(
                    json.dumps(
                        dict(
                            event="verified_modality",
                            modality=modality,
                            models=model_count,
                        )
                    ),
                    flush=True,
                )
        combined = verify_results_read_csv(root / "results/predictions.csv")
        statuses = verify_results_read_csv(root / "results/candidate_statuses.csv")
        pd.testing.assert_frame_equal(
            combined, pd.concat(all_predictions, ignore_index=True), check_exact=True
        )
        assert_named_table_equal(statuses, pd.concat(all_statuses, ignore_index=True))
        verify_results_check(
            verify_results_read_json(root / "results/candidates.json") == all_records,
            "Aggregated candidate JSON differs from checkpoints",
        )
        verify_results_check(
            len(all_records) == 79200
            and ranking_fits == 65625
            and len(checkpoint_hashes) == 175,
            "Production candidate/ranking/checkpoint coverage differs",
        )
        registry = candidate_registry(statuses, combined, datasets, splits)
        verify_results_check(
            len(registry) == 3168, "Full fixed candidate registry differs"
        )
        aggregation = verify_results_read_json(
            root / "results/aggregation_manifest.json"
        )
        verify_results_check(
            aggregation["candidate_fold_records"] == len(all_records)
            and aggregation["successful_candidate_folds"] == model_count
            and aggregation["prediction_rows"] == len(combined),
            "Aggregation counts differ",
        )
        ranking_index = verify_results_read_json(root / "results/ranking_index.json")
        verify_results_check(len(ranking_index) == 175, "Ranking index is incomplete")
        assert_hashes(
            {
                str(root / "results" / row["rankings_path"]): row["sha256"]
                for row in ranking_index
            }
        )
        independent_path = root / "audit/fixed_k_independent_candidate_metrics.csv"
        registry.to_csv(independent_path, index=False, float_format="%.17g")
        artifacts = [
            root / "protocol.json",
            root / "code/prediction_model.py",
            root / "code/prediction_model.py",
            root / "results/predictions.csv",
            root / "results/candidate_statuses.csv",
            root / "results/candidates.json",
            root / "results/aggregation_manifest.json",
            root / "results/outer_splits.json",
            root / "results/resolved_config.json",
            root / "results/all_feature_control_manifest.json",
            independent_path,
        ]
        report.update(
            status="passed",
            stage="models",
            record_count=100,
            recorded_events=15,
            expected_checkpoints=175,
            candidate_fold_records=len(statuses),
            total_fixed_candidates=len(registry),
            complete_fixed_candidates=int(registry.complete.sum()),
            unavailable_fixed_candidates=int((~registry.complete).sum()),
            reproduced_final_models=model_count,
            ranking_inner_fits=ranking_fits,
            prediction_rows=len(combined),
            predictions_per_record_per_complete_candidate=5,
            complete_candidate_metrics="AUC, average precision and Brier on within-record means of five held-out probabilities",
            ranking_verification_scope="All65,625 inner-fit memberships, independently reconstructed training-local eligibility, full eligible importance lists including zeros, diagnostic top15 consistency and mean-only aggregation; selector models not refitted",
            input_verification=input_evidence,
            controls=controls,
            protocol_sha256=verify_results_sha256(root / "protocol.json"),
            engine_sha256=verify_results_sha256(root / "code/prediction_model.py"),
            utility_engine_sha256=verify_results_sha256(
                root / "code/prediction_model.py"
            ),
            combined_predictions_sha256=verify_results_sha256(
                root / "results/predictions.csv"
            ),
            candidate_statuses_sha256=verify_results_sha256(
                root / "results/candidate_statuses.csv"
            ),
            results_aggregation_manifest_sha256=verify_results_sha256(
                root / "results/aggregation_manifest.json"
            ),
            artifact_sha256={
                **{str(path): verify_results_sha256(path) for path in artifacts},
                **checkpoint_hashes,
                **input_evidence["input_file_sha256"],
                **controls["source_artifact_sha256"],
            },
            unavailable_reasons=Counter(
                statuses.loc[statuses.status.eq("unavailable"), "reason"]
            ).most_common(),
            verification_workers=args.workers,
            elapsed_seconds=time.monotonic() - started,
        )
        if args.require_publication:
            report.update(
                verify_publication(root, report), stage="models_and_publication"
            )
        write_report(root, report)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "status",
                        "stage",
                        "complete_fixed_candidates",
                        "reproduced_final_models",
                    )
                }
            ),
            flush=True,
        )
        return 0
    except Exception as error:
        report.update(
            status="failed",
            errors=[f"{type(error).__name__}: {error}"],
            elapsed_seconds=time.monotonic() - started,
        )
        write_report(root, report)
        raise


# Verify sensitivity


verify_sensitivity_check = verify_results_check
verify_sensitivity_read_json = verify_results_read_json
verify_sensitivity_read_csv = verify_results_read_csv
verify_sensitivity_sha = verify_results_sha256


def independent_mean_ranking(full_rows, top_rows, n_fits):
    """Reconstruct means from all eligible fits; top-list frequency never sorts."""
    if not full_rows:
        return []
    table = pd.DataFrame(full_rows)
    verify_sensitivity_check(
        not table.duplicated(["inner_split", "feature"]).any(),
        "Duplicate feature importance within an inner fit",
    )
    verify_sensitivity_check(
        np.isfinite(table[["coefficient", "abs_coefficient"]].to_numpy()).all()
        and table.abs_coefficient.ge(0).all(),
        "Invalid full feature importance",
    )
    grouped = table.groupby("feature", sort=True).agg(
        eligible_count=("feature", "size"),
        mean_abs_coefficient=("abs_coefficient", "mean"),
        mean_coefficient=("coefficient", "mean"),
        median_coefficient=("coefficient", "median"),
        max_abs_coefficient=("abs_coefficient", "max"),
        mean_rank=("feature_rank", "mean"),
        best_rank=("feature_rank", "min"),
        positive_count=("coefficient", lambda x: int((x > 0).sum())),
        negative_count=("coefficient", lambda x: int((x < 0).sum())),
        zero_count=("coefficient", lambda x: int((x == 0).sum())),
    )
    diagnostic = pd.DataFrame(top_rows)
    counts = (
        diagnostic.groupby("feature").size()
        if len(diagnostic)
        else pd.Series(dtype=int)
    )
    appearance_means = (
        diagnostic.groupby("feature").abs_coefficient.mean()
        if len(diagnostic)
        else pd.Series(dtype=float)
    )
    grouped["selected_count"] = counts.reindex(grouped.index, fill_value=0).astype(int)
    grouped["selection_frequency"] = grouped.selected_count / n_fits
    grouped["eligibility_frequency"] = grouped.eligible_count / n_fits
    grouped["mean_abs_importance_among_top15"] = appearance_means.reindex(grouped.index)
    grouped["sign_stability"] = (
        grouped[["positive_count", "negative_count", "zero_count"]].max(axis=1)
        / grouped.eligible_count
    )
    result = grouped.reset_index().sort_values(
        ["mean_abs_coefficient", "feature"], ascending=[False, True], kind="mergesort"
    )
    return result.to_dict(orient="records")


def expected_partition(split, complete_ids, scenario):
    verify_sensitivity_check(
        scenario
        in {
            "imputation_1",
            "imputation_2",
            "imputation_3",
            "imputation_4",
            "imputation_5",
            "complete_case",
        },
        "Unknown sensitivity scenario",
    )
    complete = set(complete_ids)
    return {
        name: [
            pid for pid in split[name] if scenario != "complete_case" or pid in complete
        ]
        for name in ("training_ids", "evaluation_ids")
    }


def verify_preprocessing_metadata(
    metadata, training, scenario, algorithm, filter_features
):
    verify_sensitivity_check(
        metadata["scenario"] == scenario
        and metadata["filter_features"] == filter_features,
        "Sensitivity preprocessing scenario or filtering differs",
    )
    verify_sensitivity_check(
        np.isfinite(training.to_numpy(float)).all(),
        "Completed input contains missing or nonfinite values",
    )
    verify_sensitivity_check(
        metadata["n_input_features"] == training.shape[1]
        and metadata["missing_training_values"] == 0,
        "Sensitivity completed input counts differ",
    )
    verify_sensitivity_check(
        metadata["missing_data_policy"] == "fixed_completed_mice"
        and metadata["imputation_fitted"] is False
        and metadata["completed_input_values_preserved"] is True
        and metadata["derived_training_imputation_counts"] == {},
        "Sensitivity fitted an imputer or changed completed clinical values",
    )
    verify_sensitivity_check(
        bool(metadata["scaled"]) == (algorithm == "logistic"),
        "Sensitivity scaling policy differs",
    )
    return training.to_numpy(float)


def verify_outer_processor(
    processor, training, evaluation, scenario, algorithm, config
):
    raw = verify_preprocessing_metadata(
        processor.metadata, training, scenario, algorithm, False
    )
    verify_sensitivity_check(
        processor.feature_names_in == list(training.columns)
        and processor.feature_names == list(training.columns)
        and np.array_equal(processor.retained_indices, np.arange(training.shape[1])),
        "Sensitivity final preprocessing refilters or reorders the full feature pool",
    )
    verify_sensitivity_check(
        processor.imputer is None, "Sensitivity unexpectedly fitted an imputer"
    )
    verify_sensitivity_check(
        processor.derived_features == config.get("derived_features", {}),
        "Sensitivity derived-density rule changed",
    )
    predicted = evaluation.to_numpy(float)
    verify_sensitivity_check(
        np.isfinite(predicted).all(), "Completed evaluation data contain missing values"
    )
    if algorithm == "logistic":
        verify_sensitivity_check(
            processor.scaler is not None
            and np.allclose(
                processor.scaler.mean_, raw.mean(axis=0), atol=1e-12, rtol=1e-12
            )
            and np.allclose(
                processor.scaler.var_, raw.var(axis=0), atol=1e-12, rtol=1e-12
            ),
            "Sensitivity scaler was not fitted exclusively to the training data",
        )
        expected = (predicted - processor.scaler.mean_) / processor.scaler.scale_
    else:
        verify_sensitivity_check(
            processor.scaler is None,
            "Sensitivity XGBoost unexpectedly standardizes features",
        )
        expected = predicted
    actual = processor.transform(evaluation)
    verify_sensitivity_check(
        np.allclose(actual, expected, atol=1e-12, rtol=1e-12),
        "Sensitivity evaluation transformation changed completed values",
    )
    expected_hash = hashlib.sha256(
        json.dumps(list(training.columns)).encode()
    ).hexdigest()
    verify_sensitivity_check(
        processor.metadata["retained_features_sha256"] == expected_hash,
        "Sensitivity full feature pool hash differs",
    )
    return actual


def independently_completed_frame(root, modality, config, scenario):
    number = 1 if scenario == "complete_case" else int(scenario.rsplit("_", 1)[1])
    original = verify_sensitivity_read_csv(
        root / "source/original_clinical.csv"
    ).set_index("patient_id")
    completed = verify_sensitivity_read_csv(
        root / f"source/clinical_imputation_{number}.csv"
    ).set_index("patient_id")
    frame = verify_sensitivity_read_csv(
        root / "data" / config["modalities"][modality]
    ).set_index("patient_id")
    verify_sensitivity_check(
        not original.index.duplicated().any()
        and not completed.index.duplicated().any()
        and not frame.index.duplicated().any()
        and set(original.index) == set(completed.index) == set(frame.index),
        "Completed sensitivity data do not have identical patient IDs",
    )
    completed, original = completed.loc[frame.index], original.loc[frame.index]
    verify_sensitivity_check(
        list(completed.columns) == list(original.columns)
        and np.array_equal(completed.y, original.y)
        and np.array_equal(frame.y, original.y),
        "Completed data changed clinical schema or analysis labels",
    )
    names = [name for name in completed.columns if name != "y"]
    raw, values = original[names].to_numpy(float), completed[names].to_numpy(float)
    observed = np.isfinite(raw)
    verify_sensitivity_check(
        np.isfinite(values).all() and np.array_equal(values[observed], raw[observed]),
        "Completed data altered observed features or retain missing values",
    )
    missing = original.PSA_Total.isna()
    verify_sensitivity_check(
        np.allclose(
            completed.loc[missing, "PSA_Density"],
            completed.loc[missing, "PSA_Total"]
            / completed.loc[missing, "Prostate_Volume"],
            atol=1e-14,
            rtol=1e-12,
        ),
        "Completed PSA density differs from PSA divided by volume",
    )
    frame.loc[:, names] = completed[names]
    verify_sensitivity_check(
        np.isfinite(frame.to_numpy(float)).all(), "Scenario contains nonfinite values"
    )
    return frame


def verify_one(
    root, directory, scenario, target, index, plan, config, datasets, splits, artifacts
):
    manifest_path = directory / "manifest.json"
    manifest = verify_sensitivity_read_json(manifest_path)
    identity = manifest["identity"]
    source = (
        root
        / "results/checkpoints"
        / target["modality"]
        / f"outer_{index:03d}/rankings.json"
    )
    expected_identity = dict(
        scenario=scenario,
        target=target,
        outer_split=index,
        engine_sha256=verify_sensitivity_sha(root / "code/analyze_results.py"),
        utility_sha256=verify_sensitivity_sha(root / "code/prediction_model.py"),
        fixed_engine_sha256=verify_sensitivity_sha(root / "code/prediction_model.py"),
        plan_sha256=verify_sensitivity_sha(
            root / "audit/missing_data_sensitivity_plan.json"
        ),
        data_sha256=verify_sensitivity_sha(
            root / "data" / config["modalities"][target["modality"]]
        ),
        original_rankings_sha256=verify_sensitivity_sha(source),
        completed_clinical_sha256=verify_sensitivity_sha(
            root
            / f"source/clinical_imputation_{1 if scenario == 'complete_case' else int(scenario.rsplit('_', 1)[1])}.csv"
        ),
        original_clinical_sha256=verify_sensitivity_sha(
            root / "source/original_clinical.csv"
        ),
    )
    verify_sensitivity_check(
        identity == expected_identity,
        "Sensitivity checkpoint identity differs from the frozen inputs",
    )
    artifacts[str(manifest_path.resolve())] = verify_sensitivity_sha(manifest_path)
    artifacts[str(source.resolve())] = verify_sensitivity_sha(source)
    for name, digest in manifest["files"].items():
        path = directory / name
        verify_sensitivity_check(
            verify_sensitivity_sha(path) == digest,
            "Sensitivity checkpoint artifact hash differs: " + name,
        )
        artifacts[str(path.resolve())] = digest
    record = verify_sensitivity_read_json(directory / "fit.json")
    ranking = verify_sensitivity_read_json(directory / "rankings.json")
    predictions = verify_sensitivity_read_csv(directory / "predictions.csv")
    frame = datasets[(scenario, target["modality"])]
    names = frame.columns.drop("y").tolist()
    complete_ids = [pid for pid in frame.index if pid not in plan["missing_ids"]]
    expected_ids = expected_partition(splits[index], complete_ids, scenario)
    for key, value in target.items():
        verify_sensitivity_check(
            record[key] == value,
            "Sensitivity procedure changed a locked target field: " + key,
        )
    verify_sensitivity_check(
        record["scenario"] == scenario
        and record["outer_split"] == index
        and record["repeat"] == index // 5
        and record["fold"] == index % 5,
        "Sensitivity repeat or fold indexing differs",
    )
    verify_sensitivity_check(
        record["training_ids"] == expected_ids["training_ids"]
        and record["evaluation_ids"] == expected_ids["evaluation_ids"],
        "Sensitivity outer membership or original row order changed",
    )
    training, evaluation = (
        frame.loc[record["training_ids"]],
        frame.loc[record["evaluation_ids"]],
    )
    verify_sensitivity_check(
        record["training_n"] == len(training)
        and record["training_events"] == int(training.y.sum())
        and record["evaluation_n"] == len(evaluation)
        and record["evaluation_events"] == int(evaluation.y.sum()),
        "Sensitivity outer sample counts differ",
    )
    expected_seed = config["seed"] + 200003 + index * 1009
    verify_sensitivity_check(
        record["seed"] == expected_seed
        and record["parameters"]["random_state"] == expected_seed,
        "Sensitivity final model seed differs from the original procedure",
    )
    parameters = record["parameters"]
    if target["algorithm"] == "xgboost":
        for key, value in target["selector_parameters"].items():
            verify_sensitivity_check(
                parameters[key] == value,
                "Sensitivity XGBoost changes a frozen hyperparameter",
            )
        verify_sensitivity_check(
            np.isclose(
                parameters["scale_pos_weight"],
                (len(training) - training.y.sum()) / training.y.sum(),
            ),
            "Sensitivity XGBoost class weighting is not training-local",
        )
    elif target["refit_mode"] == "penalized_balanced":
        counts = training.y.value_counts()
        balanced = {str(label): len(training) / (2 * counts[label]) for label in (0, 1)}
        multiplier = (
            max(balanced.values())
            if config["logistic_weight_normalization"] == "max_one_equivalent_C"
            else 1.0
        )
        verify_sensitivity_check(
            parameters["penalty"] == "elasticnet"
            and parameters["solver"] == "saga"
            and parameters["l1_ratio"] == target["selector_parameters"]["l1_ratio"]
            and np.isclose(
                parameters["C"], target["selector_parameters"]["C"] * multiplier
            ),
            "Sensitivity logistic refit changes its frozen penalty or equivalent C",
        )
        if config["logistic_weight_normalization"] == "max_one_equivalent_C":
            verify_sensitivity_check(
                all(
                    np.isclose(parameters["class_weight"][label], value / multiplier)
                    for label, value in balanced.items()
                ),
                "Sensitivity logistic class weighting is not training-local",
            )
    else:
        expected_weight = (
            "balanced" if target["refit_mode"] == "unpenalized_balanced" else None
        )
        verify_sensitivity_check(
            parameters["penalty"] is None
            and parameters["solver"] == "lbfgs"
            and parameters["class_weight"] == expected_weight,
            "Sensitivity unpenalized refit changes its frozen weighting mode",
        )
    verify_preprocessing_metadata(
        record["preprocessing"], training[names], scenario, target["algorithm"], False
    )
    verify_sensitivity_check(
        ranking["selector_id"] == target["selector_id"]
        and ranking["selector_parameters"] == target["selector_parameters"],
        "Sensitivity feature ranking changes the frozen selector",
    )
    original = next(
        row
        for row in verify_sensitivity_read_json(source)
        if row["selector_id"] == target["selector_id"]
    )
    verify_sensitivity_check(
        len(ranking["inner_fits"]) == 25,
        "Sensitivity ranking has incomplete inner coverage",
    )
    training_set = set(record["training_ids"])
    top_rows, full_rows = [], []
    for inner, old in zip(ranking["inner_fits"], original["inner_fits"]):
        verify_sensitivity_check(
            inner["inner_split"] == old["inner_split"] and inner["seed"] == old["seed"],
            "Sensitivity inner index or seed changed",
        )
        verify_sensitivity_check(
            inner["training_ids"]
            == [pid for pid in old["training_ids"] if pid in training_set]
            and inner["validation_ids"]
            == [pid for pid in old["validation_ids"] if pid in training_set],
            "Sensitivity inner membership was regenerated or reordered",
        )
        verify_sensitivity_check(
            not set(inner["training_ids"]) & set(inner["validation_ids"])
            and set(inner["training_ids"]) | set(inner["validation_ids"])
            == training_set,
            "Sensitivity inner partition overlaps or omits outer training records",
        )
        inner_training = frame.loc[inner["training_ids"]]
        verify_sensitivity_check(
            inner["training_n"] == len(inner_training)
            and inner["training_events"] == int(inner_training.y.sum()),
            "Sensitivity inner sample counts differ",
        )
        verify_preprocessing_metadata(
            inner["preprocessing"],
            inner_training[names],
            scenario,
            target["algorithm"],
            True,
        )
        verify_sensitivity_check(
            all(row["feature"] in names for row in inner["top_features"]),
            "Sensitivity ranking refers to an unknown predictor",
        )
        top_rows.extend(
            dict(row, inner_split=inner["inner_split"]) for row in inner["top_features"]
        )
        full = inner["feature_importances"]
        if inner["status"] == "complete":
            verify_sensitivity_check(
                len(full) == inner["preprocessing"]["n_after_correlation"],
                "Sensitivity full importance omits eligible predictors",
            )
            retained_set = {row["feature"] for row in full}
            retained_order = [name for name in names if name in retained_set]
            verify_sensitivity_check(
                hashlib.sha256(json.dumps(retained_order).encode()).hexdigest()
                == inner["preprocessing"]["retained_features_sha256"],
                "Full-importance features differ from training preprocessing",
            )
        verify_sensitivity_check(
            all(row["feature"] in names for row in full),
            "Unknown full-importance feature",
        )
        expected_order = sorted(
            full, key=lambda row: (-row["abs_coefficient"], row["feature"])
        )
        verify_sensitivity_check(
            [row["feature"] for row in full]
            == [row["feature"] for row in expected_order]
            and [row["feature_rank"] for row in full] == list(range(1, len(full) + 1)),
            "Full-importance ranking has an invalid order or rank",
        )
        if target["algorithm"] == "logistic":
            verify_sensitivity_check(
                all(
                    np.isclose(
                        row["abs_coefficient"],
                        abs(row["coefficient"]),
                        atol=1e-12,
                        rtol=1e-12,
                    )
                    for row in full
                ),
                "Logistic absolute importance differs from its coefficient",
            )
        expected_top = [
            row
            for row in full
            if target["algorithm"] != "logistic"
            or row["abs_coefficient"] > config["ranking_zero_tolerance"]
        ][: config["ranking_top_n"]]
        verify_sensitivity_check(
            inner["top_features"] == expected_top,
            "Diagnostic top-list entries disagree with full importances",
        )
        full_rows.extend(dict(row, inner_split=inner["inner_split"]) for row in full)
    aggregate = independent_mean_ranking(full_rows, top_rows, 25)
    verify_zero_policy(top_rows, target["algorithm"], config["ranking_zero_tolerance"])
    eligible = [
        row
        for row in aggregate
        if target["algorithm"] != "logistic"
        or row["mean_abs_coefficient"] > config["ranking_zero_tolerance"]
    ]
    verify_sensitivity_check(
        ranking["ranked_features"]
        == [row["feature"] for row in eligible[: config["ranking_top_n"]]],
        "Sensitivity ordering does not use eligible-fit mean importance alone",
    )
    verify_sensitivity_check(
        len(ranking["aggregate_features"]) == len(aggregate),
        "Sensitivity aggregate ranking coverage differs",
    )
    for actual, expected in zip(ranking["aggregate_features"], aggregate):
        for name in (
            "feature",
            "selected_count",
            "eligible_count",
            "best_rank",
            "positive_count",
            "negative_count",
            "zero_count",
        ):
            verify_sensitivity_check(
                actual[name] == expected[name],
                "Sensitivity aggregate rank differs: " + name,
            )
        for name in (
            "selection_frequency",
            "eligibility_frequency",
            "mean_abs_coefficient",
            "mean_coefficient",
            "median_coefficient",
            "max_abs_coefficient",
            "mean_rank",
            "sign_stability",
        ):
            verify_sensitivity_check(
                np.isclose(actual[name], expected[name], atol=1e-12, rtol=1e-12),
                "Sensitivity aggregate rank differs: " + name,
            )
        diagnostic_mean = actual["mean_abs_importance_among_top15"]
        expected_mean = expected["mean_abs_importance_among_top15"]
        verify_sensitivity_check(
            (diagnostic_mean is None and pd.isna(expected_mean))
            or (
                diagnostic_mean is not None
                and np.isclose(diagnostic_mean, expected_mean, atol=1e-12, rtol=1e-12)
            ),
            "Top-list descriptive mean differs",
        )
    verify_sensitivity_check(
        record["status"] == manifest["status"]
        and record["reason"] == manifest["reason"],
        "Sensitivity checkpoint availability differs from its fit record",
    )
    if record["status"] == "complete":
        verify_sensitivity_check(
            record["selected_features"]
            == ranking["ranked_features"][: target["requested_k"]]
            and len(record["selected_features"]) == target["requested_k"],
            "Sensitivity final model changes k or its ranked prefix",
        )
        verify_sensitivity_check(
            ranking["status"] == "complete"
            and all(row["status"] == "complete" for row in ranking["inner_fits"]),
            "Sensitivity final model conceals an unavailable selector",
        )
        verify_sensitivity_check(
            record["eligibility"]["eligible"] is True,
            "Sensitivity final model failed estimation eligibility",
        )
        verify_sensitivity_check(
            set(manifest["files"])
            == {"fit.json", "rankings.json", "predictions.csv", "model.joblib"},
            "Sensitivity successful checkpoint lacks its saved model",
        )
        bundle = joblib.load(directory / "model.joblib")
        actual_parameters = bundle["model"].get_params()
        for name, value in parameters.items():
            verify_sensitivity_check(
                name in actual_parameters
                and json.dumps(actual_parameters[name], sort_keys=True)
                == json.dumps(value, sort_keys=True),
                "Sensitivity saved model parameters differ from the fit record: "
                + name,
            )
        processor = bundle["processor"]
        verify_sensitivity_check(
            processor.metadata == record["preprocessing"],
            "Saved sensitivity preprocessing metadata differs",
        )
        transformed = verify_outer_processor(
            processor,
            training[names],
            evaluation[names],
            scenario,
            target["algorithm"],
            config,
        )
        selected = np.asarray(
            [names.index(name) for name in record["selected_features"]]
        )
        verify_sensitivity_check(
            np.array_equal(bundle["selected_indices"], selected)
            and bundle["selected_features"] == record["selected_features"],
            "Sensitivity saved model uses a different selected subset",
        )
        verify_sensitivity_check(
            predictions.patient_id.tolist() == record["evaluation_ids"]
            and np.array_equal(predictions.y, evaluation.y),
            "Sensitivity held-out labels or order differ",
        )
        for column, value in (
            ("scenario", scenario),
            ("target_id", target["target_id"]),
            ("outer_split", index),
            ("repeat", index // 5),
            ("fold", index % 5),
        ):
            verify_sensitivity_check(
                predictions[column].eq(value).all(),
                "Sensitivity prediction identity differs: " + column,
            )
        probability = bundle["model"].predict_proba(transformed[:, selected])[:, 1]
        verify_sensitivity_check(
            np.isfinite(probability).all()
            and ((probability >= 0) & (probability <= 1)).all()
            and np.allclose(
                predictions.probability_raw, probability, atol=1e-12, rtol=1e-12
            ),
            "Sensitivity saved model does not reproduce its held-out predictions",
        )
    else:
        verify_sensitivity_check(
            record["status"] == "unavailable"
            and len(predictions) == 0
            and "model.joblib" not in manifest["files"],
            "Unavailable sensitivity fit retains reportable predictions or a substituted model",
        )
    return record, predictions


def verify_sensitivity_verify(root):
    root, started = Path(root).resolve(), time.monotonic()
    plan_path = root / "audit/missing_data_sensitivity_plan.json"
    plan, config = (
        verify_sensitivity_read_json(plan_path),
        verify_sensitivity_read_json(root / "protocol.json"),
    )
    assert_hashes(
        {
            str(root / path): value
            for path, value in plan["protected_input_sha256"].items()
        }
    )
    verify_sensitivity_check(
        plan["primary_analysis_unchanged"] is True
        and plan["scenarios"]
        == [
            "imputation_2",
            "imputation_3",
            "imputation_4",
            "imputation_5",
            "complete_case",
        ],
        "Missing-data sensitivity changes the planned analysis",
    )
    verify_sensitivity_check(
        len(plan["targets"]) == 6
        and len({target["target_id"] for target in plan["targets"]}) == 6,
        "Missing-data sensitivity target coverage differs",
    )
    verify_sensitivity_check(
        plan["ranking"]
        == "mean_abs_over_all_eligible_inner_fits_including_zeros_desc_feature_name_asc_frequency_descriptive_only",
        "Sensitivity plan does not use the current mean-only ranking",
    )
    metrics_path = Path(plan["target_metrics_path"])
    verify_sensitivity_check(
        verify_sensitivity_sha(metrics_path) == plan["target_metrics_sha256"],
        "Target-selection metrics changed after plan preparation",
    )
    metrics = verify_sensitivity_read_csv(metrics_path)
    metrics = metrics[metrics.status.eq("complete")].sort_values(
        ["roc_auc", "average_precision", "brier", "requested_k", "candidate_label"],
        ascending=[False, False, True, True, True],
        kind="stable",
    )
    by_role = {target["target_id"]: target for target in plan["targets"]}
    for role, target in by_role.items():
        candidates = metrics[metrics.algorithm.eq(target["algorithm"])]
        candidates = (
            candidates[candidates.modality.str.endswith("_Clinical")]
            if role.startswith("combined")
            else candidates[candidates.modality.eq("Clinical_Only")]
        )
        if role == "combined_lr_unweighted":
            candidates = candidates[candidates.refit_mode.eq("unpenalized_unweighted")]
        if role == "clinical_lr_matched_k":
            candidates = candidates[
                candidates.requested_k.le(min(by_role["combined_lr"]["requested_k"], 6))
            ]
            candidates = candidates[
                candidates.requested_k.eq(candidates.requested_k.max())
            ]
        verify_sensitivity_check(
            len(candidates) > 0
            and candidates.iloc[0].candidate_id == target["candidate_id"]
            and candidates.iloc[0].modality == target["modality"],
            "Sensitivity target role differs from the declared primary selection: "
            + role,
        )
    verify_sensitivity_check(
        config["missing_data_policy"] == "fixed_completed_mice"
        and plan["baseline"]
        == "original_mice_imputation_1_fixed_completed_predictions",
        "Sensitivity does not use original completed MICE data",
    )
    datasets = {
        (scenario, modality): independently_completed_frame(
            root, modality, config, scenario
        )
        for scenario in ["imputation_1"] + plan["scenarios"]
        for modality in {target["modality"] for target in plan["targets"]}
    }
    clinical = verify_sensitivity_read_csv(
        root / "source/original_clinical.csv"
    ).set_index("patient_id")
    missing = clinical.index[clinical.drop(columns="y").isna().any(axis=1)].tolist()
    verify_sensitivity_check(
        set(missing) == set(plan["missing_ids"])
        and len(missing) == 7
        and clinical.loc[missing].y.eq(0).all(),
        "Missing-data cohort definition differs",
    )
    complete_ids = clinical.index.difference(missing).tolist()
    verify_sensitivity_check(
        len(complete_ids) == plan["complete_case_records"] == 93
        and int(clinical.loc[complete_ids].y.sum())
        == plan["complete_case_events"]
        == 15,
        "Complete-case cohort counts differ",
    )
    splits = verify_sensitivity_read_json(root / "results/outer_splits.json")
    artifacts = {
        str((root / path).resolve()): value
        for path, value in plan["protected_input_sha256"].items()
    }
    artifacts[str(metrics_path.resolve())] = verify_sensitivity_sha(metrics_path)
    for path in (
        plan_path,
        root / "code/analyze_results.py",
        Path(__file__),
    ):
        artifacts[str(path.resolve())] = verify_sensitivity_sha(path)
    pilot_path = root / "audit/missing_data_sensitivity_pilot.json"
    pilot = verify_sensitivity_read_json(pilot_path)
    verify_sensitivity_check(
        pilot["status"] == "passed"
        and pilot["plan_sha256"] == verify_sensitivity_sha(plan_path)
        and pilot["engine_sha256"]
        == verify_sensitivity_sha(root / "code/analyze_results.py"),
        "Sensitivity imputation-1 pilot is absent or stale",
    )
    artifacts[str(pilot_path.resolve())] = verify_sensitivity_sha(pilot_path)
    original_predictions = verify_sensitivity_read_csv(root / "results/predictions.csv")
    pilot_max_difference = 0.0
    for target in plan["targets"]:
        directory = (
            root
            / "sensitivity/missing_data/pilot/imputation_1"
            / target["target_id"]
            / "outer_000"
        )
        record, predicted = verify_one(
            root,
            directory,
            "imputation_1",
            target,
            0,
            plan,
            config,
            datasets,
            splits,
            artifacts,
        )
        reference = original_predictions[
            (original_predictions.modality == target["modality"])
            & (original_predictions.candidate_id == target["candidate_id"])
            & (original_predictions.outer_split == 0)
        ].set_index("patient_id")
        new = predicted.set_index("patient_id").loc[reference.index]
        difference = float(
            np.max(np.abs(new.probability_raw - reference.probability_raw))
        )
        verify_sensitivity_check(
            difference <= 1e-12,
            "Imputation-1 pilot does not reproduce the saved primary predictions",
        )
        old_path = (
            root
            / "results/checkpoints"
            / target["modality"]
            / "outer_000/candidates.json"
        )
        old_record = next(
            row
            for row in verify_sensitivity_read_json(old_path)
            if row["candidate_id"] == target["candidate_id"]
        )
        for field in (
            "candidate_id",
            "algorithm",
            "refit_mode",
            "requested_k",
            "selector_id",
            "selector_index",
            "selector_parameters",
        ):
            verify_sensitivity_check(
                target[field] == old_record[field],
                "Sensitivity target differs from its existing fixed procedure",
            )
        verify_sensitivity_check(
            record["selected_features"] == old_record["selected_features"],
            "Imputation-1 pilot does not reproduce the saved primary features",
        )
        artifacts[str(old_path.resolve())] = verify_sensitivity_sha(old_path)
        pilot_max_difference = max(pilot_max_difference, difference)
    base = root / "sensitivity/missing_data"
    results_path = base / "results_manifest.json"
    results = verify_sensitivity_read_json(results_path)
    verify_sensitivity_check(
        results["status"] == "complete"
        and results["plan_sha256"] == verify_sensitivity_sha(plan_path)
        and results["engine_sha256"]
        == verify_sensitivity_sha(root / "code/analyze_results.py"),
        "Sensitivity aggregate is incomplete or uses stale inputs",
    )
    assert_hashes(results["output_sha256"])
    assert_hashes(results["checkpoint_manifest_sha256"])
    records, prediction_parts = [], []
    for scenario in plan["scenarios"]:
        for target in plan["targets"]:
            for index in range(25):
                directory = (
                    base
                    / "checkpoints"
                    / scenario
                    / target["target_id"]
                    / f"outer_{index:03d}"
                )
                record, predictions = verify_one(
                    root,
                    directory,
                    scenario,
                    target,
                    index,
                    plan,
                    config,
                    datasets,
                    splits,
                    artifacts,
                )
                records.append(record)
                if len(predictions):
                    prediction_parts.append(predictions)
            print(
                json.dumps(
                    dict(
                        verified_scenario=scenario,
                        target=target["target_id"],
                        outer_fits=len(records),
                    )
                ),
                flush=True,
            )
    predicted = verify_sensitivity_read_csv(base / "predictions.csv")
    reconstructed = (
        pd.concat(prediction_parts, ignore_index=True)
        if prediction_parts
        else predicted.iloc[:0]
    )
    pd.testing.assert_frame_equal(predicted, reconstructed, check_exact=True)
    statuses = verify_sensitivity_read_csv(base / "fit_statuses.csv")
    expected_statuses = pd.DataFrame(
        [
            {
                key: json.dumps(value, sort_keys=True)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            for row in records
        ]
    )
    pd.testing.assert_frame_equal(
        statuses,
        expected_statuses.loc[:, statuses.columns],
        check_exact=True,
        check_dtype=False,
    )
    patient = verify_sensitivity_read_csv(base / "patient_predictions.csv")
    expected_groups = []
    for (scenario, target_id), fits in statuses.groupby(["scenario", "target_id"]):
        actual = patient[
            (patient.scenario == scenario) & (patient.target_id == target_id)
        ]
        verify_sensitivity_check(
            len(fits) == 25 and set(fits.outer_split) == set(range(25)),
            "Sensitivity fit-status coverage differs",
        )
        if not fits.status.eq("complete").all():
            verify_sensitivity_check(
                actual.empty,
                "Incomplete sensitivity procedure averages fewer than five repeats",
            )
            continue
        expected_ids = (
            set(complete_ids) if scenario == "complete_case" else set(clinical.index)
        )
        part = predicted[
            (predicted.scenario == scenario) & (predicted.target_id == target_id)
        ]
        verify_sensitivity_check(
            len(part) == 5 * len(expected_ids)
            and not part.duplicated(["patient_id", "repeat"]).any()
            and set(part.patient_id) == expected_ids
            and part.groupby("patient_id").size().eq(5).all()
            and part.groupby("patient_id").y.nunique().eq(1).all(),
            "Sensitivity procedure has incomplete repeated held-out coverage",
        )
        expected = (
            part.groupby("patient_id", sort=True)
            .agg(
                y=("y", "first"),
                probability_raw=("probability_raw", "mean"),
                n_predictions=("probability_raw", "size"),
            )
            .reset_index()
        )
        expected["scenario"], expected["target_id"] = scenario, target_id
        expected_groups.append(expected)
    reconstructed_patient = (
        pd.concat(expected_groups, ignore_index=True)
        if expected_groups
        else patient.iloc[:0]
    )
    pd.testing.assert_frame_equal(patient, reconstructed_patient, check_exact=True)
    verify_sensitivity_check(
        len(records) == results["outer_fit_records"] == 750
        and sum(row["status"] == "complete" for row in records)
        == results["successful_outer_fits"]
        and sum(row["status"] != "complete" for row in records)
        == results["unavailable_outer_fits"]
        and len(expected_groups) == results["complete_scenario_procedures"],
        "Sensitivity aggregate counts differ",
    )
    artifacts[str(results_path.resolve())] = verify_sensitivity_sha(results_path)
    artifacts.update(results["output_sha256"])
    return dict(
        status="passed",
        plan_sha256=verify_sensitivity_sha(plan_path),
        results_manifest_sha256=verify_sensitivity_sha(results_path),
        engine_sha256=verify_sensitivity_sha(root / "code/analyze_results.py"),
        verifier_sha256=verify_sensitivity_sha(__file__),
        outer_fit_records=len(records),
        inner_ranking_fits=len(records) * 25,
        complete_scenario_procedures=len(expected_groups),
        primary_records=100,
        complete_case_records=93,
        complete_case_events=15,
        imputation_1_reproduction_target_folds=6,
        imputation_1_reproduction_scope="Six fixed procedures at outer fold zero; not all 150 possible imputation-1 refits",
        imputation_1_reproduction_max_probability_difference=pilot_max_difference,
        artifact_sha256=artifacts,
        source_sha256={
            str((root / path).resolve()): digest
            for path, digest in plan["protected_input_sha256"].items()
        },
        output_sha256=results["output_sha256"],
        validation_scope="Exact original completed inputs and observed-value preservation, no imputer fitted, original restricted memberships, fixed candidate settings, exact ranking prefixes, saved-model predictions and complete five-repeat averages; no classifier refitting",
        elapsed_seconds=time.monotonic() - started,
    )


def verify_sensitivity_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.revision / "audit/missing_data_sensitivity_validation.json"
    try:
        report = verify_sensitivity_verify(args.revision)
    except Exception as error:
        report = dict(status="failed", errors=[f"{type(error).__name__}: {error}"])
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                name: report[name]
                for name in (
                    "status",
                    "outer_fit_records",
                    "inner_ranking_fits",
                    "complete_scenario_procedures",
                )
            }
        ),
        flush=True,
    )


# Verify pirads


VERIFY_PIRADS_KEYS = ["modality", "candidate_id"]
REQUIRED_TABLES = (
    "pirads_summary",
    "pirads_score_distribution",
    "pirads_thresholds",
    "pirads_vs_representatives",
    "pirads_vs_best_models",
    "pirads_vs_all_feature_controls",
    "pirads_principal_comparison",
    "pirads_evaluation_audit",
)
FIGURES = (
    "pirads_roc_comparison",
    "pirads_auc_comparison",
    "pirads_score_distribution",
)


def verify_pirads_check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_pirads_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_pirads_read_csv(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"patient_id": str})


def close(actual, expected, label, tolerance=2e-11):
    verify_pirads_check(
        np.allclose(
            np.asarray(actual, float),
            np.asarray(expected, float),
            rtol=0,
            atol=tolerance,
            equal_nan=True,
        ),
        f"{label} differs: saved={actual!r}, independently calculated={expected!r}",
    )


def independent_bootstrap_weights(y, samples=5000, seed=20261018):
    """Reproduce the declared stratified multinomial sampling distribution."""
    y = np.asarray(y, int)
    verify_pirads_check(
        set(np.unique(y)) == {0, 1}, "Bootstrap requires both outcome classes"
    )
    generator = np.random.default_rng(seed)
    draws = np.zeros((samples, len(y)), dtype=np.int64)
    for label in [0, 1]:
        positions = np.where(y == label)[0]
        draws[:, positions] = generator.multinomial(
            len(positions), np.repeat(1.0 / len(positions), len(positions)), samples
        )
    return draws


def independent_rank_metrics(y, score, weights=None):
    """Weighted Mann-Whitney AUC and noninterpolated AP, grouping every tie.

    For each score category, positive weights contribute all negative weights
    below that category and half of negative weights in the same category.
    This also applies to continuous model predictions, without binning.
    """
    y, score = np.asarray(y, int), np.asarray(score, float)
    verify_pirads_check(
        y.ndim == 1 and y.shape == score.shape and len(y) > 0,
        "Scores and outcomes must have equal, nonempty one-dimensional shapes",
    )
    verify_pirads_check(
        set(np.unique(y)) == {0, 1} and np.isfinite(score).all(),
        "Ranking metrics require finite scores and both binary classes",
    )
    w = np.ones((1, len(y)), dtype=np.int64) if weights is None else np.asarray(weights)
    verify_pirads_check(
        w.ndim == 2
        and w.shape[1] == len(y)
        and np.isfinite(w).all()
        and (w >= 0).all(),
        "Invalid bootstrap patient weights",
    )
    positive_total = w[:, y == 1].sum(axis=1)
    negative_total = w[:, y == 0].sum(axis=1)
    verify_pirads_check(
        (positive_total > 0).all() and (negative_total > 0).all(),
        "Every weighted sample requires both classes",
    )
    negative_below = np.zeros(len(w), float)
    numerator = np.zeros(len(w), float)
    groups = []
    for level in np.unique(score):
        positive = w[:, (score == level) & (y == 1)].sum(axis=1)
        negative = w[:, (score == level) & (y == 0)].sum(axis=1)
        numerator += positive * (negative_below + 0.5 * negative)
        negative_below += negative
        groups.append((positive, negative))
    auc = numerator / (positive_total * negative_total)
    cum_positive, cum_total, ap = (np.zeros(len(w), float) for _ in range(3))
    for positive, negative in reversed(groups):
        cum_positive += positive
        cum_total += positive + negative
        precision = np.divide(
            cum_positive, cum_total, out=np.zeros(len(w)), where=cum_total > 0
        )
        ap += (positive / positive_total) * precision
    return {"roc_auc": auc, "average_precision": ap}


def verify_source(root, source=None):
    source = (
        Path(source) if source is not None else root / "source/Dataset Original.xlsx"
    )
    if not source.is_file():
        raise FileNotFoundError(f"Provide the original clinical workbook at {source}")
    prepared = verify_pirads_read_csv(root / "data/pirads.csv")
    clinical = verify_pirads_read_csv(root / "data/Clinical_Only.csv")
    verify_pirads_check(
        set(prepared.columns) == {"patient_id", "y", "PI-RADS"},
        "Unexpected PI-RADS input schema",
    )
    verify_pirads_check(
        not prepared.patient_id.duplicated().any(),
        "Duplicate prepared PI-RADS patient IDs",
    )
    verify_pirads_check(
        not clinical.patient_id.duplicated().any(), "Duplicate clinical patient IDs"
    )
    verify_pirads_check(
        set(prepared.patient_id) == set(clinical.patient_id),
        "PI-RADS and clinical patient sets differ",
    )
    joined = clinical[["patient_id", "y"]].merge(
        prepared, on="patient_id", validate="one_to_one", suffixes=("_clinical", "")
    )
    verify_pirads_check(
        np.array_equal(joined.y, joined.y_clinical),
        "PI-RADS and clinical endpoint labels differ",
    )
    values = prepared["PI-RADS"].dropna()
    verify_pirads_check(
        values.isin([1, 2, 3, 4, 5]).all(),
        "PI-RADS contains a value outside ordinal categories 1–5",
    )
    verify_pirads_check(
        len(prepared) == 100 and int(prepared.y.sum()) == 15,
        "The authorized 100-patient/15-event cohort changed",
    )
    original = pd.read_excel(source, sheet_name="Folds")
    original.columns = original.columns.str.strip()
    verify_pirads_check(
        original.columns.is_unique,
        "Original workbook column names collide after trimming whitespace",
    )
    numeric_ids = pd.to_numeric(original.Study_ID, errors="coerce")
    original = original.loc[numeric_ids.notna()].copy()
    verify_pirads_check(
        np.equal(numeric_ids.dropna(), numeric_ids.dropna().astype(int)).all(),
        "Noninteger original Study_ID",
    )
    original["patient_id"] = original.Study_ID.astype(int).map(
        lambda value: f"case{value:03d}"
    )
    verify_pirads_check(
        not original.patient_id.duplicated().any(),
        "Duplicate Study_ID in original clinical workbook",
    )
    matched = prepared.merge(
        original,
        on="patient_id",
        validate="one_to_one",
        suffixes=("_prepared", "_source"),
    )
    verify_pirads_check(
        len(matched) == len(prepared),
        "Original source does not cover every analysis patient",
    )
    close(
        matched["PI-RADS_prepared"],
        matched["PI-RADS_source"],
        "Original PI-RADS source mapping",
        0,
    )
    gleason = matched[["Gleason_Score_Primary", "Gleason_Score_Secondary"]].apply(
        pd.to_numeric
    )
    verify_pirads_check(
        np.isfinite(gleason.to_numpy()).all(),
        "Original Gleason scores must be complete and finite",
    )
    gleason_label = (gleason.sum(axis=1) >= 7).astype(int)
    verify_pirads_check(
        np.array_equal(matched.y, gleason_label),
        "Analysis labels differ from source Gleason sum >=7",
    )
    return prepared.sort_values("patient_id").reset_index(drop=True), {
        "source_workbook": str(source),
        "source_sheet": "Folds",
        "source_workbook_sha256": verify_pirads_sha256(source),
        "prepared_pirads_sha256": verify_pirads_sha256(root / "data/pirads.csv"),
        "id_mapping": "patient_id = 'case' + integer Study_ID padded to three digits",
        "all_source_scores_match": True,
        "all_labels_match_gleason_sum_at_least_7": True,
        "legacy_source_cspca_positive_count_not_used": int(
            pd.to_numeric(matched["csPCa"]).sum()
        ),
        "n_patients": len(prepared),
        "events": int(prepared.y.sum()),
        "n_missing_scores": int(prepared["PI-RADS"].isna().sum()),
        "reader_version_and_lesion_aggregation_not_documented": True,
    }


def verify_frozen_inputs(root):
    path = root / "audit/pirads_addition_plan.json"
    plan = json.loads(path.read_text())
    required = {
        "results/predictions.csv",
        "results/candidate_statuses.csv",
        "results/outer_splits.json",
        "results/all_feature_control_predictions.csv",
        "protocol.json",
        "data/Clinical_Only.csv",
        "data/pirads.csv",
    }
    hashes = plan.get("frozen_sha256", {})
    verify_pirads_check(
        required.issubset(hashes), "PI-RADS plan omits required frozen primary inputs"
    )
    for name, expected in hashes.items():
        verify_pirads_check(
            verify_pirads_sha256(root / name) == expected,
            f"Frozen primary input hash differs: {name}",
        )
    if (
        plan.get("preservation_policy")
        == "fresh_revision_with_frozen_original_MICE_rerun"
    ):
        config = json.loads((root / "protocol.json").read_text())
        verify_pirads_check(
            config.get("missing_data_policy") == "fixed_completed_mice"
            and config.get("protocol_version")
            == "2026-10-20-original-completed-mice-v1",
            "Fresh PI-RADS plan does not use the original-MICE protocol",
        )
        extra = {
            "source/clinical_imputation_1.csv",
            "source/Dataset Original.xlsx",
            "audit/original_mice_inputs.json",
            "results/aggregation_manifest.json",
        }
        verify_pirads_check(
            extra.issubset(hashes), "Fresh PI-RADS plan omits original-MICE provenance"
        )
        evidence = json.loads((root / "audit/original_mice_inputs.json").read_text())
        verify_pirads_check(
            plan["previous_revision_preserved"] == evidence["previous_revision"],
            "Preserved previous revision differs from source evidence",
        )
        verify_pirads_check(
            (root / plan["previous_revision_preserved"]).is_dir(),
            "The preserved previous revision is absent",
        )
        return {
            "plan_sha256": verify_pirads_sha256(path),
            "frozen_sha256": hashes,
            "preservation_policy": plan["preservation_policy"],
            "previous_revision_preserved": plan["previous_revision_preserved"],
        }
    backup = root.parent / plan["backup"]
    verify_pirads_check(
        backup.is_file(), "Preserved pre-PI-RADS publication archive is missing"
    )
    return {
        "plan_sha256": verify_pirads_sha256(path),
        "frozen_sha256": hashes,
        "backup": str(backup),
        "backup_sha256": verify_pirads_sha256(backup),
    }


def verify_averaged_predictions(root, keys, prepared):
    """Reconstruct selected model averages from five frozen OOF probabilities."""
    wanted = set(keys)
    selected = []
    columns = VERIFY_PIRADS_KEYS + ["patient_id", "y", "repeat", "probability_raw"]
    for chunk in pd.read_csv(
        root / "results/predictions.csv",
        usecols=columns,
        float_precision="round_trip",
        chunksize=100000,
    ):
        keep = pd.MultiIndex.from_frame(chunk[VERIFY_PIRADS_KEYS]).isin(wanted)
        if keep.any():
            selected.append(chunk.loc[keep])
    raw = pd.concat(selected, ignore_index=True)
    controls = pd.read_csv(
        root / "results/all_feature_control_predictions.csv",
        float_precision="round_trip",
    )
    controls["candidate_id"] = "control_" + controls.algorithm
    raw = pd.concat([raw, controls[columns]], ignore_index=True)
    verify_pirads_check(
        not raw.duplicated(VERIFY_PIRADS_KEYS + ["patient_id", "repeat"]).any(),
        "Repeated held-out patient prediction",
    )
    labels = prepared.set_index("patient_id").y
    verify_pirads_check(
        np.array_equal(raw.y, raw.patient_id.map(labels)),
        "Raw predictions have changed endpoint labels",
    )
    result = {}
    for key, rows in raw.groupby(VERIFY_PIRADS_KEYS, sort=False):
        verify_pirads_check(
            len(rows) == 500 and set(rows.patient_id) == set(prepared.patient_id),
            f"Incomplete raw coverage for {key}",
        )
        verify_pirads_check(
            rows.groupby("patient_id").size().eq(5).all()
            and set(rows["repeat"]) == set(range(5)),
            f"Not five OOF predictions per patient for {key}",
        )
        avg = rows.groupby("patient_id", sort=True).agg(
            y=("y", "first"), probability_raw=("probability_raw", "mean")
        )
        result[key] = avg
    saved = pd.concat(
        [
            verify_pirads_read_csv(
                root / "publication/curves/patient_averaged_predictions.csv"
            ),
            verify_pirads_read_csv(
                root / "publication/curves/all_feature_control_averaged_predictions.csv"
            ),
        ],
        ignore_index=True,
    )
    seen = set()
    for key, group in saved.groupby(VERIFY_PIRADS_KEYS, sort=False):
        if key not in result:
            continue
        seen.add(key)
        group = group.set_index("patient_id").sort_index()
        verify_pirads_check(
            group.index.equals(result[key].index),
            f"Saved model average patient order/coverage differs: {key}",
        )
        verify_pirads_check(
            np.array_equal(group.y, result[key].y),
            f"Saved model average labels differ: {key}",
        )
        verify_pirads_check(
            group.n_predictions.eq(5).all(),
            f"Saved model averages do not declare five OOF predictions: {key}",
        )
        close(
            group.probability_raw,
            result[key].probability_raw,
            f"Five-OOF mean for {key}",
            1e-14,
        )
    verify_pirads_check(
        wanted.issubset(result), "Required model missing from raw predictions"
    )
    verify_pirads_check(
        seen == set(result),
        "Saved averaged predictions omit a required model procedure",
    )
    return result


def verify_comparison_row(
    row, y, model_score, pirads_score, weights, pirads_boot, model_boot=None
):
    point = independent_rank_metrics(y, model_score)["roc_auc"][0]
    reference = independent_rank_metrics(y, pirads_score)["roc_auc"][0]
    model_boot = (
        independent_rank_metrics(y, model_score, weights)["roc_auc"]
        if model_boot is None
        else model_boot
    )
    model_ci = np.quantile(model_boot, [0.025, 0.975])
    pirads_ci = np.quantile(pirads_boot, [0.025, 0.975])
    delta_ci = np.quantile(model_boot - pirads_boot, [0.025, 0.975])
    d = independent_delong(y, model_score, pirads_score)
    expected = {
        "model_auc": point,
        "pirads_auc": reference,
        "delta_roc_auc": point - reference,
        "model_auc_low": model_ci[0],
        "model_auc_high": model_ci[1],
        "pirads_auc_low": pirads_ci[0],
        "pirads_auc_high": pirads_ci[1],
        "delta_roc_auc_low": delta_ci[0],
        "delta_roc_auc_high": delta_ci[1],
        "delong_p_nominal": d["p_value"],
        "delong_se": d["standard_error"],
        "n_paired_patients": len(y),
        "events": int(np.sum(y)),
    }
    for name, value in expected.items():
        verify_pirads_check(name in row, f"PI-RADS comparison lacks {name}")
        close(row[name], value, f"{row.get('candidate_id', 'model')} {name}")
    return model_boot


def verify_threshold_row(row, y, score):
    threshold = int(row["threshold"])
    positive = np.asarray(score) >= threshold
    y = np.asarray(y, int)
    counts = dict(
        tp=int(np.sum(positive & (y == 1))),
        fp=int(np.sum(positive & (y == 0))),
        tn=int(np.sum(~positive & (y == 0))),
        fn=int(np.sum(~positive & (y == 1))),
    )
    for field, value in counts.items():
        close(row[field], value, f"PI-RADS >={threshold}: {field}", 0)
    for field, value in dict(
        n_patients=len(y),
        events=int(y.sum()),
        positive_assessments=counts["tp"] + counts["fp"],
        negative_assessments=counts["tn"] + counts["fn"],
    ).items():
        close(row[field], value, f"PI-RADS >={threshold}: {field}", 0)
    for field, numerator, denominator in (
        ("sensitivity", counts["tp"], counts["tp"] + counts["fn"]),
        ("specificity", counts["tn"], counts["tn"] + counts["fp"]),
        ("ppv", counts["tp"], counts["tp"] + counts["fp"]),
        ("npv", counts["tn"], counts["tn"] + counts["fn"]),
    ):
        close(
            row[field],
            numerator / denominator if denominator else np.nan,
            f"PI-RADS >={threshold}: {field}",
        )
        lo, hi = independent_wilson(numerator, denominator)
        close(
            [row[field + "_low"], row[field + "_high"]],
            [lo, hi],
            f"PI-RADS >={threshold}: {field} Wilson CI",
        )


def verify_artifacts(root, tables, summary, include_packaged):
    """Check extension hashes, adjusted displays/text, then optional final packages."""
    publication = root / "publication"
    audit_path = root / "audit/pirads_comparison_results.json"
    manifest = json.loads(audit_path.read_text())
    verify_pirads_check(
        manifest.get("status") == "complete_exploratory",
        "PI-RADS generation manifest is not complete",
    )
    verify_pirads_check(
        manifest.get("bootstrap_samples") == 5000
        and manifest.get("bootstrap_seed") == 20261018,
        "PI-RADS bootstrap sampling specification differs",
    )
    for flag in (
        "prediction_changes",
        "model_refitting",
        "model_reselection",
        "pirads_imputation",
        "pirads_probability_conversion",
    ):
        verify_pirads_check(
            manifest.get(flag) is False, f"Unapproved PI-RADS analysis behavior: {flag}"
        )
    for section in ("source_sha256", "output_sha256"):
        verify_pirads_check(
            bool(manifest.get(section)), f"PI-RADS manifest lacks {section}"
        )
        for name, expected in manifest[section].items():
            path = Path(name) if Path(name).is_absolute() else root / name
            verify_pirads_check(
                path.is_file() and verify_pirads_sha256(path) == expected,
                f"PI-RADS artifact hash differs: {name}",
            )
    paths = [audit_path]
    for figure in FIGURES:
        for extension in ("png", "pdf", "svg"):
            path = publication / "figures" / f"{figure}.{extension}"
            verify_pirads_check(
                path.is_file() and path.stat().st_size > 1000,
                f"PI-RADS figure is missing or empty: {path.name}",
            )
            if extension == "svg":
                verify_pirads_check(
                    "PI-RADS" in path.read_text(),
                    f"PI-RADS figure lacks its reference label: {path.name}",
                )
            paths.append(path)
    reports = publication / "reports"
    for name in (
        "pirads_comparison",
        "abstract",
        "methods",
        "results",
        "discussion",
        "limitations",
        "figure_captions",
        "publication_draft",
    ):
        path = reports / f"{name}.txt"
        verify_pirads_check(
            path.is_file() and "PI-RADS" in path.read_text(),
            f"PI-RADS addition is missing from {path.name}",
        )
        if name in ("pirads_comparison", "results", "publication_draft"):
            verify_pirads_check(
                f"{summary.roc_auc:.3f}" in path.read_text(),
                f"Current PI-RADS AUC is absent from {path.name}",
            )
        paths.append(path)
    publication_manifest = json.loads(
        (publication / "publication_manifest.json").read_text()
    )
    captions = publication_manifest.get("figures", {})
    adjusted = (
        "fixed_k_pipeline",
        "best_observed_discrimination_logistic",
        "best_observed_discrimination_xgboost",
        "best_observed_auc_intervals",
        "fixed_k_vs_all_feature_controls",
        "candidate_scan_logistic",
        "candidate_scan_xgboost",
    )
    for figure in (*FIGURES, *adjusted):
        verify_pirads_check(
            figure in captions and "PI-RADS" in captions[figure],
            f"PI-RADS is absent from updated figure caption: {figure}",
        )
    for figure in (
        "best_observed_discrimination_logistic",
        "best_observed_discrimination_xgboost",
        "best_observed_auc_intervals",
    ):
        path = publication / "figures" / f"{figure}.svg"
        verify_pirads_check(
            path.is_file() and "PI-RADS" in path.read_text(),
            f"Updated figure lacks PI-RADS curve/reference: {figure}",
        )
        paths.append(path)
    if include_packaged:
        workbook = publication / "tables/analysis_tables.xlsx"
        verify_pirads_check(workbook.is_file(), "Packaged analysis workbook is missing")
        book = pd.ExcelFile(workbook)
        for name in REQUIRED_TABLES:
            sheet = name[:31]
            verify_pirads_check(
                sheet in book.sheet_names, f"Workbook lacks PI-RADS sheet: {sheet}"
            )
            packaged = pd.read_excel(book, sheet_name=sheet)
            expected = tables[name].reset_index(drop=True)
            verify_pirads_check(
                packaged.shape == expected.shape
                and packaged.columns.tolist() == expected.columns.tolist(),
                f"Workbook PI-RADS sheet schema differs: {sheet}",
            )
            for column in expected:
                if pd.api.types.is_numeric_dtype(expected[column]):
                    close(
                        packaged[column], expected[column], f"Workbook {sheet}/{column}"
                    )
                else:
                    verify_pirads_check(
                        packaged[column].fillna("").astype(str).tolist()
                        == expected[column].fillna("").astype(str).tolist(),
                        f"Workbook PI-RADS cell text differs: {sheet}/{column}",
                    )
        paths.append(workbook)
        from docx import Document
        from pypdf import PdfReader

        for filename in ("publication_draft.docx", "publication_text_only.docx"):
            path = reports / filename
            verify_pirads_check(
                path.is_file(), f"Packaged manuscript missing: {filename}"
            )
            document = Document(path)
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            verify_pirads_check(
                "PI-RADS" in text and f"{summary.roc_auc:.3f}" in text,
                f"Packaged Word manuscript lacks current PI-RADS result: {filename}",
            )
            paths.append(path)
        pdf = reports / "publication_draft.pdf"
        verify_pirads_check(pdf.is_file(), "Packaged PDF manuscript missing")
        text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
        verify_pirads_check(
            "PI-RADS" in text and f"{summary.roc_auc:.3f}" in text,
            "Packaged PDF lacks current PI-RADS result",
        )
        paths.append(pdf)
    return paths


def verify_pirads(root, include_packaged=False):
    root = Path(root).resolve()
    report = {
        "status": "running",
        "errors": [],
        "revision": str(root),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "verifier_sha256": verify_pirads_sha256(__file__),
        "packaged_outputs_checked": bool(include_packaged),
    }
    output = root / "audit/pirads_comparison_validation.json"
    try:
        report["frozen_inputs"] = verify_frozen_inputs(root)
        prepared, source = verify_source(root)
        report["source_verification"] = source
        tables_dir = root / "publication/tables"
        tables = {
            name: verify_pirads_read_csv(tables_dir / f"{name}.csv")
            for name in REQUIRED_TABLES
        }
        summary = tables["pirads_summary"]
        verify_pirads_check(
            len(summary) == 1, "PI-RADS summary must contain exactly one reference row"
        )
        valid = prepared.dropna(subset=["PI-RADS"]).copy()
        y, score = valid.y.to_numpy(int), valid["PI-RADS"].to_numpy(float)
        weights = independent_bootstrap_weights(y)
        point = independent_rank_metrics(y, score)
        boot = independent_rank_metrics(y, score, weights)
        summary = summary.iloc[0]
        verify_pirads_check(
            summary.bootstrap_samples == 5000 and summary.bootstrap_seed == 20261018,
            "Saved PI-RADS bootstrap sample count or seed differs",
        )
        for metric in ("roc_auc", "average_precision"):
            close(summary[metric], point[metric][0], f"PI-RADS {metric}")
            close(
                [summary[metric + "_low"], summary[metric + "_high"]],
                np.quantile(boot[metric], [0.025, 0.975]),
                f"PI-RADS {metric} bootstrap CI",
            )
        close(
            [summary.n_patients, summary.events, summary.n_missing_scores],
            [len(valid), int(y.sum()), len(prepared) - len(valid)],
            "PI-RADS cohort counts",
            0,
        )
        scores = verify_pirads_read_csv(
            root / "publication/curves/pirads_patient_scores.csv"
        ).sort_values("patient_id")
        verify_pirads_check(
            scores.patient_id.tolist() == prepared.patient_id.tolist(),
            "Exported PI-RADS patient set/order differs",
        )
        close(scores.y, prepared.y, "Exported PI-RADS endpoint", 0)
        close(
            scores.pirads_score,
            prepared["PI-RADS"],
            "Exported PI-RADS ordinal score",
            0,
        )
        verify_pirads_check(
            np.array_equal(
                scores.pirads_available.astype(bool), prepared["PI-RADS"].notna()
            ),
            "PI-RADS availability flag differs",
        )
        evaluation = tables["pirads_evaluation_audit"].sort_values("patient_id")
        verify_pirads_check(
            evaluation.patient_id.tolist() == prepared.patient_id.tolist(),
            "Evaluation audit patient coverage differs",
        )
        close(evaluation.y, prepared.y, "Evaluation audit outcomes", 0)
        close(
            evaluation.pirads_score, prepared["PI-RADS"], "Evaluation audit PI-RADS", 0
        )
        expected_status = np.where(
            prepared["PI-RADS"].notna(),
            "included",
            "excluded_missing_PI-RADS_no_imputation",
        )
        verify_pirads_check(
            np.array_equal(evaluation.evaluation_status, expected_status),
            "Evaluation audit exclusion decisions differ",
        )
        distribution = tables["pirads_score_distribution"].sort_values("pirads_score")
        verify_pirads_check(
            distribution.pirads_score.tolist() == list(range(1, 6)),
            "PI-RADS distribution must retain all five categories",
        )
        for row in distribution.itertuples(index=False):
            members = valid[valid["PI-RADS"] == row.pirads_score]
            n, events = len(members), int(members.y.sum())
            close(
                [row.n_patients, row.cspca, row.non_cspca],
                [n, events, n - events],
                f"PI-RADS {row.pirads_score} counts",
                0,
            )
            close(
                row.cspca_proportion,
                events / n if n else np.nan,
                f"PI-RADS {row.pirads_score} event fraction",
            )
        representatives = verify_pirads_read_csv(
            tables_dir / "representative_performance.csv"
        )
        best = verify_pirads_read_csv(tables_dir / "best_observed_k_registry.csv")
        control = verify_pirads_read_csv(
            tables_dir / "all_feature_control_performance.csv"
        )
        control["candidate_id"] = "control_" + control.algorithm
        expected_tables = {
            "pirads_vs_representatives": (representatives, len(representatives)),
            "pirads_vs_best_models": (best, 14),
            "pirads_vs_all_feature_controls": (control, 14),
        }
        for name, (expected, count) in expected_tables.items():
            frame = tables[name]
            verify_pirads_check(
                len(frame) == count and not frame.duplicated(VERIFY_PIRADS_KEYS).any(),
                f"{name} coverage/duplicates differ",
            )
            verify_pirads_check(
                set(map(tuple, frame[VERIFY_PIRADS_KEYS].to_numpy()))
                == set(map(tuple, expected[VERIFY_PIRADS_KEYS].to_numpy())),
                f"{name} does not cover the unchanged model registry",
            )
        expected_principal = []
        for algorithm in ("logistic", "xgboost"):
            for clinical in (False, True):
                eligible = best[
                    (best.algorithm == algorithm)
                    & (
                        best.modality.eq("Clinical_Only")
                        if clinical
                        else best.modality.str.endswith("_Clinical")
                    )
                ]
                winner = eligible.sort_values(
                    [
                        "roc_auc",
                        "average_precision",
                        "brier",
                        "requested_k",
                        "candidate_label",
                    ],
                    ascending=[False, False, True, True, True],
                ).iloc[0]
                expected_principal.append((winner.modality, winner.candidate_id))
        principal = tables["pirads_principal_comparison"]
        verify_pirads_check(
            len(principal) == 4
            and set(map(tuple, principal[VERIFY_PIRADS_KEYS].to_numpy()))
            == set(expected_principal),
            "Principal PI-RADS comparisons do not match the four existing best clinical/combined procedures",
        )
        wanted = set(map(tuple, representatives[VERIFY_PIRADS_KEYS].to_numpy()))
        predictions = verify_averaged_predictions(root, wanted, prepared)
        cache = {}
        for table_name in (*expected_tables, "pirads_principal_comparison"):
            for row in tables[table_name].to_dict("records"):
                key = row["modality"], row["candidate_id"]
                patient = predictions[key].loc[valid.patient_id]
                verify_pirads_check(
                    np.array_equal(patient.y, y), f"Paired endpoint mismatch for {key}"
                )
                cache[key] = verify_comparison_row(
                    row,
                    y,
                    patient.probability_raw.to_numpy(float),
                    score,
                    weights,
                    boot["roc_auc"],
                    cache.get(key),
                )
        verify_pirads_check(
            sorted(tables["pirads_thresholds"].threshold.tolist()) == [2, 3, 4, 5],
            "Expected four fixed PI-RADS cutoffs",
        )
        for row in tables["pirads_thresholds"].to_dict("records"):
            verify_threshold_row(row, y, score)
        report.update(
            status="passed",
            bootstrap_samples=5000,
            bootstrap_seed=20261018,
            independent_auc=float(point["roc_auc"][0]),
            independent_auc_ci=np.quantile(boot["roc_auc"], [0.025, 0.975]).tolist(),
            comparison_table_counts={
                name: len(tables[name])
                for name in (*expected_tables, "pirads_principal_comparison")
            },
            unique_models_checked=len(cache),
            mean_probabilities_reconstructed_from_five_oof_predictions=True,
            inference_scope="Conditional fixed predictions; nominal paired DeLong P values; no model-selection correction",
        )
        paths = [tables_dir / f"{name}.csv" for name in REQUIRED_TABLES]
        paths.append(root / "publication/curves/pirads_patient_scores.csv")
        paths.extend(verify_artifacts(root, tables, summary, include_packaged))
        report["output_sha256"] = {
            str(path.relative_to(root)): verify_pirads_sha256(path) for path in paths
        }
    except Exception as error:
        report["status"] = "failed"
        report["errors"].append(f"{type(error).__name__}: {error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if report["errors"]:
        raise ValueError(
            "PI-RADS independent verification failed: " + "; ".join(report["errors"])
        )
    return report


def verify_pirads_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--include-packaged", action="store_true")
    args = parser.parse_args()
    try:
        report = verify_pirads(args.revision, args.include_packaged)
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "independent_auc",
                    "independent_auc_ci",
                    "unique_models_checked",
                )
            }
        )
    )
    return 0


# Verify rankings


def verify_rankings_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_rankings_read_json(path):
    return json.loads(Path(path).read_text())


def verify_rankings_check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_rankings_read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def independent_order(inner_fits, algorithm, zero_tolerance=1e-6):
    scores = defaultdict(list)
    counts = Counter()
    for fit in inner_fits:
        for row in fit["feature_importances"]:
            scores[row["feature"]].append(row["abs_coefficient"])
        counts.update(row["feature"] for row in fit["top_features"])
    rows = [
        dict(
            feature=feature,
            mean_abs_coefficient=float(np.mean(values)),
            eligible_count=len(values),
            selected_count=counts[feature],
        )
        for feature, values in scores.items()
    ]
    rows.sort(key=lambda row: (-row["mean_abs_coefficient"], row["feature"]))
    prefix = [
        row["feature"]
        for row in rows
        if algorithm != "logistic" or row["mean_abs_coefficient"] > zero_tolerance
    ][:15]
    return rows, prefix


def verify_rankings_verify(root):
    root = Path(root).resolve()
    base = root / "feature_rankings"
    manifest_path = base / "manifest.json"
    manifest = verify_rankings_read_json(manifest_path)
    verify_rankings_check(
        manifest["status"] == "complete"
        and manifest["frequency_role"] == "descriptive_only_no_tie_break",
        "Wrong ranking scope",
    )
    verify_rankings_check(
        manifest["primary_results_changed_by_reporting"] is False,
        "Reporting changed primary scope",
    )
    verify_rankings_check(
        len(manifest["targets"]) == 14 and manifest["selector_fits"] == 8750,
        "Wrong target/fit coverage",
    )
    for group in ("source_sha256", "output_sha256"):
        for path, digest in manifest[group].items():
            verify_rankings_check(
                verify_rankings_sha(path) == digest, "Changed artifact: " + path
            )
    scores = verify_rankings_read_csv(base / "tables/all_inner_importances.csv")
    summary = verify_rankings_read_csv(base / "tables/rankings.csv")
    folds = verify_rankings_read_csv(base / "tables/outer_fold_rankings.csv")
    final = verify_rankings_read_csv(base / "tables/final_compact_selections.csv")
    verify_rankings_check(
        not scores.duplicated(
            ["target_id", "outer_split", "inner_split", "feature"]
        ).any(),
        "Duplicate importance",
    )
    verify_rankings_check(
        not summary.duplicated(["target_id", "feature"]).any(),
        "Duplicate score summary",
    )
    config = verify_rankings_read_json(root / "protocol.json")
    blocks = 0
    fitted = 0
    expected_final = []
    expected_folds = []
    for target in manifest["targets"]:
        target_id = target["target_id"]
        part = scores[scores.target_id == target_id]
        appearances = Counter()
        compact = Counter()
        outer_top = Counter()
        names = [
            x
            for x in verify_rankings_read_csv(
                root / "data" / config["modalities"][target["modality"]]
            ).columns
            if x not in ("patient_id", "y")
        ]
        expected_scores = []
        for outer in range(25):
            directory = (
                root / "results/checkpoints" / target["modality"] / f"outer_{outer:03d}"
            )
            ranking = next(
                row
                for row in verify_rankings_read_json(directory / "rankings.json")
                if row["selector_id"] == target["selector_id"]
            )
            verify_rankings_check(
                ranking["status"] == "complete" and len(ranking["inner_fits"]) == 25,
                "Incomplete selector source",
            )
            ordered, prefix = independent_order(
                ranking["inner_fits"],
                target["algorithm"],
                config["ranking_zero_tolerance"],
            )
            verify_rankings_check(
                [row["feature"] for row in ordered]
                == [row["feature"] for row in ranking["aggregate_features"]],
                "Actual aggregate ordering is not mean only",
            )
            verify_rankings_check(
                prefix == ranking["ranked_features"],
                "Actual prefix differs from mean-only ranking",
            )
            for expected, actual in zip(ordered, ranking["aggregate_features"]):
                for key in ("mean_abs_coefficient", "eligible_count", "selected_count"):
                    verify_rankings_check(
                        np.isclose(expected[key], actual[key], atol=1e-12, rtol=1e-12),
                        "Aggregate statistic differs",
                    )
            expected_folds.extend(
                dict(target_id=target_id, outer_split=outer, **row)
                for row in ranking["aggregate_features"]
            )
            outer_top.update(prefix)
            for fit in ranking["inner_fits"]:
                retained = fit["preprocessing"]["retained_features"]
                rows = fit["feature_importances"]
                verify_rankings_check(
                    len(rows) == len(retained)
                    and {row["feature"] for row in rows} == set(retained),
                    "Full importance coverage differs from retained predictors",
                )
                top = {row["feature"] for row in fit["top_features"]}
                appearances.update(top)
                for row in rows:
                    verify_rankings_check(
                        np.isfinite(row["coefficient"])
                        and np.isfinite(row["abs_coefficient"])
                        and row["abs_coefficient"] >= 0,
                        "Invalid importance",
                    )
                    if target["algorithm"] == "logistic":
                        verify_rankings_check(
                            abs(row["coefficient"]) == row["abs_coefficient"],
                            "LR absolute coefficient differs",
                        )
                    expected_scores.append(
                        dict(
                            target_id=target_id,
                            outer_split=outer,
                            inner_split=fit["inner_split"],
                            feature=row["feature"],
                            signed_importance=row["coefficient"],
                            absolute_importance=row["abs_coefficient"],
                            in_inner_top15=row["feature"] in top,
                        )
                    )
                fitted += 1
            candidate = next(
                row
                for row in verify_rankings_read_json(directory / "candidates.json")
                if row["candidate_id"] == target["candidate_id"]
            )
            verify_rankings_check(
                candidate["status"] == "complete"
                and candidate["selected_features"] == prefix[: target["requested_k"]],
                "Candidate did not use mean-only prefix",
            )
            compact.update(candidate["selected_features"])
            expected_final.extend(
                dict(
                    target_id=target_id,
                    outer_split=outer,
                    k=target["requested_k"],
                    rank=rank,
                    feature=feature,
                )
                for rank, feature in enumerate(candidate["selected_features"], 1)
            )
            blocks += 1
        expected = pd.DataFrame(expected_scores)
        keys = ["outer_split", "inner_split", "feature"]
        pd.testing.assert_frame_equal(
            part.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
            check_exact=True,
        )
        actual = summary[summary.target_id == target_id].set_index("feature")
        verify_rankings_check(
            set(actual.index) == set(names), "Feature universe differs"
        )
        feature_groups = expected.groupby("feature", sort=False)
        for feature in names:
            feature_scores = (
                feature_groups.get_group(feature)
                if feature in feature_groups.groups
                else expected.iloc[:0]
            )
            row = actual.loc[feature]
            n = len(feature_scores)
            mean = feature_scores.absolute_importance.mean() if n else np.nan
            expected_fields = dict(
                mean_abs_importance_when_eligible=mean,
                std_abs_importance_when_eligible=feature_scores.absolute_importance.std(
                    ddof=1
                )
                if n > 1
                else np.nan,
                mean_signed_importance_when_eligible=feature_scores.signed_importance.mean()
                if n
                else np.nan,
                eligible_inner_fits=n,
                inner_top15_count=appearances[feature],
                inner_top15_frequency=appearances[feature] / 625,
                eligible_fraction=n / 625,
                outer_compact_count=compact[feature],
                outer_top15_count=outer_top[feature],
            )
            for field, value in expected_fields.items():
                verify_rankings_check(
                    np.isclose(
                        row[field], value, atol=1e-12, rtol=1e-12, equal_nan=True
                    ),
                    "Summary differs: " + field,
                )
            rank = (
                np.nan
                if not n
                else 1
                + int(
                    (
                        actual.mean_abs_importance_when_eligible
                        > row.mean_abs_importance_when_eligible
                    ).sum()
                )
            )
            verify_rankings_check(
                np.isclose(row.importance_rank, rank, equal_nan=True),
                "Pooled mean rank differs",
            )
        verify_rankings_check(
            actual.selector_id.eq(target["selector_id"]).all()
            and actual.candidate_id.eq(target["candidate_id"]).all(),
            "Target identities differ",
        )
    for actual, expected, keys in [
        (
            folds,
            pd.DataFrame(expected_folds),
            ["target_id", "outer_split", "aggregated_rank"],
        ),
        (final, pd.DataFrame(expected_final), ["target_id", "outer_split", "rank"]),
    ]:
        pd.testing.assert_frame_equal(
            actual.sort_values(keys).reset_index(drop=True),
            expected[actual.columns].sort_values(keys).reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
    verify_rankings_check(
        fitted == 8750 and blocks == 350, "Wrong completed fit counts"
    )
    for name in (
        "01_mean_importance",
        "02_frequency_diagnostics",
        "03_outer_ranking_example",
        "04_ranking_workflow",
        "05_final_compact_frequency",
    ):
        for ext in ("png", "svg", "pdf"):
            verify_rankings_check(
                str((base / "figures" / f"{name}.{ext}").resolve())
                in manifest["output_sha256"],
                "Missing figure",
            )
    return dict(
        status="passed",
        targets=14,
        selector_blocks=blocks,
        selector_fits=fitted,
        frequency_role="descriptive_only_no_tie_break",
        all_eligible_importances_verified=True,
        primary_protected_artifacts_unchanged=True,
        independent_refits=0,
        validation_limit="Checks saved-model sources and arithmetic; full model verifier separately checks model generation",
        manifest_sha256=verify_rankings_sha(manifest_path),
        verifier_sha256=verify_rankings_sha(__file__),
        artifact_sha256=manifest["source_sha256"],
        output_sha256=manifest["output_sha256"],
    )


def verify_rankings_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    root = parser.parse_args().revision.resolve()
    path = root / "feature_rankings/verification.json"
    try:
        result = verify_rankings_verify(root)
    except Exception as error:
        path.write_text(
            json.dumps(
                dict(status="failed", errors=[f"{type(error).__name__}: {error}"]),
                indent=2,
            )
            + "\n"
        )
        raise
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "targets", "selector_blocks", "selector_fits")
            }
        )
    )


def main(argv=None):
    """Dispatch a workflow step while retaining the original command options."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    actions = {
        "report": results_cli,
        "clinical": clinical_cli,
        "pirads": pirads_cli,
        "sensitivity": sensitivity_cli,
        "sensitivity-summary": sensitivity_report_cli,
        "rankings": rankings_cli,
        "stability": stability_cli,
        "imputation": imputation_cli,
        "export": reports_cli,
        "verify-models": verify_results_cli,
        "verify-sensitivity": verify_sensitivity_cli,
        "verify-pirads": verify_pirads_cli,
        "verify-rankings": verify_rankings_cli,
    }
    parser.add_argument("--step", choices=list(actions), default="report")
    args, remaining = parser.parse_known_args(argv)
    if args.step == "imputation":
        remaining = ["all", *remaining]
    previous = sys.argv
    try:
        sys.argv = [previous[0], *remaining]
        return actions[args.step]()
    finally:
        sys.argv = previous
