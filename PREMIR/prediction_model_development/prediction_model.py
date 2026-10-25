"""Prepare original MICE inputs and train the prostate MRI prediction models.

Commands: prepare, train and impute. The fitting, feature-selection and
cross-validation functions are implemented in this file. Original R MICE code
is embedded below and executed with Rscript only when imputation is requested.
"""

from __future__ import annotations

# Use a stable module name for models saved by joblib, including when run as a script.
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prediction_model import main

    raise SystemExit(main())


# Preprocessing and nested model fitting

import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import time
import warnings
from dataclasses import dataclass
from typing import Any
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
import subprocess
import sys
import shutil
from datetime import datetime
from datetime import timezone
import tempfile


CORE_ENGINE_VERSION = "2026-10-20-fixed-completed-mice.1"
COMPACT_REFIT_MODES = (
    "penalized_balanced",
    "unpenalized_balanced",
    "unpenalized_unweighted",
)
DEFAULTS = {
    "seed": 42,
    "outer_folds": 5,
    "outer_repeats": 5,
    "inner_folds": 5,
    "inner_repeats": 1,
    "algorithms": ["logistic", "xgboost"],
    "paths": ["all_features", "compact"],
    "compact_k_max": 15,
    "variance_threshold": 1e-4,
    "correlation_threshold": 0.90,
    "target_sensitivity": 0.95,
    "device": "cpu",
    "save_models": False,
    "logistic_max_iter": 10000,
    "logistic_tol": 1e-4,
    "logistic_weight_normalization": "none",
    "compact_logistic_refit_modes": ["penalized_balanced"],
    "unpenalized_lp_feasibility_tol": 1e-9,
    "unpenalized_separation_tol": 1e-7,
    "unpenalized_gradient_tol_multiplier": 10.0,
    "unpenalized_gradient_tol_floor": 1e-7,
    "calibration_C": 1.0,
    "missing_data_policy": "training_subset_median",
}


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON-encode {type(value).__name__}")


def stable_hash(value: Any) -> str:
    data = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            indent=2,
            sort_keys=True,
            default=_json_default,
            allow_nan=False,
        )
        handle.write("\n")
    tmp.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def core_normalize_config(config: dict) -> dict:
    result = dict(DEFAULTS)
    result.update(config)
    if "logistic_grid" not in result:
        result["logistic_grid"] = [
            {"C": c, "l1_ratio": l1}
            for c, l1 in itertools.product([0.1, 0.3, 0.5], [0.0, 0.5, 1.0])
        ]
    if "xgboost_grid" not in result:
        result["xgboost_grid"] = [
            {
                "max_depth": d,
                "n_estimators": n,
                "learning_rate": 0.05,
                "reg_lambda": 10.0,
                "reg_alpha": 0.0,
                "min_child_weight": 1.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            }
            for d, n in itertools.product([1, 2, 3], [100, 300])
        ]
    for key in ("outer_folds", "inner_folds"):
        if not isinstance(result[key], int) or result[key] < 2:
            raise ValueError(f"{key} must be an integer >= 2")
    for key in ("outer_repeats", "inner_repeats", "compact_k_max"):
        if not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key, allowed in (
        ("algorithms", {"logistic", "xgboost"}),
        ("paths", {"all_features", "compact"}),
    ):
        if not result[key] or set(result[key]) - allowed:
            raise ValueError(f"Invalid {key}: {result[key]}")
        if len(result[key]) != len(set(result[key])):
            raise ValueError(f"Duplicate {key}")
    if not 0 < result["correlation_threshold"] <= 1:
        raise ValueError("correlation_threshold must be in (0, 1]")
    if result["variance_threshold"] < 0:
        raise ValueError("variance_threshold must be nonnegative")
    if not 0 < result["target_sensitivity"] <= 1:
        raise ValueError("target_sensitivity must be in (0, 1]")
    for algorithm in result["algorithms"]:
        if not result[f"{algorithm}_grid"]:
            raise ValueError(f"Empty {algorithm} candidate grid")
    if result["logistic_weight_normalization"] not in {"none", "max_one_equivalent_C"}:
        raise ValueError("Unknown logistic_weight_normalization")
    if result["missing_data_policy"] not in {
        "training_subset_median",
        "fixed_completed_mice",
    }:
        raise ValueError("Unknown missing_data_policy")
    modes = result["compact_logistic_refit_modes"]
    if (
        not isinstance(modes, list)
        or not modes
        or len(set(modes)) != len(modes)
        or set(modes) - set(COMPACT_REFIT_MODES)
        or "penalized_balanced" not in modes
    ):
        raise ValueError(
            "compact_logistic_refit_modes must retain penalized_balanced and contain unique supported modes"
        )
    for key in (
        "unpenalized_lp_feasibility_tol",
        "unpenalized_separation_tol",
        "unpenalized_gradient_tol_multiplier",
        "unpenalized_gradient_tol_floor",
    ):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if result["unpenalized_lp_feasibility_tol"] < 1e-10:
        raise ValueError("HiGHS feasibility tolerance must be at least 1e-10")
    return result


def _validate_arrays(X, y, patient_ids):
    if not isinstance(X, pd.DataFrame) or X.shape[1] == 0:
        raise ValueError("X must be a DataFrame with at least one predictor")
    if X.columns.duplicated().any() or not all(isinstance(c, str) for c in X.columns):
        raise ValueError("Predictor names must be unique strings")
    X = X.apply(pd.to_numeric, errors="raise").astype(float).reset_index(drop=True)
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Infinite predictor values are not allowed")
    y = np.asarray(y)
    original_ids = np.asarray(patient_ids)
    if pd.isna(original_ids).any():
        raise ValueError("Patient identifiers must not be missing")
    ids = np.asarray(patient_ids, dtype=str)
    if y.ndim != 1 or ids.ndim != 1 or not len(X) == len(y) == len(ids):
        raise ValueError("X, y, and patient_ids must have matching row counts")
    if pd.isna(y).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Outcomes must be nonmissing binary 0/1 values")
    if len(np.unique(ids)) != len(ids) or any(not p.strip() for p in ids):
        raise ValueError("Patient identifiers must be nonempty and unique")
    if len(np.unique(y)) != 2:
        raise ValueError("Both outcome classes must be present")
    return X, y.astype(int), ids


def input_fingerprint(X: pd.DataFrame, y, patient_ids) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(X.columns)).encode())
    digest.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    digest.update(np.asarray(y, dtype=np.int64).tobytes())
    digest.update(json.dumps(list(map(str, patient_ids))).encode())
    return digest.hexdigest()


def load_and_validate_data(config: dict, data_dir: str | Path) -> dict:
    """Read all modalities, including optional encoder-fold-specific inputs.

    A modality value may be a filename or {"default": filename,
    "outer_files": {"0": filename, ...}}.  Every file must use the same patient
    and outcome order.  The returned modality entry contains ``outer_datasets``
    when fold-specific matrices were supplied.
    """
    mappings = config.get("modalities")
    if not isinstance(mappings, dict) or not mappings:
        raise ValueError("config.modalities must map modality names to CSV filenames")
    result = {}
    reference = None

    def read_dataset(filename, modality):
        nonlocal reference
        path = Path(data_dir) / filename
        with path.open(newline="", encoding="utf-8-sig") as handle:
            columns = next(csv.reader(handle))
        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate CSV columns in modality {modality}")
        frame = pd.read_csv(path, dtype={"patient_id": str})
        if not {"patient_id", "y"}.issubset(frame):
            raise ValueError(f"Missing patient_id/y columns in modality {modality}")
        if frame["patient_id"].isna().any():
            raise ValueError(f"Missing patient identifiers in modality {modality}")
        X, y, ids = _validate_arrays(
            frame.drop(columns=["patient_id", "y"]), frame["y"], frame["patient_id"]
        )
        if (
            config.get("missing_data_policy") == "fixed_completed_mice"
            and not np.isfinite(X.to_numpy()).all()
        ):
            raise ValueError(
                f"fixed_completed_mice requires finite completed inputs for {modality}"
            )
        if reference is not None:
            if not np.array_equal(ids, reference[0]) or not np.array_equal(
                y, reference[1]
            ):
                raise ValueError(
                    f"Patient order or outcome alignment differs for {modality}"
                )
        else:
            reference = (ids, y)
        return {
            "X": X,
            "y": y,
            "patient_ids": ids,
            "input_hash": input_fingerprint(X, y, ids),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    for modality, specification in mappings.items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", modality) or modality in {".", ".."}:
            raise ValueError("Modality names must be safe single directory names")
        if isinstance(specification, str):
            result[modality] = read_dataset(specification, modality)
        elif isinstance(specification, dict):
            outer_files = specification.get("outer_files", {})
            default_file = specification.get("default")
            if default_file is None:
                if not outer_files:
                    raise ValueError(
                        f"No default or outer_files for modality {modality}"
                    )
                default_file = next(iter(outer_files.values()))
            result[modality] = read_dataset(default_file, modality)
            result[modality]["outer_datasets"] = {}
            for split_index, filename in outer_files.items():
                if str(int(split_index)) != str(split_index) or int(split_index) < 0:
                    raise ValueError(
                        "outer_files keys must be nonnegative integer strings"
                    )
                dataset = read_dataset(filename, modality)
                if list(dataset["X"].columns) != list(result[modality]["X"].columns):
                    raise ValueError(
                        f"Feature names differ across encoder folds for {modality}"
                    )
                result[modality]["outer_datasets"][int(split_index)] = dataset
        else:
            raise ValueError(f"Invalid file specification for modality {modality}")
    return result


def load_outer_split_spec(config: dict, data_dir: str | Path | None = None):
    if "outer_splits" in config:
        specification = config["outer_splits"]
    elif config.get("outer_splits_file"):
        path = Path(config["outer_splits_file"])
        if not path.is_absolute():
            path = Path(data_dir or ".") / path
        specification = json.loads(path.read_text())
    else:
        return None
    if not isinstance(specification, list) or not specification:
        raise ValueError("Explicit outer splits must be a nonempty list")
    return specification


def generate_outer_splits(
    y, config: dict, patient_ids=None, data_dir: str | Path | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    config = core_normalize_config(config)
    y = np.asarray(y, dtype=int)
    explicit = load_outer_split_spec(config, data_dir)
    if explicit is not None:
        if patient_ids is None:
            raise ValueError("Explicit outer splits require patient_ids")
        lookup = {str(pid): i for i, pid in enumerate(patient_ids)}
        if len(lookup) != len(y):
            raise ValueError("Patient identifiers must be unique and aligned")
        splits = []
        for index, row in enumerate(explicit):
            if "outer_split" in row and int(row["outer_split"]) != index:
                raise ValueError(
                    "Explicit split indices must match list order starting at zero"
                )
            try:
                train = np.asarray(
                    [lookup[str(pid)] for pid in row["train_ids"]], dtype=int
                )
                test = np.asarray(
                    [lookup[str(pid)] for pid in row["test_ids"]], dtype=int
                )
            except KeyError as exc:
                raise ValueError(
                    "Explicit split contains an unknown identifier or missing key"
                ) from exc
            combined = np.r_[train, test]
            if len(combined) != len(y) or len(np.unique(combined)) != len(y):
                raise ValueError(
                    "Explicit split must partition all patients without overlap"
                )
            if not len(test) or len(np.unique(y[train])) < 2:
                raise ValueError(
                    "Explicit split has empty evaluation or single-class training"
                )
            splits.append((train, test))
        return splits
    if np.bincount(y, minlength=2).min() < config["outer_folds"]:
        raise ValueError("Too few observations in one class for outer stratification")
    splitter = RepeatedStratifiedKFold(
        n_splits=config["outer_folds"],
        n_repeats=config["outer_repeats"],
        random_state=config["seed"],
    )
    return list(splitter.split(np.zeros(len(y)), y))


@dataclass
class FittedPreprocessor:
    feature_names_in: list[str]
    imputer: SimpleImputer | None
    retained_indices: np.ndarray
    feature_names: list[str]
    scaler: StandardScaler | None
    metadata: dict
    derived_features: dict

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.feature_names_in:
            raise ValueError("Prediction feature names/order differ from training")
        values, _ = _impute_with_derived(
            self.imputer,
            X.to_numpy(dtype=float),
            self.feature_names_in,
            self.derived_features,
        )
        values = values[:, self.retained_indices]
        return self.scaler.transform(values) if self.scaler is not None else values


def _impute_with_derived(imputer, values, names, rules):
    if imputer is None:
        if not np.isfinite(values).all():
            raise ValueError(
                "fixed_completed_mice requires finite completed inputs; no replacement is allowed"
            )
        return np.array(values, dtype=float, copy=True), {}
    filled = imputer.transform(values)
    replaced = {}
    for target, specification in rules.items():
        if target not in names:
            continue
        numerator = specification["numerator"]
        denominator = specification["denominator"]
        if numerator not in names or denominator not in names:
            raise ValueError(f"Derived-feature inputs are absent for {target}")
        t, n, d = names.index(target), names.index(numerator), names.index(denominator)
        eligible = np.isnan(values[:, t]) & (filled[:, d] > 0)
        ratios = filled[eligible, n] / filled[eligible, d]
        if not np.isfinite(ratios).all():
            raise ValueError(f"Nonfinite imputed ratio for {target}")
        filled[eligible, t] = ratios
        replaced[target] = int(eligible.sum())
    return filled, replaced


def fit_missing_value_preprocessing(values: np.ndarray, names: list[str], config: dict):
    """Respect externally completed inputs without fitting or applying an imputer."""
    policy = config.get("missing_data_policy", "training_subset_median")
    if policy == "fixed_completed_mice":
        filled, counts = _impute_with_derived(None, values, names, {})
        return None, filled, counts
    if policy != "training_subset_median":
        raise ValueError("Unknown missing_data_policy")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(values)
    filled, counts = _impute_with_derived(
        imputer, values, names, config.get("derived_features", {})
    )
    return imputer, filled, counts


def fit_preprocessor(
    X_train: pd.DataFrame, algorithm: str, config: dict
) -> FittedPreprocessor:
    """Fit filtering/scaling on training rows; optionally impute only in legacy mode."""
    config = core_normalize_config(config)
    values = X_train.to_numpy(dtype=float)
    names = list(X_train.columns)
    derived_features = config.get("derived_features", {})
    imputer, filled, derived_counts = fit_missing_value_preprocessing(
        values, names, config
    )
    variance = np.var(filled, axis=0)
    variance_keep = np.flatnonzero(
        (variance >= config["variance_threshold"]) & (variance > 0)
    )
    if len(variance_keep) == 0:
        raise ValueError(
            "No nonconstant predictors remain after training-only filtering"
        )
    varying = filled[:, variance_keep]
    if varying.shape[1] > 1:
        corr = np.abs(np.corrcoef(varying, rowvar=False))
        keep_local = []
        for index in range(varying.shape[1]):
            if not keep_local or np.all(
                corr[index, keep_local] < config["correlation_threshold"]
            ):
                keep_local.append(index)
        retained = variance_keep[np.asarray(keep_local, dtype=int)]
    else:
        retained = variance_keep
    selected = filled[:, retained]
    scaler = StandardScaler().fit(selected) if algorithm == "logistic" else None
    metadata = {
        "n_input_features": len(names),
        "n_after_variance": len(variance_keep),
        "n_after_correlation": len(retained),
        "missing_training_values": int(np.isnan(values).sum()),
        "training_missing_by_feature": {
            n: int(v) for n, v in zip(names, np.isnan(values).sum(axis=0)) if v
        },
        "all_missing_training_features": [
            names[i] for i in np.flatnonzero(np.isnan(values).all(axis=0))
        ],
        "retained_features": [names[i] for i in retained],
        "scaled": scaler is not None,
        "derived_training_imputation_counts": derived_counts,
        "derived_feature_rules": derived_features,
        "missing_data_policy": config["missing_data_policy"],
        "imputation_fitted": imputer is not None,
        "completed_input_values_preserved": imputer is None,
    }
    return FittedPreprocessor(
        names,
        imputer,
        retained,
        [names[i] for i in retained],
        scaler,
        metadata,
        derived_features,
    )


def logistic_estimation_spec(params: dict, y_train, config: dict) -> dict:
    """Numerically rescale balanced weights without changing the objective.

    For M=max balanced class weight, w'=w/M and C'=C*M yield
    sum(w'*loss)+penalty/C' = (sum(w*loss)+penalty/C)/M.
    This includes the unpenalized intercept and either elastic-net penalty term.
    Smaller maximum weights make SAGA's unweighted feature-norm step-size bound
    conservative for the weighted data, avoiding large weighted gradient steps.
    """
    counts = np.bincount(np.asarray(y_train, dtype=int), minlength=2)
    if np.any(counts == 0):
        raise ValueError("Logistic training requires both outcome classes")
    balanced = {i: float(len(y_train) / (2 * counts[i])) for i in (0, 1)}
    method = config.get("logistic_weight_normalization", "none")
    multiplier = max(balanced.values()) if method == "max_one_equivalent_C" else 1.0
    actual = {i: balanced[i] / multiplier for i in (0, 1)}
    return {
        "normalization": method,
        "target_class_weight": "balanced",
        "balanced_class_weights": balanced,
        "effective_class_weights": actual,
        "weight_divisor": multiplier,
        "nominal_C": float(params["C"]),
        "effective_C": float(params["C"]) * multiplier,
        "class_weight_parameter": actual
        if method == "max_one_equivalent_C"
        else "balanced",
        "objective_equivalent_to_balanced_nominal_C": True,
        "penalty": "elasticnet",
        "solver": "saga",
        "l1_ratio": float(params["l1_ratio"]),
    }


def final_logistic_estimation_spec(
    params: dict, y_train, config: dict, refit_mode: str
) -> dict:
    if refit_mode == "penalized_balanced":
        return logistic_estimation_spec(params, y_train, config)
    if refit_mode not in COMPACT_REFIT_MODES:
        raise ValueError("Unknown compact logistic refit mode")
    counts = np.bincount(np.asarray(y_train, dtype=int), minlength=2)
    if np.any(counts == 0):
        raise ValueError("Logistic training requires both outcome classes")
    balanced = {i: float(len(y_train) / (2 * counts[i])) for i in (0, 1)}
    use_balanced = refit_mode == "unpenalized_balanced"
    return {
        "normalization": "none",
        "target_class_weight": "balanced" if use_balanced else None,
        "balanced_class_weights": balanced,
        "effective_class_weights": balanced if use_balanced else {0: 1.0, 1: 1.0},
        "weight_divisor": 1.0,
        "nominal_C": None,
        "effective_C": None,
        "class_weight_parameter": "balanced" if use_balanced else None,
        "objective_equivalent_to_balanced_nominal_C": False,
        "penalty": None,
        "solver": "lbfgs",
        "l1_ratio": None,
    }


def _model(algorithm: str, params: dict, y_train, seed: int, config: dict):
    if algorithm == "logistic":
        forbidden = set(params) - {"C", "l1_ratio"}
        if forbidden:
            raise ValueError(f"Unsupported logistic grid keys: {sorted(forbidden)}")
        estimation = logistic_estimation_spec(params, y_train, config)
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            class_weight=estimation["class_weight_parameter"],
            C=estimation["effective_C"],
            l1_ratio=float(params["l1_ratio"]),
            max_iter=config["logistic_max_iter"],
            tol=config["logistic_tol"],
            random_state=seed,
        )
    positive = int(np.sum(y_train))
    if not 0 < positive < len(y_train):
        raise ValueError("Training model requires both classes")
    forbidden = set(params) & {
        "scale_pos_weight",
        "n_jobs",
        "random_state",
        "device",
        "tree_method",
    }
    if forbidden:
        raise ValueError(
            f"XGBoost grid cannot override controlled settings: {sorted(forbidden)}"
        )
    return xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1,
        random_state=seed,
        device=config["device"],
        verbosity=0,
        scale_pos_weight=(len(y_train) - positive) / positive,
        **params,
    )


def _fit_model(algorithm, params, X_train, y_train, seed, config):
    model = _model(algorithm, params, y_train, seed, config)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)
    messages = list(dict.fromkeys(str(w.message) for w in captured))
    return model, messages


def unpenalized_design_diagnostics(X_train, y_train, config: dict) -> dict:
    """Check identifiability and finite-MLE existence using training rows only.

    With augmented signed design Z=(2y-1)[1,X], complete or quasi-complete
    separation exists iff some bounded beta has Z beta >= 0 and sum(Z beta)>0.
    Column rescaling improves LP conditioning without changing that geometry.
    Positive class weights do not affect separation, so this check can be cached
    for both unpenalized weighting choices on the same training subset.
    """
    values = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=int)
    diagnostic = {
        "eligible": False,
        "reason": None,
        "separation_tolerance": float(config["unpenalized_separation_tol"]),
        "lp_feasibility_tolerance": float(config["unpenalized_lp_feasibility_tol"]),
        "lp_coefficient_bound": 1.0,
    }
    if (
        values.ndim != 2
        or len(values) != len(y)
        or not np.isfinite(values).all()
        or set(np.unique(y)) != {0, 1}
    ):
        return {**diagnostic, "reason": "invalid_training_design"}
    design = np.column_stack([np.ones(len(y)), values])
    scale = np.maximum(np.max(np.abs(design), axis=0), 1.0)
    scaled = design / scale
    singular = np.linalg.svd(scaled, compute_uv=False)
    tolerance = float(singular[0] * max(scaled.shape) * np.finfo(float).eps)
    rank = int(np.sum(singular > tolerance))
    diagnostic.update(
        {
            "design_rank": rank,
            "design_columns": design.shape[1],
            "rank_tolerance": tolerance,
            "column_scales": scale.tolist(),
        }
    )
    if rank < design.shape[1]:
        return {**diagnostic, "reason": "rank_deficient_design"}
    signed = (2 * y - 1)[:, None] * scaled
    feasibility = config["unpenalized_lp_feasibility_tol"]
    try:
        result = linprog(
            -signed.sum(axis=0),
            A_ub=-signed,
            b_ub=np.zeros(len(y)),
            bounds=[(-1.0, 1.0)] * design.shape[1],
            method="highs",
            options={
                "primal_feasibility_tolerance": feasibility,
                "dual_feasibility_tolerance": feasibility,
            },
        )
    except (ValueError, RuntimeError) as error:
        return {
            **diagnostic,
            "reason": "separation_check_failed",
            "lp_error": str(error),
        }
    diagnostic.update(
        {"lp_status": int(result.status), "lp_message": str(result.message)}
    )
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        return {**diagnostic, "reason": "separation_check_failed"}
    margins = signed @ result.x
    diagnostic.update(
        {
            "separation_margin_sum": float(margins.sum()),
            "minimum_lp_margin": float(margins.min()),
        }
    )
    if margins.min() < -10 * feasibility:
        return {**diagnostic, "reason": "separation_check_infeasible_solution"}
    if margins.sum() > config["unpenalized_separation_tol"]:
        return {**diagnostic, "reason": "complete_or_quasi_separation"}
    return {**diagnostic, "eligible": True, "reason": "passed"}


def fit_unpenalized_compact(
    X_train,
    y_train,
    refit_mode: str,
    seed: int,
    config: dict,
    design_diagnostics: dict | None = None,
):
    """Return (model or None, training-only diagnostics, captured warnings)."""
    diagnostic = dict(
        design_diagnostics
        if design_diagnostics is not None
        else unpenalized_design_diagnostics(X_train, y_train, config)
    )
    diagnostic["refit_mode"] = refit_mode
    if not diagnostic["eligible"]:
        return None, diagnostic, []
    estimation = final_logistic_estimation_spec({}, y_train, config, refit_mode)
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        class_weight=estimation["class_weight_parameter"],
        max_iter=config["logistic_max_iter"],
        tol=config["logistic_tol"],
        random_state=seed,
    )
    messages = []
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model.fit(X_train, y_train)
        messages = sorted(set(str(w.message) for w in captured))
    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as error:
        return (
            None,
            {
                **diagnostic,
                "eligible": False,
                "reason": "fit_failed",
                "fit_error": str(error),
            },
            messages,
        )
    finite = bool(
        np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
    )
    iterations = int(np.max(model.n_iter_))
    diagnostic.update(
        {
            "finite_coefficients": finite,
            "n_iter": iterations,
            "max_iter": int(config["logistic_max_iter"]),
            "fit_warnings": messages,
        }
    )
    if messages:
        return (
            None,
            {**diagnostic, "eligible": False, "reason": "fit_warning"},
            messages,
        )
    if iterations >= config["logistic_max_iter"]:
        return (
            None,
            {**diagnostic, "eligible": False, "reason": "iteration_limit_reached"},
            messages,
        )
    if not finite:
        return (
            None,
            {**diagnostic, "eligible": False, "reason": "nonfinite_coefficients"},
            messages,
        )
    probability = model.predict_proba(X_train)[:, 1]
    if not np.isfinite(probability).all():
        return (
            None,
            {
                **diagnostic,
                "eligible": False,
                "reason": "nonfinite_training_predictions",
            },
            messages,
        )
    weights = np.asarray(
        [estimation["effective_class_weights"][int(label)] for label in y_train]
    )
    design = np.column_stack([np.ones(len(y_train)), np.asarray(X_train, dtype=float)])
    gradient = design.T @ (weights * (probability - y_train)) / weights.sum()
    gradient_max = float(np.max(np.abs(gradient)))
    gradient_tolerance = max(
        config["unpenalized_gradient_tol_floor"],
        config["unpenalized_gradient_tol_multiplier"] * config["logistic_tol"],
    )
    diagnostic.update(
        {
            "weighted_gradient_max_abs": gradient_max,
            "weighted_gradient_tolerance": float(gradient_tolerance),
            "max_absolute_coefficient": float(np.max(np.abs(model.coef_))),
            "absolute_intercept": float(np.max(np.abs(model.intercept_))),
        }
    )
    if not np.isfinite(gradient_max) or gradient_max > gradient_tolerance:
        return (
            None,
            {**diagnostic, "eligible": False, "reason": "gradient_not_converged"},
            messages,
        )
    return model, {**diagnostic, "eligible": True, "reason": "passed"}, messages


def _importance(model, algorithm: str, X_train: np.ndarray) -> np.ndarray:
    if algorithm == "logistic":
        return np.abs(np.asarray(model.coef_).reshape(-1))
    contributions = model.get_booster().predict(
        xgb.DMatrix(X_train), pred_contribs=True
    )
    return np.abs(contributions[:, :-1]).mean(axis=0)


def rank_features(
    model, algorithm: str, X_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    importance = _importance(model, algorithm, X_train)
    # Stable sorting resolves equal scores using the original retained-column order.
    return np.argsort(-importance, kind="stable"), importance


def _complexity_key(algorithm: str, params: dict) -> tuple:
    if algorithm == "logistic":
        return (float(params["C"]), -float(params["l1_ratio"]), stable_hash(params))
    return (
        int(params["max_depth"]),
        int(params["n_estimators"]),
        -float(params.get("reg_lambda", 0)),
        stable_hash(params),
    )


def candidate_sort_key(row: dict, algorithm: str) -> tuple:
    mode = row.get(
        "refit_mode", "penalized_balanced" if algorithm == "logistic" else "standard"
    )
    priority = COMPACT_REFIT_MODES.index(mode) if algorithm == "logistic" else 0
    return (
        -row["inner_auc"],
        row["k"] if row["k"] is not None else math.inf,
        priority,
        _complexity_key(algorithm, row["hyperparameters"]),
    )


def ranked_eligible_candidates(
    records: list[dict], algorithm: str, path: str | None = None
) -> list[dict]:
    candidates = [
        r
        for r in records
        if r.get("eligible", True)
        and r.get("inner_auc") is not None
        and np.isfinite(r["inner_auc"])
        and (path is None or r["path"] == path)
    ]
    return sorted(candidates, key=lambda row: candidate_sort_key(row, algorithm))


def threshold_for_sensitivity(y_train, probabilities, target: float = 0.95) -> float:
    """Highest threshold attaining the requested sensitivity on training scores."""
    if not 0 < target <= 1:
        raise ValueError("target sensitivity must be in (0, 1]")
    y_train = np.asarray(y_train)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y_train) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid threshold-development predictions")
    positive_scores = np.sort(probabilities[y_train == 1])[::-1]
    if not len(positive_scores):
        raise ValueError("Threshold development requires positive events")
    required = int(math.ceil(target * len(positive_scores)))
    return float(positive_scores[required - 1])


def _logit(probabilities):
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_calibrator(y_train, oof_probabilities, config):
    calibrator = LogisticRegression(
        C=config["calibration_C"],
        class_weight=None,
        solver="lbfgs",
        max_iter=2000,
        random_state=config["seed"],
    )
    calibrator.fit(_logit(oof_probabilities), y_train)
    return calibrator


def evaluate_inner_candidates(
    X_train: pd.DataFrame, y_train, algorithm: str, config: dict, outer_split: int
) -> tuple[list[dict], dict, list[dict]]:
    """Inner selection using fresh preprocessing/ranking in each inner fold.

    Return candidate records, their averaged inner-OOF scores, and preprocessing
    diagnostics.  No outer-evaluation rows or labels are accepted by this API.
    """
    config = core_normalize_config(config)
    y_train = np.asarray(y_train, dtype=int)
    if np.bincount(y_train, minlength=2).min() < config["inner_folds"]:
        raise ValueError("Too few outer-training events for configured inner folds")
    seed = config["seed"] + 7919 + int(outer_split) * 1009
    splitter = RepeatedStratifiedKFold(
        n_splits=config["inner_folds"],
        n_repeats=config["inner_repeats"],
        random_state=seed,
    )
    ks = list(range(1, min(config["compact_k_max"], X_train.shape[1]) + 1))
    candidates = []
    accumulators = {}
    for candidate_index, params in enumerate(config[f"{algorithm}_grid"]):
        for path in config["paths"]:
            for k in [None] if path == "all_features" else ks:
                modes = (
                    config["compact_logistic_refit_modes"]
                    if algorithm == "logistic" and path == "compact"
                    else [
                        "penalized_balanced" if algorithm == "logistic" else "standard"
                    ]
                )
                for mode in modes:
                    key = f"{candidate_index}:{path}:{k}"
                    if mode.startswith("unpenalized_"):
                        key += f":{mode}"
                    candidates.append(
                        {
                            "key": key,
                            "candidate_index": candidate_index,
                            "algorithm": algorithm,
                            "path": path,
                            "k": k,
                            "hyperparameters": dict(params),
                            "refit_mode": mode,
                            "fold_aucs": [],
                            "effective_k_by_inner_fold": [],
                            "warnings": [],
                            "eligible": True,
                            "exclusion_reasons": [],
                            "fit_diagnostics": [],
                        }
                    )
                    accumulators[key] = {
                        "sum": np.zeros(len(y_train)),
                        "count": np.zeros(len(y_train), dtype=int),
                    }
    diagnostics = []
    for inner_split, (fit_ids, validation_ids) in enumerate(
        splitter.split(X_train, y_train)
    ):
        preprocessor = fit_preprocessor(X_train.iloc[fit_ids], algorithm, config)
        fit_values = preprocessor.transform(X_train.iloc[fit_ids])
        validation_values = preprocessor.transform(X_train.iloc[validation_ids])
        diagnostics.append({"inner_split": inner_split, **preprocessor.metadata})
        # Reuse only identical unpenalized subsets WITHIN this training fold.
        # Penalized fits retain their original call order, parameters and seeds.
        none_design_cache, none_prediction_cache = {}, {}
        for candidate_index, params in enumerate(config[f"{algorithm}_grid"]):
            model_seed = seed + inner_split * 101
            full_model, fit_warnings = _fit_model(
                algorithm, params, fit_values, y_train[fit_ids], model_seed, config
            )
            order, _ = rank_features(full_model, algorithm, fit_values)
            # These caches are local to this fold/candidate, never shared across
            # validation folds or hyperparameter settings.
            prediction_cache = {
                fit_values.shape[1]: full_model.predict_proba(validation_values)[:, 1]
            }
            warning_cache = {fit_values.shape[1]: fit_warnings}
            for record in candidates:
                if record["candidate_index"] != candidate_index:
                    continue
                effective_k = (
                    fit_values.shape[1]
                    if record["k"] is None
                    else min(record["k"], fit_values.shape[1])
                )
                selected = np.sort(order[:effective_k])
                record["effective_k_by_inner_fold"].append(effective_k)
                if record["refit_mode"].startswith("unpenalized_"):
                    subset_key = tuple(map(int, selected))
                    if subset_key not in none_design_cache:
                        none_design_cache[subset_key] = unpenalized_design_diagnostics(
                            fit_values[:, selected], y_train[fit_ids], config
                        )
                    refit_key = (record["refit_mode"], subset_key)
                    if refit_key not in none_prediction_cache:
                        compact, check, compact_warnings = fit_unpenalized_compact(
                            fit_values[:, selected],
                            y_train[fit_ids],
                            record["refit_mode"],
                            model_seed,
                            config,
                            none_design_cache[subset_key],
                        )
                        probabilities = (
                            compact.predict_proba(validation_values[:, selected])[:, 1]
                            if check["eligible"]
                            else None
                        )
                        none_prediction_cache[refit_key] = (
                            probabilities,
                            check,
                            compact_warnings,
                        )
                    probabilities, check, compact_warnings = none_prediction_cache[
                        refit_key
                    ]
                    check = dict(check)
                    if fit_warnings:
                        check.update(
                            {
                                "eligible": False,
                                "reason": "selector_fit_warning",
                                "selector_warnings": fit_warnings,
                            }
                        )
                    record["warnings"].extend(fit_warnings + compact_warnings)
                    record["fit_diagnostics"].append(
                        {
                            "inner_split": inner_split,
                            **check,
                            "selected_features": [
                                preprocessor.feature_names[i] for i in selected
                            ],
                        }
                    )
                    if not check["eligible"]:
                        record["eligible"] = False
                        record["exclusion_reasons"].append(
                            f"inner_{inner_split}:{check['reason']}"
                        )
                        record["fold_aucs"].append(None)
                        continue
                else:
                    if effective_k not in prediction_cache:
                        compact, compact_warnings = _fit_model(
                            algorithm,
                            params,
                            fit_values[:, selected],
                            y_train[fit_ids],
                            model_seed,
                            config,
                        )
                        prediction_cache[effective_k] = compact.predict_proba(
                            validation_values[:, selected]
                        )[:, 1]
                        warning_cache[effective_k] = compact_warnings
                    probabilities = prediction_cache[effective_k]
                    record["warnings"].extend(fit_warnings + warning_cache[effective_k])
                    record["fit_diagnostics"].append(
                        {
                            "inner_split": inner_split,
                            "eligible": True,
                            "reason": "regularized_candidate",
                        }
                    )
                record["fold_aucs"].append(
                    float(roc_auc_score(y_train[validation_ids], probabilities))
                )
                accumulator = accumulators[record["key"]]
                accumulator["sum"][validation_ids] += probabilities
                accumulator["count"][validation_ids] += 1
    scores = {}
    for record in candidates:
        record["inner_auc"] = (
            float(np.mean(record["fold_aucs"])) if record["eligible"] else None
        )
        record["warnings"] = sorted(set(record["warnings"]))
        accumulator = accumulators[record["key"]]
        if record["eligible"]:
            if not np.all(accumulator["count"] == config["inner_repeats"]):
                raise RuntimeError("Inner out-of-fold coverage was incomplete")
            scores[record["key"]] = accumulator["sum"] / accumulator["count"]
    return candidates, scores, diagnostics


def _checkpoint_identity(
    X,
    y,
    patient_ids,
    train_indices,
    test_indices,
    config,
    modality,
    outer_split,
    input_hash,
    repeat,
    fold,
):
    actual_hash = input_fingerprint(X, y, patient_ids)
    if input_hash is not None and input_hash != actual_hash:
        raise ValueError("Supplied input_hash does not match the actual input matrix")
    return {
        "engine_version": CORE_ENGINE_VERSION,
        "engine_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config_hash": stable_hash(config),
        "input_hash": actual_hash,
        "split_hash": stable_hash(
            {
                "train": list(map(int, train_indices)),
                "test": list(map(int, test_indices)),
            }
        ),
        "modality": modality,
        "outer_split": int(outer_split),
        "repeat": int(repeat),
        "fold": int(fold),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
    }


def _read_checkpoint(checkpoint: Path, identity: dict):
    manifest_path = checkpoint / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("identity") != identity:
        raise ValueError(
            f"Checkpoint hash mismatch at {checkpoint}; use a new output directory"
        )
    if manifest.get("status") != "complete":
        return None
    for filename, expected in manifest["output_hashes"].items():
        path = checkpoint / filename
        if (
            not path.exists()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Checkpoint output integrity check failed: {path}")
    return {
        "status": "resumed",
        "checkpoint_dir": str(checkpoint),
        "predictions": pd.read_csv(
            checkpoint / "predictions.csv", dtype={"patient_id": str}
        ),
        "selections": json.loads((checkpoint / "selections.json").read_text()),
        "inner_metrics": pd.read_csv(checkpoint / "inner_metrics.csv"),
    }


def core_run_outer_fold(
    X: pd.DataFrame,
    y,
    patient_ids,
    train_indices,
    test_indices,
    config: dict,
    *,
    modality: str,
    outer_split: int,
    output_dir: str | Path | None = None,
    repeat: int | None = None,
    fold: int | None = None,
    input_hash: str | None = None,
    resume: bool = True,
) -> dict:
    """Train/evaluate all requested procedures for one fixed outer partition.

    Outer evaluation labels are used only when constructing the saved prediction
    table.  They never enter any model-selection, calibration, or threshold call.
    """
    started = time.monotonic()
    config = core_normalize_config(config)
    X, y, patient_ids = _validate_arrays(X, y, patient_ids)
    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    combined = np.r_[train_indices, test_indices]
    if (
        len(combined) != len(X)
        or len(np.unique(combined)) != len(X)
        or set(combined) != set(range(len(X)))
    ):
        raise ValueError("Outer indices must be a disjoint complete partition")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", modality) or modality in {".", ".."}:
        raise ValueError("Unsafe modality name")
    repeat = outer_split // config["outer_folds"] if repeat is None else repeat
    fold = outer_split % config["outer_folds"] if fold is None else fold
    identity = _checkpoint_identity(
        X,
        y,
        patient_ids,
        train_indices,
        test_indices,
        config,
        modality,
        outer_split,
        input_hash,
        repeat,
        fold,
    )
    checkpoint = None
    if output_dir is not None:
        checkpoint = (
            Path(output_dir) / "checkpoints" / modality / f"outer_{outer_split:03d}"
        )
        checkpoint.mkdir(parents=True, exist_ok=True)
        existing = _read_checkpoint(checkpoint, identity)
        if existing is not None:
            if not resume:
                raise ValueError(
                    "Checkpoint already exists; choose a new output directory"
                )
            return existing
        _atomic_json(
            checkpoint / "manifest.json", {"identity": identity, "status": "running"}
        )

    X_train = X.iloc[train_indices].reset_index(drop=True)
    y_train = y[train_indices]
    X_test = X.iloc[test_indices]
    predictions, selections, metric_rows, selected_oof_frames = [], [], [], []
    inner_diagnostics = {}
    for algorithm in config["algorithms"]:
        algorithm_started = time.monotonic()
        records, oof_scores, diagnostics = evaluate_inner_candidates(
            X_train, y_train, algorithm, config, outer_split
        )
        inner_diagnostics[algorithm] = diagnostics
        for record in records:
            metric_rows.append(
                {
                    "modality": modality,
                    "outer_split": outer_split,
                    "repeat": repeat,
                    "fold": fold,
                    "algorithm": algorithm,
                    "path": record["path"],
                    "candidate_index": record["candidate_index"],
                    "candidate_key": record["key"],
                    "refit_mode": record["refit_mode"],
                    "eligible": record["eligible"],
                    "exclusion_reasons": json.dumps(record["exclusion_reasons"]),
                    "fit_diagnostics": json.dumps(record["fit_diagnostics"]),
                    "k": record["k"],
                    "inner_auc": record["inner_auc"],
                    "hyperparameters": json.dumps(
                        record["hyperparameters"], sort_keys=True
                    ),
                    "fold_aucs": json.dumps(record["fold_aucs"]),
                    "effective_k_by_inner_fold": json.dumps(
                        record["effective_k_by_inner_fold"]
                    ),
                    "warnings": json.dumps(record["warnings"]),
                }
            )
        preprocessor = fit_preprocessor(X_train, algorithm, config)
        train_values = preprocessor.transform(X_train)
        test_values = preprocessor.transform(X_test)
        full_cache = {}
        final_cache = {}
        none_design_cache = {}
        model_seed = config["seed"] + 200003 + outer_split * 1009
        for path in config["paths"]:
            ordered = ranked_eligible_candidates(records, algorithm, path)
            if not ordered:
                raise RuntimeError(
                    f"No inner-eligible candidates for {algorithm}/{path}"
                )
            initial_key = ordered[0]["key"]
            attempts = []
            for selection in ordered:
                params = selection["hyperparameters"]
                candidate_index = selection["candidate_index"]
                mode = selection["refit_mode"]
                if candidate_index not in full_cache:
                    selector, selector_warnings = _fit_model(
                        algorithm, params, train_values, y_train, model_seed, config
                    )
                    order, importance = rank_features(selector, algorithm, train_values)
                    full_cache[candidate_index] = (
                        selector,
                        selector_warnings,
                        order,
                        importance,
                    )
                selector, selector_warnings, order, importance = full_cache[
                    candidate_index
                ]
                effective_k = (
                    train_values.shape[1]
                    if selection["k"] is None
                    else min(selection["k"], train_values.shape[1])
                )
                selected = np.sort(order[:effective_k])
                if mode.startswith("unpenalized_"):
                    subset_key = tuple(map(int, selected))
                    if subset_key not in none_design_cache:
                        none_design_cache[subset_key] = unpenalized_design_diagnostics(
                            train_values[:, selected], y_train, config
                        )
                    cache_key = (mode, subset_key)
                    if cache_key not in final_cache:
                        model, check, model_warnings = fit_unpenalized_compact(
                            train_values[:, selected],
                            y_train,
                            mode,
                            model_seed,
                            config,
                            none_design_cache[subset_key],
                        )
                        final_cache[cache_key] = model, model_warnings, check
                    model, model_warnings, check = final_cache[cache_key]
                    check = dict(check)
                    if selector_warnings:
                        check.update(
                            {
                                "eligible": False,
                                "reason": "selector_fit_warning",
                                "selector_warnings": selector_warnings,
                            }
                        )
                else:
                    cache_key = (candidate_index, effective_k, mode)
                    if cache_key not in final_cache:
                        if effective_k == train_values.shape[1]:
                            model, model_warnings = selector, selector_warnings
                        else:
                            model, model_warnings = _fit_model(
                                algorithm,
                                params,
                                train_values[:, selected],
                                y_train,
                                model_seed,
                                config,
                            )
                        final_cache[cache_key] = (
                            model,
                            model_warnings,
                            {"eligible": True, "reason": "regularized_candidate"},
                        )
                    model, model_warnings, check = final_cache[cache_key]
                attempts.append(
                    {
                        "candidate_key": selection["key"],
                        "refit_mode": mode,
                        "eligible": check["eligible"],
                        "reason": check["reason"],
                        "diagnostics": check,
                        "effective_k": effective_k,
                        "selected_features": [
                            preprocessor.feature_names[i] for i in selected
                        ],
                    }
                )
                if check["eligible"]:
                    break
            else:
                raise RuntimeError(
                    f"No candidate passed outer-training refit checks for {algorithm}/{path}"
                )
            # No outer-evaluation prediction is made until eligibility/fallback
            # is resolved entirely from the outer training data.
            raw = model.predict_proba(test_values[:, selected])[:, 1]
            train_oof = oof_scores[selection["key"]]
            calibrator = fit_calibrator(y_train, train_oof, config)
            calibrated = calibrator.predict_proba(_logit(raw))[:, 1]
            calibrated_oof = calibrator.predict_proba(_logit(train_oof))[:, 1]
            threshold_raw = threshold_for_sensitivity(
                y_train, train_oof, config["target_sensitivity"]
            )
            threshold_calibrated = threshold_for_sensitivity(
                y_train, calibrated_oof, config["target_sensitivity"]
            )
            selected_oof_frames.append(
                pd.DataFrame(
                    {
                        "patient_id": patient_ids[train_indices],
                        "y": y_train,
                        "modality": modality,
                        "algorithm": algorithm,
                        "path": path,
                        "outer_split": outer_split,
                        "probability_raw": train_oof,
                        "candidate_key": selection["key"],
                        "refit_mode": mode,
                        "probability_calibrated": calibrated_oof,
                        "threshold_raw": threshold_raw,
                        "threshold_calibrated": threshold_calibrated,
                    }
                )
            )
            names = [preprocessor.feature_names[i] for i in selected]
            fitted_importance = _importance(model, algorithm, train_values[:, selected])
            feature_importance = [
                {"feature": n, "importance": float(v)}
                for n, v in zip(names, fitted_importance)
            ]
            if algorithm == "logistic":
                for row, coefficient in zip(
                    feature_importance, model.coef_.reshape(-1)
                ):
                    row["coefficient"] = float(coefficient)
            metadata = {
                "modality": modality,
                "algorithm": algorithm,
                "path": path,
                "outer_split": outer_split,
                "repeat": repeat,
                "fold": fold,
                "selected_k": selection["k"],
                "effective_k": effective_k,
                "selected_features": names,
                "hyperparameters": params,
                "refit_mode": mode,
                "selected_candidate_key": selection["key"],
                "initial_candidate_key": initial_key,
                "selection_fallback_used": selection["key"] != initial_key,
                "outer_refit_attempts": attempts,
                "final_refit_diagnostics": check,
                "selected_clinical_count": sum(
                    n in config.get("clinical_features", []) for n in names
                ),
                "selected_other_count": sum(
                    n not in config.get("clinical_features", []) for n in names
                ),
                "clinical_feature_names_specified": bool(
                    config.get("clinical_features")
                ),
                "inner_auc": selection["inner_auc"],
                "inner_fold_aucs": selection["fold_aucs"],
                "feature_importance": feature_importance,
                "selector_ranking": [
                    {
                        "feature": preprocessor.feature_names[i],
                        "importance": float(importance[i]),
                    }
                    for i in order
                ],
                "calibration": {
                    "method": "logistic_on_inner_oof_logit",
                    "source_candidate_key": selection["key"],
                    "C": config["calibration_C"],
                    "coefficient": float(calibrator.coef_[0, 0]),
                    "intercept": float(calibrator.intercept_[0]),
                    "secondary_analysis": True,
                },
                "threshold_raw": threshold_raw,
                "threshold_calibrated": threshold_calibrated,
                "target_sensitivity": config["target_sensitivity"],
                "training_ids": patient_ids[train_indices].tolist(),
                "evaluation_ids": patient_ids[test_indices].tolist(),
                "training_n": len(train_indices),
                "training_events": int(y_train.sum()),
                "preprocessing": preprocessor.metadata,
                "missing_evaluation_values": int(X_test.isna().sum().sum()),
                "warnings": sorted(
                    set(selection["warnings"] + selector_warnings + model_warnings)
                ),
                "algorithm_elapsed_seconds": time.monotonic() - algorithm_started,
            }
            if algorithm == "logistic":
                metadata["logistic_estimation"] = final_logistic_estimation_spec(
                    params, y_train, config, mode
                )
                metadata["selector_logistic_estimation"] = logistic_estimation_spec(
                    params, y_train, config
                )
            selections.append(metadata)
            predictions.append(
                pd.DataFrame(
                    {
                        "patient_id": patient_ids[test_indices],
                        "y": y[test_indices],
                        "modality": modality,
                        "algorithm": algorithm,
                        "path": path,
                        "outer_split": outer_split,
                        "repeat": repeat,
                        "fold": fold,
                        "probability_raw": raw,
                        "probability_calibrated": calibrated,
                        "threshold_raw": threshold_raw,
                        "threshold_calibrated": threshold_calibrated,
                        "predicted_raw": (raw >= threshold_raw).astype(int),
                        "predicted_calibrated": (
                            calibrated >= threshold_calibrated
                        ).astype(int),
                    }
                )
            )
            if checkpoint is not None and config["save_models"]:
                target = checkpoint / f"{algorithm}_{path}.joblib"
                tmp = target.with_name(target.name + f".tmp-{os.getpid()}")
                joblib.dump(
                    {
                        "preprocessor": preprocessor,
                        "selected_indices": selected,
                        "model": model,
                        "selector_model": selector,
                        "candidate_key": selection["key"],
                        "refit_mode": mode,
                        "calibrator": calibrator,
                        "threshold_raw": threshold_raw,
                        "threshold_calibrated": threshold_calibrated,
                    },
                    tmp,
                )
                tmp.replace(target)
    predictions_frame = pd.concat(predictions, ignore_index=True)
    metrics_frame = pd.DataFrame(metric_rows)
    if checkpoint is not None:
        _atomic_csv(checkpoint / "predictions.csv", predictions_frame)
        _atomic_csv(checkpoint / "inner_metrics.csv", metrics_frame)
        _atomic_json(checkpoint / "selections.json", selections)
        _atomic_json(checkpoint / "inner_preprocessing.json", inner_diagnostics)
        _atomic_csv(
            checkpoint / "inner_selected_oof.csv",
            pd.concat(selected_oof_frames, ignore_index=True),
        )
        filenames = [
            "predictions.csv",
            "inner_metrics.csv",
            "selections.json",
            "inner_preprocessing.json",
            "inner_selected_oof.csv",
        ]
        if config["save_models"]:
            filenames.extend(
                f"{a}_{p}.joblib" for a in config["algorithms"] for p in config["paths"]
            )
        hashes = {
            name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
            for name in filenames
        }
        _atomic_json(
            checkpoint / "manifest.json",
            {
                "identity": identity,
                "status": "complete",
                "elapsed_seconds": time.monotonic() - started,
                "output_hashes": hashes,
            },
        )
    return {
        "status": "completed",
        "checkpoint_dir": str(checkpoint) if checkpoint else None,
        "predictions": predictions_frame,
        "selections": selections,
        "inner_metrics": metrics_frame,
        "elapsed_seconds": time.monotonic() - started,
    }


def core_aggregate_checkpoints(output_dir: str | Path, config: dict) -> dict:
    """Combine complete checkpoints; fail if any belong to another config/code."""
    output = Path(output_dir)
    config = core_normalize_config(config)
    predictions, metrics, selections, completed = [], [], [], []
    for manifest_path in sorted(
        (output / "checkpoints").glob("*/outer_*/manifest.json")
    ):
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") != "complete":
            continue
        identity = manifest["identity"]
        if (
            identity["config_hash"] != stable_hash(config)
            or identity["engine_sha256"]
            != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Cannot aggregate checkpoints from a different config or engine"
            )
        result = _read_checkpoint(manifest_path.parent, identity)
        predictions.append(result["predictions"])
        metrics.append(result["inner_metrics"])
        selections.extend(result["selections"])
        completed.append(
            {"modality": identity["modality"], "outer_split": identity["outer_split"]}
        )
    if not predictions:
        raise ValueError("No complete checkpoints to aggregate")
    combined = pd.concat(predictions, ignore_index=True)
    if combined.duplicated(
        ["patient_id", "modality", "algorithm", "path", "outer_split"]
    ).any():
        raise ValueError("Duplicate patient/procedure/split predictions")
    _atomic_csv(output / "predictions.csv", combined)
    _atomic_csv(output / "inner_metrics.csv", pd.concat(metrics, ignore_index=True))
    _atomic_json(output / "selections.json", selections)
    summary = {
        "config_hash": stable_hash(config),
        "completed_checkpoints": completed,
        "n_prediction_rows": len(combined),
        "engine_version": CORE_ENGINE_VERSION,
    }
    _atomic_json(output / "aggregation_manifest.json", summary)
    return summary


# Feature ranking and fixed-feature-count models


SELECTION_ENGINE_VERSION = "2026-10-20-fixed-completed-mice.1"
PREDICTION_COLUMNS = [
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
]


def selection_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection_normalize_config(config: dict) -> dict:
    result = core_normalize_config(
        {
            "inner_folds": 5,
            "inner_repeats": 5,
            "fixed_k_max": 15,
            "ranking_top_n": 15,
            "ranking_zero_tolerance": 1e-6,
            "fixed_k_seed_policy": "original_inner_partition_corrected_fit",
            "compact_logistic_refit_modes": list(COMPACT_REFIT_MODES),
            **config,
        }
    )
    for key in ("fixed_k_max", "ranking_top_n"):
        if not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if result["ranking_top_n"] < result["fixed_k_max"]:
        raise ValueError("ranking_top_n must cover the requested fixed-k range")
    if (
        not np.isfinite(result["ranking_zero_tolerance"])
        or result["ranking_zero_tolerance"] < 0
    ):
        raise ValueError("ranking_zero_tolerance must be finite and nonnegative")
    if result["fixed_k_seed_policy"] != "original_inner_partition_corrected_fit":
        raise ValueError("Unsupported fixed-k partition/estimator seed policy")
    return result


def selector_id(algorithm: str, index: int) -> str:
    return f"{algorithm}_s{index:02d}"


def candidate_id(algorithm: str, index: int, k: int, mode: str) -> str:
    return f"{selector_id(algorithm, index)}_k{k:02d}_{mode}"


def per_fit_top_features(
    names, signed, absolute, algorithm: str, config: dict
) -> list[dict]:
    """Original per-fit ordering; LR discards zeros, XGBoost retains them."""
    entries = [
        (str(name), float(value), float(magnitude))
        for name, value, magnitude in zip(names, signed, absolute)
    ]
    if not all(
        np.isfinite(value) and np.isfinite(magnitude) for _, value, magnitude in entries
    ):
        raise ValueError("Nonfinite selector importance")
    if algorithm == "logistic":
        entries = [
            entry for entry in entries if entry[2] > config["ranking_zero_tolerance"]
        ]
    entries.sort(key=lambda entry: (-entry[2], entry[0]))
    return [
        {
            "feature": name,
            "feature_rank": rank,
            "coefficient": value,
            "abs_coefficient": magnitude,
        }
        for rank, (name, value, magnitude) in enumerate(
            entries[: config["ranking_top_n"]], 1
        )
    ]


def per_fit_feature_importances(names, signed, absolute) -> list[dict]:
    """Every eligible predictor, including true zeros; no top-15 truncation."""
    if not (len(names) == len(signed) == len(absolute)) or len(set(names)) != len(
        names
    ):
        raise ValueError("Feature importance vectors must be aligned and unique")
    entries = [
        (str(name), float(value), float(magnitude))
        for name, value, magnitude in zip(names, signed, absolute)
    ]
    if not all(
        np.isfinite(value) and np.isfinite(magnitude) and magnitude >= 0
        for _, value, magnitude in entries
    ):
        raise ValueError("Invalid full feature importance")
    entries.sort(key=lambda entry: (-entry[2], entry[0]))
    return [
        {
            "feature": name,
            "feature_rank": rank,
            "coefficient": value,
            "abs_coefficient": magnitude,
        }
        for rank, (name, value, magnitude) in enumerate(entries, 1)
    ]


def aggregate_rankings(inner_fits: list[dict], n_fits: int) -> list[dict]:
    """Mean absolute importance over eligible fits; frequency is descriptive only."""
    if len(inner_fits) != n_fits or n_fits < 1:
        raise ValueError("Declared inner fit coverage differs")
    rows = [row for fit in inner_fits for row in fit["feature_importances"]]
    if not rows:
        return []
    table = pd.DataFrame(rows)
    table["positive"] = table.coefficient > 0
    table["negative"] = table.coefficient < 0
    table["zero"] = table.coefficient == 0
    grouped = (
        table.groupby("feature", dropna=False)
        .agg(
            eligible_count=("feature", "size"),
            mean_coefficient=("coefficient", "mean"),
            median_coefficient=("coefficient", "median"),
            mean_abs_coefficient=("abs_coefficient", "mean"),
            max_abs_coefficient=("abs_coefficient", "max"),
            mean_rank=("feature_rank", "mean"),
            best_rank=("feature_rank", "min"),
            positive_count=("positive", "sum"),
            negative_count=("negative", "sum"),
            zero_count=("zero", "sum"),
        )
        .reset_index()
    )
    top = pd.DataFrame([row for fit in inner_fits for row in fit["top_features"]])
    counts = top.groupby("feature").size().to_dict() if len(top) else {}
    top_means = (
        top.groupby("feature").abs_coefficient.mean().to_dict() if len(top) else {}
    )
    grouped["selected_count"] = grouped.feature.map(counts).fillna(0).astype(int)
    grouped["mean_abs_importance_among_top15"] = grouped.feature.map(top_means)
    grouped["eligibility_frequency"] = grouped.eligible_count / n_fits
    grouped["selection_frequency"] = grouped.selected_count / n_fits
    grouped["dominant_sign"] = np.where(
        grouped.positive_count >= grouped.negative_count, "positive", "negative"
    )
    grouped.loc[grouped.eligible_count == grouped.zero_count, "dominant_sign"] = "zero"
    grouped["sign_stability"] = (
        grouped[["positive_count", "negative_count", "zero_count"]].max(axis=1)
        / grouped.eligible_count
    )
    grouped = grouped.sort_values(
        ["mean_abs_coefficient", "feature"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    grouped["aggregated_rank"] = np.arange(1, len(grouped) + 1)
    return (
        grouped.astype(object).where(pd.notna(grouped), None).to_dict(orient="records")
    )


def build_rankings(
    X_train: pd.DataFrame,
    y_train,
    training_ids,
    config: dict,
    algorithm: str,
    outer_split: int,
) -> list[dict]:
    """Only outer-training inputs are accepted by the ranking API."""
    config = selection_normalize_config(config)
    y_train = np.asarray(y_train, int)
    training_ids = np.asarray(training_ids, str)
    if np.bincount(y_train, minlength=2).min() < config["inner_folds"]:
        raise ValueError("Insufficient training outcomes for the declared inner folds")
    partition_seed = config["seed"] + 1001 + outer_split
    fit_seed = config["seed"] + 7919 + outer_split * 1009
    splitter = RepeatedStratifiedKFold(
        n_splits=config["inner_folds"],
        n_repeats=config["inner_repeats"],
        random_state=partition_seed,
    )
    records = [
        {
            "algorithm": algorithm,
            "selector_id": selector_id(algorithm, i),
            "selector_index": i,
            "selector_parameters": dict(params),
            "inner_fits": [],
            "status": "complete",
            "reason": "passed",
        }
        for i, params in enumerate(config[f"{algorithm}_grid"])
    ]
    for inner_split, (fit_indices, validation_indices) in enumerate(
        splitter.split(X_train, y_train)
    ):
        processor = fit_preprocessor(X_train.iloc[fit_indices], algorithm, config)
        values = processor.transform(X_train.iloc[fit_indices])
        model_seed = fit_seed + inner_split * 101
        for record in records:
            fit = {
                "inner_split": inner_split,
                "seed": model_seed,
                "partition_seed": partition_seed,
                "training_ids": training_ids[fit_indices].tolist(),
                "validation_ids": training_ids[validation_indices].tolist(),
                "training_n": len(fit_indices),
                "training_events": int(y_train[fit_indices].sum()),
                "preprocessing": processor.metadata,
                "feature_importances": [],
                "top_features": [],
                "warnings": [],
                "status": "complete",
                "reason": "passed",
            }
            try:
                model, messages = _fit_model(
                    algorithm,
                    record["selector_parameters"],
                    values,
                    y_train[fit_indices],
                    model_seed,
                    config,
                )
                fit["warnings"] = messages
                if messages:
                    fit.update(status="unavailable", reason="selector_fit_warning")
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
                fit["top_features"] = per_fit_top_features(
                    processor.feature_names, signed, absolute, algorithm, config
                )
                fit["feature_importances"] = per_fit_feature_importances(
                    processor.feature_names, signed, absolute
                )
            except (
                ValueError,
                RuntimeError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as error:
                fit.update(
                    status="unavailable", reason="selector_fit_failed", error=str(error)
                )
            record["inner_fits"].append(fit)
            if fit["status"] != "complete":
                record.update(
                    status="unavailable", reason="one_or_more_selector_fits_failed"
                )
    for record in records:
        count = config["inner_folds"] * config["inner_repeats"]
        if len(record["inner_fits"]) != count:
            raise RuntimeError("Incomplete ranking fit coverage")
        record["n_inner_fits"] = count
        record["aggregate_features"] = aggregate_rankings(record["inner_fits"], count)
        eligible = [
            row
            for row in record["aggregate_features"]
            if algorithm != "logistic"
            or row["mean_abs_coefficient"] > config["ranking_zero_tolerance"]
        ]
        record["ranked_features"] = [
            row["feature"] for row in eligible[: config["ranking_top_n"]]
        ]
        record["importance_definition"] = (
            "standardized_coefficient"
            if algorithm == "logistic"
            else "training_mean_abs_TreeSHAP"
        )
        record["aggregation_definition"] = (
            "mean_abs_across_eligible_fits_desc,feature_name_asc"
        )
        record["frequency_role"] = "descriptive_only_not_selection_or_tiebreak"
        record["missing_importance_policy"] = (
            "filtered_predictor_unavailable_not_zero;true_fitted_zeros_included"
        )
    return records


def fit_outer_preprocessor(X_train: pd.DataFrame, algorithm: str, config: dict):
    """Scale exact prefixes; preserve completed inputs or use explicitly configured legacy imputation."""
    config = selection_normalize_config(config)
    names = list(X_train.columns)
    values = X_train.to_numpy(float)
    rules = config.get("derived_features", {})
    imputer, filled, derived_counts = fit_missing_value_preprocessing(
        values, names, config
    )
    scaler = StandardScaler().fit(filled) if algorithm == "logistic" else None
    metadata = {
        "n_input_features": len(names),
        "retained_features": names,
        "filtering": "none_at_final_refit_exact_aggregated_prefix_preserved",
        "scaled": scaler is not None,
        "missing_training_values": int(np.isnan(values).sum()),
        "derived_training_imputation_counts": derived_counts,
        "derived_feature_rules": rules,
        "missing_data_policy": config["missing_data_policy"],
        "imputation_fitted": imputer is not None,
        "completed_input_values_preserved": imputer is None,
    }
    return FittedPreprocessor(
        names, imputer, np.arange(len(names)), names, scaler, metadata, rules
    )


def final_parameters(algorithm, params, mode, y_train, seed, config):
    if algorithm == "logistic":
        estimation = final_logistic_estimation_spec(params, y_train, config, mode)
        result = {
            "penalty": estimation["penalty"],
            "solver": estimation["solver"],
            "class_weight": estimation["class_weight_parameter"],
            "max_iter": config["logistic_max_iter"],
            "tol": config["logistic_tol"],
            "random_state": seed,
        }
        if mode == "penalized_balanced":
            result.update(C=estimation["effective_C"], l1_ratio=params["l1_ratio"])
        return result, estimation
    positive = int(np.sum(y_train))
    return {
        **params,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
        "device": config["device"],
        "verbosity": 0,
        "scale_pos_weight": (len(y_train) - positive) / positive,
    }, None


def checkpoint_identity(X, y, ids, train, test, config, modality, split, repeat, fold):
    return {
        "engine_version": SELECTION_ENGINE_VERSION,
        "engine_sha256": selection_sha256(Path(__file__)),
        "utility_engine_sha256": selection_sha256(Path(__file__)),
        "config_hash": stable_hash(config),
        "input_hash": input_fingerprint(X, y, ids),
        "split_hash": stable_hash(
            {"train": list(map(int, train)), "test": list(map(int, test))}
        ),
        "modality": modality,
        "outer_split": split,
        "repeat": repeat,
        "fold": fold,
    }


def read_checkpoint(path: Path, identity: dict):
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest["identity"] != identity:
        raise ValueError("Checkpoint hash mismatch; use a new output directory")
    if manifest["status"] != "complete":
        return None
    for filename, digest in manifest["output_hashes"].items():
        target = path / filename
        if not target.exists() or selection_sha256(target) != digest:
            raise ValueError(f"Checkpoint output integrity failure: {filename}")
    return {
        "status": "resumed",
        "checkpoint_dir": str(path),
        "candidates": json.loads((path / "candidates.json").read_text()),
        "predictions": pd.read_csv(
            path / "predictions.csv",
            dtype={"patient_id": str},
            float_precision="round_trip",
        ),
    }


def csv_candidates(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                key: json.dumps(
                    value,
                    sort_keys=True,
                    default=_json_default,
                    allow_nan=False,
                )
                if isinstance(value, (list, dict))
                else value
                for key, value in record.items()
            }
        )
    return pd.DataFrame(rows)


def selection_run_outer_fold(
    X,
    y,
    patient_ids,
    train_indices,
    test_indices,
    config,
    *,
    modality: str,
    outer_split: int,
    output_dir=None,
    repeat=None,
    fold=None,
):
    started = time.monotonic()
    config = selection_normalize_config(config)
    X, y, ids = _validate_arrays(X, y, patient_ids)
    train, test = np.asarray(train_indices, int), np.asarray(test_indices, int)
    joined = np.r_[train, test]
    if (
        len(joined) != len(X)
        or len(np.unique(joined)) != len(X)
        or set(joined) != set(range(len(X)))
    ):
        raise ValueError("Outer indices must form a disjoint complete partition")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", modality) or modality in {".", ".."}:
        raise ValueError("Unsafe modality name")
    repeat = outer_split // config["outer_folds"] if repeat is None else repeat
    fold = outer_split % config["outer_folds"] if fold is None else fold
    identity = checkpoint_identity(
        X, y, ids, train, test, config, modality, outer_split, repeat, fold
    )
    checkpoint = None
    if output_dir is not None:
        checkpoint = (
            Path(output_dir) / "checkpoints" / modality / f"outer_{outer_split:03d}"
        )
        checkpoint.mkdir(parents=True, exist_ok=True)
        existing = read_checkpoint(checkpoint, identity)
        if existing is not None:
            return existing
        _atomic_json(
            checkpoint / "manifest.json", {"identity": identity, "status": "running"}
        )
    X_train, y_train = X.iloc[train].reset_index(drop=True), y[train]
    records, predictions, rankings = [], [], []
    bundle = {"preprocessors": {}, "models": {}}
    max_k = min(config["fixed_k_max"], X.shape[1])
    model_seed = config["seed"] + 200003 + outer_split * 1009
    for algorithm in config["algorithms"]:
        algorithm_rankings = build_rankings(
            X_train, y_train, ids[train], config, algorithm, outer_split
        )
        rankings.extend(algorithm_rankings)
        processor = fit_outer_preprocessor(X_train, algorithm, config)
        bundle["preprocessors"][algorithm] = processor
        values = processor.transform(X_train)
        test_values = processor.transform(X.iloc[test])
        lookup = {name: index for index, name in enumerate(processor.feature_names)}
        model_cache, design_cache = {}, {}
        for ranking in algorithm_rankings:
            index, params = ranking["selector_index"], ranking["selector_parameters"]
            modes = (
                config["compact_logistic_refit_modes"]
                if algorithm == "logistic"
                else ["standard"]
            )
            selector_warnings = sorted(
                {
                    message
                    for fit in ranking["inner_fits"]
                    for message in fit["warnings"]
                }
            )
            for k in range(1, max_k + 1):
                for mode in modes:
                    identifier = candidate_id(algorithm, index, k, mode)
                    final_params, estimation = final_parameters(
                        algorithm, params, mode, y_train, model_seed, config
                    )
                    record = {
                        "modality": modality,
                        "candidate_id": identifier,
                        "candidate_label": identifier,
                        "algorithm": algorithm,
                        "selector_id": ranking["selector_id"],
                        "selector_index": index,
                        "selector_parameters": params,
                        "refit_mode": mode,
                        "final_parameters": final_params,
                        "requested_k": k,
                        "effective_k": None,
                        "status": "unavailable",
                        "reason": None,
                        "outer_split": outer_split,
                        "repeat": repeat,
                        "fold": fold,
                        "selected_features": [],
                        "available_ranked_features": len(ranking["ranked_features"]),
                        "training_n": len(train),
                        "training_events": int(y_train.sum()),
                        "training_ids": ids[train].tolist(),
                        "evaluation_ids": ids[test].tolist(),
                        "warnings": selector_warnings,
                        "eligibility": {},
                        "logistic_estimation": estimation,
                    }
                    if ranking["status"] != "complete":
                        record["reason"] = "selector_unavailable"
                    elif len(ranking["ranked_features"]) < k:
                        record["reason"] = "insufficient_ranked_features"
                    else:
                        names = ranking["ranked_features"][:k]
                        indices = np.asarray([lookup[name] for name in names], int)
                        record.update(selected_features=names, effective_k=k)
                        subset = tuple(map(int, indices))
                        key = (
                            mode,
                            subset,
                            stable_hash(params)
                            if not mode.startswith("unpenalized_")
                            else None,
                        )
                        if key not in model_cache:
                            try:
                                if mode.startswith("unpenalized_"):
                                    if subset not in design_cache:
                                        design_cache[subset] = (
                                            unpenalized_design_diagnostics(
                                                values[:, indices], y_train, config
                                            )
                                        )
                                    model, check, messages = fit_unpenalized_compact(
                                        values[:, indices],
                                        y_train,
                                        mode,
                                        model_seed,
                                        config,
                                        design_cache[subset],
                                    )
                                else:
                                    model, messages = _fit_model(
                                        algorithm,
                                        params,
                                        values[:, indices],
                                        y_train,
                                        model_seed,
                                        config,
                                    )
                                    check = {
                                        "eligible": not messages,
                                        "reason": "passed"
                                        if not messages
                                        else "final_fit_warning",
                                    }
                                    if algorithm == "logistic" and (
                                        not np.isfinite(model.coef_).all()
                                        or not np.isfinite(model.intercept_).all()
                                    ):
                                        check = {
                                            "eligible": False,
                                            "reason": "nonfinite_coefficients",
                                        }
                                    if (
                                        check["eligible"]
                                        and not np.isfinite(
                                            model.predict_proba(values[:, indices])
                                        ).all()
                                    ):
                                        check = {
                                            "eligible": False,
                                            "reason": "nonfinite_training_predictions",
                                        }
                                model_cache[key] = model, check, messages
                            except (
                                ValueError,
                                RuntimeError,
                                FloatingPointError,
                                np.linalg.LinAlgError,
                            ) as error:
                                model_cache[key] = (
                                    None,
                                    {
                                        "eligible": False,
                                        "reason": "final_fit_failed",
                                        "error": str(error),
                                    },
                                    [],
                                )
                        model, check, messages = model_cache[key]
                        record.update(
                            eligibility=check,
                            warnings=sorted(set(selector_warnings + messages)),
                            reason=check["reason"],
                        )
                        if check["eligible"]:
                            probability = model.predict_proba(test_values[:, indices])[
                                :, 1
                            ]
                            if not np.isfinite(probability).all():
                                raise ValueError(
                                    "Nonfinite held-out prediction from eligible fitted model"
                                )
                            record["status"] = "complete"
                            bundle["models"][identifier] = {
                                "model": model,
                                "selected_indices": indices,
                                "algorithm": algorithm,
                                "selected_features": names,
                                "candidate_id": identifier,
                            }
                            predictions.append(
                                pd.DataFrame(
                                    {
                                        "patient_id": ids[test],
                                        "y": y[test],
                                        **{
                                            name: record[name]
                                            for name in PREDICTION_COLUMNS
                                            if name
                                            not in {
                                                "patient_id",
                                                "y",
                                                "probability_raw",
                                            }
                                        },
                                        "probability_raw": probability,
                                    }
                                )
                            )
                    records.append(record)
    prediction_frame = (
        pd.concat(predictions, ignore_index=True)
        if predictions
        else pd.DataFrame(columns=PREDICTION_COLUMNS)
    )
    prediction_frame = prediction_frame[PREDICTION_COLUMNS]
    if checkpoint is not None:
        _atomic_json(checkpoint / "candidates.json", records)
        _atomic_csv(checkpoint / "candidate_statuses.csv", csv_candidates(records))
        _atomic_json(checkpoint / "rankings.json", rankings)
        _atomic_csv(checkpoint / "predictions.csv", prediction_frame)
        temporary = checkpoint / "models.joblib.tmp"
        joblib.dump(bundle, temporary, compress=3)
        temporary.replace(checkpoint / "models.joblib")
        filenames = [
            "candidates.json",
            "candidate_statuses.csv",
            "rankings.json",
            "predictions.csv",
            "models.joblib",
        ]
        _atomic_json(
            checkpoint / "manifest.json",
            {
                "identity": identity,
                "status": "complete",
                "elapsed_seconds": time.monotonic() - started,
                "output_hashes": {
                    name: selection_sha256(checkpoint / name) for name in filenames
                },
            },
        )
    return {
        "status": "completed",
        "checkpoint_dir": str(checkpoint) if checkpoint else None,
        "candidates": records,
        "predictions": prediction_frame,
        "rankings": rankings,
        "elapsed_seconds": time.monotonic() - started,
    }


def selection_aggregate_checkpoints(output_dir, config):
    output = Path(output_dir)
    config = selection_normalize_config(config)
    records, predictions, index, complete = [], [], [], []
    for path in sorted((output / "checkpoints").glob("*/outer_*/manifest.json")):
        manifest = json.loads(path.read_text())
        if manifest["status"] != "complete":
            continue
        identity = manifest["identity"]
        if (
            identity["config_hash"] != stable_hash(config)
            or identity["engine_sha256"] != selection_sha256(Path(__file__))
            or identity["utility_engine_sha256"] != selection_sha256(Path(__file__))
        ):
            raise ValueError("Cannot aggregate a different configuration or engine")
        loaded = read_checkpoint(path.parent, identity)
        records.extend(loaded["candidates"])
        predictions.append(loaded["predictions"])
        complete.append(
            {"modality": identity["modality"], "outer_split": identity["outer_split"]}
        )
        index.append(
            {
                **complete[-1],
                "rankings_path": (path.parent / "rankings.json")
                .relative_to(output)
                .as_posix(),
                "sha256": manifest["output_hashes"]["rankings.json"],
            }
        )
    if not complete:
        raise ValueError("No completed checkpoints")
    status = csv_candidates(records)
    combined = pd.concat(predictions, ignore_index=True)
    if status.duplicated(["modality", "candidate_id", "outer_split"]).any():
        raise ValueError("Duplicate fixed-k candidate/checkpoint records")
    if combined.duplicated(
        ["modality", "candidate_id", "outer_split", "patient_id"]
    ).any():
        raise ValueError("Duplicate fixed-k held-out predictions")
    _atomic_csv(output / "predictions.csv", combined)
    _atomic_csv(output / "candidate_statuses.csv", status)
    _atomic_json(output / "candidates.json", records)
    _atomic_json(output / "ranking_index.json", index)
    summary = {
        "engine_version": SELECTION_ENGINE_VERSION,
        "config_hash": stable_hash(config),
        "completed_checkpoints": complete,
        "candidate_fold_records": len(records),
        "successful_candidate_folds": int(status.status.eq("complete").sum()),
        "unavailable_candidate_folds": int(status.status.eq("unavailable").sum()),
        "prediction_rows": len(combined),
    }
    _atomic_json(output / "aggregation_manifest.json", summary)
    return summary


def selection_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modality")
    parser.add_argument("--outer-split", type=int)
    parser.add_argument("--max-outer-splits", type=int)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--skip-aggregate", action="store_true")
    args = parser.parse_args(argv)
    config = selection_normalize_config(json.loads(args.config.read_text()))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    resolved = output / "resolved_config.json"
    if resolved.exists() and stable_hash(
        json.loads(resolved.read_text())
    ) != stable_hash(config):
        raise ValueError("Output directory belongs to a different configuration")
    _atomic_json(resolved, config)
    if args.aggregate_only:
        print(json.dumps(selection_aggregate_checkpoints(output, config)), flush=True)
        return 0
    datasets = load_and_validate_data(config, args.data_dir)
    if any("outer_datasets" in dataset for dataset in datasets.values()):
        raise ValueError("Fixed-k analysis requires one fixed table per modality")
    first = next(iter(datasets.values()))
    splits = generate_outer_splits(
        first["y"], config, first["patient_ids"], args.data_dir
    )
    explicit = load_outer_split_spec(config, args.data_dir)
    split_records = [
        {
            "outer_split": i,
            "repeat": explicit[i].get("repeat", i // config["outer_folds"])
            if explicit
            else i // config["outer_folds"],
            "fold": explicit[i].get("fold", i % config["outer_folds"])
            if explicit
            else i % config["outer_folds"],
            "training_ids": first["patient_ids"][train].tolist(),
            "evaluation_ids": first["patient_ids"][test].tolist(),
        }
        for i, (train, test) in enumerate(splits)
    ]
    expected_path = args.data_dir / "expected_outer_splits.json"
    if expected_path.exists():
        expected = json.loads(expected_path.read_text())
        if len(expected) != len(split_records):
            raise ValueError(
                "Declared expected outer partitions have different coverage"
            )
        for current, original in zip(split_records, expected):
            for current_key, old_key in (
                ("training_ids", "train_ids"),
                ("evaluation_ids", "test_ids"),
            ):
                if current[current_key] != original.get(
                    old_key, original.get(current_key)
                ):
                    raise ValueError(
                        "Generated outer partition differs from locked expected assignment"
                    )
    _atomic_json(output / "outer_splits.json", split_records)
    modalities = [args.modality] if args.modality else list(datasets)
    if any(modality not in datasets for modality in modalities):
        raise ValueError("Unknown requested modality")
    split_ids = (
        [args.outer_split] if args.outer_split is not None else list(range(len(splits)))
    )
    if args.max_outer_splits is not None:
        if args.max_outer_splits < 1:
            raise ValueError("max-outer-splits must be positive")
        split_ids = split_ids[: args.max_outer_splits]
    if any(i < 0 or i >= len(splits) for i in split_ids):
        raise ValueError("outer-split outside the declared range")
    for modality in modalities:
        dataset = datasets[modality]
        for split in split_ids:
            print(
                json.dumps(
                    {"event": "start", "modality": modality, "outer_split": split}
                ),
                flush=True,
            )
            result = selection_run_outer_fold(
                dataset["X"],
                dataset["y"],
                dataset["patient_ids"],
                *splits[split],
                config,
                modality=modality,
                outer_split=split,
                output_dir=output,
                repeat=split_records[split]["repeat"],
                fold=split_records[split]["fold"],
            )
            print(
                json.dumps(
                    {
                        "event": result["status"],
                        "modality": modality,
                        "outer_split": split,
                        "elapsed_seconds": result.get("elapsed_seconds"),
                    }
                ),
                flush=True,
            )
    if not args.skip_aggregate:
        print(json.dumps(selection_aggregate_checkpoints(output, config)), flush=True)
    return 0


# Training orchestration and checkpoints

# Fixed


def training_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clearance_requirements(root: Path) -> dict:
    """Describe required hashes; this function does not grant clearance."""
    root = Path(root).resolve()
    protocol = json.loads((root / "protocol.json").read_text())
    inputs = set()
    for modality, filename in protocol["modalities"].items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", modality) or modality in {".", ".."}:
            raise ValueError("Unsafe modality name")
        if not isinstance(filename, str):
            raise ValueError("Fixed-k analysis requires fixed input tables")
        inputs.add((root / "data" / filename).resolve())
    if protocol.get("outer_splits_file"):
        inputs.add((root / "data" / protocol["outer_splits_file"]).resolve())
    expected = root / "data" / "expected_outer_splits.json"
    if expected.exists():
        inputs.add(expected.resolve())
    data_hashes = {}
    for path in sorted(inputs):
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                "All required model inputs must exist inside the revision directory"
            )
        data_hashes[path.relative_to(root).as_posix()] = training_sha256(path)
    code_paths = [
        "code/prediction_model.py",
    ]
    code_hashes = {path: training_sha256(root / path) for path in code_paths}
    return {
        "protocol_sha256": training_sha256(root / "protocol.json"),
        "data_sha256": data_hashes,
        "engine_sha256": code_hashes["code/prediction_model.py"],
        "utility_engine_sha256": code_hashes["code/prediction_model.py"],
        "code_sha256": code_hashes,
    }


def require_pre_model_clearance(root: Path) -> dict:
    root = Path(root).resolve()
    path = root / "audit" / "pre_model_clearance.json"
    if not path.is_file():
        raise RuntimeError(
            "Model fitting blocked: audit/pre_model_clearance.json is absent"
        )
    clearance = json.loads(path.read_text())
    status = clearance.get("status")
    exploratory = "authorized_exploratory_unresolved_provenance"
    if status not in {"cleared", exploratory, "prepared_publication_reproduction"}:
        raise RuntimeError("Model fitting blocked: clearance status is not authorized")
    if status == exploratory:
        authorization = clearance.get("user_authorization")
        if not isinstance(authorization, str) or not authorization.strip():
            raise RuntimeError(
                "Exploratory clearance requires explicit user_authorization"
            )
        scope = clearance.get("scope")
        if (
            not isinstance(scope, dict)
            or scope.get("retain_records") != 100
            or scope.get("encoders") != "existing"
        ):
            raise RuntimeError(
                "Exploratory clearance must specify retain_records=100 and encoders=existing"
            )
    requirements = clearance_requirements(root)
    for key in (
        "protocol_sha256",
        "engine_sha256",
        "utility_engine_sha256",
        "code_sha256",
    ):
        if clearance.get(key) != requirements[key]:
            raise RuntimeError(f"Model fitting blocked: stale or missing {key}")
    saved = clearance.get("data_sha256")
    if not isinstance(saved, dict):
        raise RuntimeError("Model fitting blocked: data_sha256 must be a mapping")
    for relative, digest in requirements["data_sha256"].items():
        if saved.get(relative) != digest:
            raise RuntimeError(
                f"Model fitting blocked: missing or stale data clearance for {relative}"
            )
    for relative, digest in saved.items():
        evidence = (root / relative).resolve()
        if (
            not evidence.is_relative_to(root)
            or not evidence.is_file()
            or training_sha256(evidence) != digest
        ):
            raise RuntimeError(
                "Model fitting blocked: declared clearance evidence changed or is absent"
            )
    used = {"status": status, "clearance_sha256": training_sha256(path), **requirements}
    if status == exploratory:
        used.update(
            user_authorization=clearance["user_authorization"],
            scope=clearance["scope"],
            provenance_resolved=False,
        )
    return used


def fixed_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--modality", action="append", help="Repeat to run a selected set of modalities"
    )
    parser.add_argument("--outer-split", type=int)
    parser.add_argument("--max-outer-splits", type=int)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.max_outer_splits is not None and args.max_outer_splits < 1:
        parser.error("--max-outer-splits must be positive")
    root = args.revision.resolve()
    clearance = require_pre_model_clearance(root)
    config = json.loads((root / "protocol.json").read_text())
    modalities = args.modality or list(config["modalities"])
    if len(set(modalities)) != len(modalities) or any(
        name not in config["modalities"] for name in modalities
    ):
        parser.error("Modalities must be declared and unique")
    logdir, audit = root / "logs", root / "audit"
    logdir.mkdir(exist_ok=True)
    audit.mkdir(exist_ok=True)
    (audit / "model_clearance_used.json").write_text(
        json.dumps(clearance, indent=2) + "\n"
    )
    environment = dict(os.environ)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        environment[name] = "1"
    command = [
        sys.executable,
        "-B",
        str(root / "code" / "prediction_model.py"),
        "_fit",
        "--config",
        str(root / "protocol.json"),
        "--data-dir",
        str(root / "data"),
        "--output-dir",
        str(root / "results"),
    ]
    restriction = []
    if args.outer_split is not None:
        restriction.extend(["--outer-split", str(args.outer_split)])
    if args.max_outer_splits is not None:
        restriction.extend(["--max-outer-splits", str(args.max_outer_splits)])

    def run(modality):
        start = time.monotonic()
        print(f"Starting {modality}", flush=True)
        with (logdir / f"model_{modality}.log").open("a") as stream:
            result = subprocess.run(
                [*command, "--skip-aggregate", "--modality", modality, *restriction],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        return {
            "modality": modality,
            "exit_code": result.returncode,
            "elapsed_seconds": time.monotonic() - start,
        }

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, name) for name in modalities]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
            (audit / "model_jobs.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(result["exit_code"] for result in results):
        raise RuntimeError(
            "A fixed-k job failed; inspect modality logs before resuming"
        )
    subprocess.run([*command, "--aggregate-only"], check=True, env=environment)
    return 0


# Controls


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def control_config(primary: dict) -> dict:
    if primary.get("missing_data_policy") != "fixed_completed_mice":
        raise ValueError("Original-MICE controls require fixed_completed_mice inputs")
    return core_normalize_config(
        {
            **primary,
            "paths": ["all_features"],
            "inner_folds": 5,
            "inner_repeats": 1,
            "protocol_version": "2026-10-20-original-mice-all-feature-controls-v1",
            "control_refit_provenance": "newly_refitted_completed_mice",
            "control_inner_design": "5_folds_1_repeat",
            "save_models": True,
        }
    )


def immutable_json(path: Path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(
                f"Control artifact already exists with different contents: {path.name}"
            )
    else:
        _atomic_json(path, value)


def worker(root: Path, modality: str) -> None:
    source = root / "all_feature_controls"
    output = source / "results"
    config = json.loads((source / "protocol.json").read_text())
    datasets = load_and_validate_data(config, root / "data")
    if modality not in datasets:
        raise ValueError("Unknown control modality")
    data = datasets[modality]
    splits = generate_outer_splits(
        data["y"], config, data["patient_ids"], root / "data"
    )
    explicit = load_outer_split_spec(config, root / "data")
    for index, (train, test) in enumerate(splits):
        print(
            json.dumps({"event": "start", "modality": modality, "outer_split": index}),
            flush=True,
        )
        result = core_run_outer_fold(
            data["X"],
            data["y"],
            data["patient_ids"],
            train,
            test,
            config,
            modality=modality,
            outer_split=index,
            output_dir=output,
            input_hash=data["input_hash"],
            repeat=explicit[index].get("repeat", index // config["outer_folds"])
            if explicit
            else None,
            fold=explicit[index].get("fold", index % config["outer_folds"])
            if explicit
            else None,
        )
        print(
            json.dumps(
                {
                    "event": result["status"],
                    "modality": modality,
                    "outer_split": index,
                    "elapsed_seconds": result.get("elapsed_seconds"),
                }
            ),
            flush=True,
        )


def verify_and_import(root: Path, config: dict) -> dict:
    source = root / "all_feature_controls"
    output = source / "results"
    datasets = load_and_validate_data(config, root / "data")
    first = next(iter(datasets.values()))
    splits = generate_outer_splits(
        first["y"], config, first["patient_ids"], root / "data"
    )
    procedures = {
        (modality, algorithm)
        for modality in datasets
        for algorithm in config["algorithms"]
    }
    predictions_path = output / "predictions.csv"
    selections_path = output / "selections.json"
    predictions = pd.read_csv(
        predictions_path, dtype={"patient_id": str}, float_precision="round_trip"
    )
    selections = json.loads(selections_path.read_text())
    expected_rows = len(procedures) * len(first["y"]) * config["outer_repeats"]
    if len(predictions) != expected_rows or len(selections) != len(procedures) * len(
        splits
    ):
        raise ValueError("Incomplete control coverage; cannot import partial controls")
    if set(predictions.path) != {"all_features"} or {
        row["path"] for row in selections
    } != {"all_features"}:
        raise ValueError("Control source contains non-all-feature procedures")
    if (
        set(
            map(
                tuple,
                predictions[["modality", "algorithm"]].drop_duplicates().to_numpy(),
            )
        )
        != procedures
    ):
        raise ValueError("Control procedure set differs")
    if predictions.duplicated(
        ["modality", "algorithm", "patient_id", "outer_split"]
    ).any():
        raise ValueError("Duplicate control predictions")
    if (
        not np.isfinite(predictions.probability_raw).all()
        or not predictions.probability_raw.between(0, 1).all()
    ):
        raise ValueError("Invalid control probabilities")
    for (modality, algorithm, split), group in predictions.groupby(
        ["modality", "algorithm", "outer_split"]
    ):
        expected_ids = first["patient_ids"][splits[int(split)][1]]
        if set(group.patient_id) != set(expected_ids):
            raise ValueError("Control held-out patient assignment differs")
        labels = dict(zip(first["patient_ids"], first["y"]))
        if not np.array_equal(
            group.y.to_numpy(), group.patient_id.map(labels).to_numpy()
        ):
            raise ValueError("Control endpoint differs")
    for record in selections:
        metadata = record["preprocessing"]
        if (
            metadata.get("missing_data_policy") != "fixed_completed_mice"
            or metadata.get("imputation_fitted") is not False
        ):
            raise ValueError("A control fitted an imputer")
        if (
            metadata.get("derived_training_imputation_counts") != {}
            or metadata["missing_training_values"] != 0
        ):
            raise ValueError("A control replaced completed values")
    for modality in datasets:
        for index in range(len(splits)):
            checkpoint = output / "checkpoints" / modality / f"outer_{index:03d}"
            manifest = json.loads((checkpoint / "manifest.json").read_text())
            train, test = splits[index]
            data = datasets[modality]
            expected = _checkpoint_identity(
                data["X"],
                data["y"],
                data["patient_ids"],
                train,
                test,
                config,
                modality,
                index,
                data["input_hash"],
                index // config["outer_folds"],
                index % config["outer_folds"],
            )
            _read_checkpoint(checkpoint, expected)
            for algorithm, diagnostics in json.loads(
                (checkpoint / "inner_preprocessing.json").read_text()
            ).items():
                if len(diagnostics) != config["inner_folds"] * config["inner_repeats"]:
                    raise ValueError("Control inner preprocessing coverage differs")
                for fit in diagnostics:
                    if (
                        fit.get("imputation_fitted") is not False
                        or fit.get("missing_data_policy") != "fixed_completed_mice"
                    ):
                        raise ValueError(
                            "Control inner preprocessing fitted an imputer"
                        )
    destination = root / "results"
    destination.mkdir(exist_ok=True)
    target_predictions = destination / "all_feature_control_predictions.csv"
    target_selections = destination / "all_feature_control_selections.json"
    # There are only all-feature results in this new source: copying byte-for-byte
    # makes the publication import reproducible without importing any earlier run.
    shutil.copyfile(predictions_path, target_predictions)
    shutil.copyfile(selections_path, target_selections)
    if sha(predictions_path) != sha(target_predictions) or sha(selections_path) != sha(
        target_selections
    ):
        raise RuntimeError("Control import bytes differ")
    manifest = {
        "status": "verified_exact_import",
        "provenance_kind": "newly_refitted_completed_mice",
        "source_revision": str(source),
        "source_predictions": str(predictions_path),
        "source_predictions_sha256": sha(predictions_path),
        "source_selections": str(selections_path),
        "source_selections_sha256": sha(selections_path),
        "imported_predictions": str(target_predictions),
        "imported_predictions_sha256": sha(target_predictions),
        "imported_selections": str(target_selections),
        "imported_selections_sha256": sha(target_selections),
        "source_protocol": str(source / "protocol.json"),
        "source_protocol_sha256": sha(source / "protocol.json"),
        "primary_protocol": str(root / "protocol.json"),
        "primary_protocol_sha256": sha(root / "protocol.json"),
        "input_hashes": {name: data["input_hash"] for name, data in datasets.items()},
        "missing_data_policy": "fixed_completed_mice",
        "inner_design": "5_folds_1_repeat",
        "outer_design": "5_folds_5_repeats",
        "procedures": len(procedures),
        "outer_fits": len(selections),
        "prediction_rows": len(predictions),
        "all_csv_cell_tokens_identical": True,
        "selection_objects_identical": True,
        "model_artifacts_retained_in_source_revision": True,
        "source_engine": str(Path(__file__)),
        "source_engine_sha256": sha(__file__),
        "runner_sha256": sha(__file__),
    }
    _atomic_json(destination / "all_feature_control_manifest.json", manifest)
    return manifest


def controls_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--worker-modality", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.revision.resolve()
    if args.worker_modality:
        worker(root, args.worker_modality)
        return 0
    if args.workers < 1:
        parser.error("--workers must be positive")
    clearance = require_pre_model_clearance(root)
    primary = json.loads((root / "protocol.json").read_text())
    config = control_config(primary)
    source = root / "all_feature_controls"
    if (root / primary["control_reference_revision"]).resolve() != source:
        raise ValueError(
            "Primary control_reference_revision must identify this revision's all_feature_controls directory"
        )
    output = source / "results"
    output.mkdir(parents=True, exist_ok=True)
    immutable_json(source / "protocol.json", config)
    immutable_json(output / "resolved_config.json", config)
    immutable_json(source / "primary_clearance_used.json", clearance)
    datasets = load_and_validate_data(config, root / "data")
    first = next(iter(datasets.values()))
    splits = generate_outer_splits(
        first["y"], config, first["patient_ids"], root / "data"
    )
    split_records = [
        {
            "outer_split": i,
            "repeat": i // config["outer_folds"],
            "fold": i % config["outer_folds"],
            "training_ids": first["patient_ids"][train].tolist(),
            "evaluation_ids": first["patient_ids"][test].tolist(),
        }
        for i, (train, test) in enumerate(splits)
    ]
    immutable_json(output / "outer_splits.json", split_records)
    if not args.aggregate_only:
        environment = dict(os.environ)
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ):
            environment[name] = "1"
        logdir = source / "logs"
        logdir.mkdir(exist_ok=True)

        def run(modality):
            start = time.monotonic()
            with (logdir / f"{modality}.log").open("a") as stream:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "_controls",
                        "--revision",
                        str(root),
                        "--worker-modality",
                        modality,
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=environment,
                )
            return dict(
                modality=modality,
                exit_code=process.returncode,
                elapsed_seconds=time.monotonic() - start,
            )

        jobs = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run, modality) for modality in config["modalities"]]
            for future in as_completed(futures):
                result = future.result()
                jobs.append(result)
                print(json.dumps(result), flush=True)
                _atomic_json(source / "model_jobs.json", jobs)
        if any(result["exit_code"] for result in jobs):
            raise RuntimeError(
                "An all-feature control job failed; inspect control logs"
            )
    core_aggregate_checkpoints(output, config)
    manifest = verify_and_import(root, config)
    print(
        json.dumps(
            {
                "event": "all_feature_controls_refitted_and_imported",
                "prediction_rows": manifest["prediction_rows"],
                "outer_fits": manifest["outer_fits"],
            }
        ),
        flush=True,
    )
    return 0


def training_main(argv=None):
    """Run one processing step; use STEP --help for its inputs and options."""
    import sys

    parser = argparse.ArgumentParser(
        description="Fit fixed-feature-count models and all-feature reference models."
    )
    parser.add_argument("step", choices=["all", "fixed", "controls"])
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="Arguments for the selected step"
    )
    args = parser.parse_args(argv)
    if args.step == "all":
        options = argparse.ArgumentParser(description="Fit the full study model set.")
        options.add_argument("--revision", type=Path, required=True)
        options.add_argument("--workers", type=int, default=4)
        settings = options.parse_args(args.options)
        if settings.workers < 1:
            options.error("--workers must be positive")
        shared = [
            "--revision",
            str(settings.revision),
            "--workers",
            str(settings.workers),
        ]
        fixed_main(shared)
        return controls_main(shared)
    actions = {"fixed": fixed_main, "controls": controls_main}
    previous = sys.argv
    try:
        sys.argv = [previous[0] + " " + args.step, *args.options]
        return actions[args.step]()
    finally:
        sys.argv = previous


# Input preparation and verification

# Validation


def verify_portable_inputs(root, config, datasets):
    root = Path(root).resolve()
    evidence = json.loads((root / "audit/original_mice_inputs.json").read_text())
    hashes = {}

    def checked_path(relative, expected=None):
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                "Portable provenance must reference existing run-local files"
            )
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is not None and actual != expected:
            raise ValueError("Portable input hash changed: " + relative)
        hashes[str(path)] = actual
        return path

    def read_csv(path):
        return pd.read_csv(
            path, dtype={"patient_id": str}, float_precision="round_trip"
        ).set_index("patient_id")

    checked_path("audit/original_mice_inputs.json")
    original = read_csv(checked_path("source/original_clinical.csv"))
    missing = original.PSA_Total.isna()
    if (
        len(original) != 100
        or not original.index.is_unique
        or int(original.y.sum()) != 15
    ):
        raise ValueError("Portable clinical cohort differs from the study")
    if (
        missing.sum() != 7
        or not original.PSA_Density.isna().equals(missing)
        or original.loc[missing, "y"].sum() != 0
    ):
        raise ValueError("Portable original missingness differs")
    if set(original.index[missing]) != set(evidence["missing_ids"]):
        raise ValueError("Portable missing-ID manifest differs")
    completions = {}
    for record in evidence["original_completed_datasets"]:
        index = record["imputation"]
        if index in completions or index not in range(1, 6):
            raise ValueError("Portable completion identity is invalid or duplicated")
        completed = read_csv(
            checked_path(record["prepared"], record["prepared_sha256"])
        )
        if not completed.index.equals(original.index) or not completed.columns.equals(
            original.columns
        ):
            raise ValueError("Portable completed patient/feature order changed")
        observed = original.notna().to_numpy()
        if not np.isfinite(completed.to_numpy(float)).all() or not np.array_equal(
            completed.to_numpy()[observed], original.to_numpy()[observed]
        ):
            raise ValueError(
                "Portable completion changed observed values or remains incomplete"
            )
        raw_path = checked_path(record["copied"], record["copied_sha256"])
        if raw_path.suffix == ".csv":
            raw = pd.read_csv(
                raw_path, dtype={"patient_id": str}, float_precision="round_trip"
            )
        else:
            book = pd.ExcelFile(raw_path)
            sheet = (
                f"Imputation_{index}"
                if f"Imputation_{index}" in book.sheet_names
                else "Folds"
            )
            raw = pd.read_excel(book, sheet_name=sheet)
        if "patient_id" not in raw:
            ids = pd.to_numeric(raw.Study_ID, errors="coerce")
            if not np.equal(ids.dropna(), ids.dropna().astype(int)).all():
                raise ValueError("Completion Study_ID is not integer")
            raw = raw.loc[ids.notna()].copy()
            raw["patient_id"] = (
                ids.dropna().astype(int).map(lambda value: f"case{value:03d}")
            )
        raw = raw.set_index("patient_id")
        if not raw.index.is_unique or set(raw.index) != set(original.index):
            raise ValueError("Original completion patient IDs differ")
        for name in ("PSA_Total", "PSA_Density"):
            if not np.array_equal(
                completed.loc[missing, name],
                raw.loc[original.index[missing], name].to_numpy(float),
            ):
                raise ValueError("Prepared completion differs from the supplied source")
        if not np.allclose(
            completed.loc[missing, "PSA_Density"],
            completed.loc[missing, "PSA_Total"]
            / completed.loc[missing, "Prostate_Volume"],
            rtol=0,
            atol=1e-15,
        ):
            raise ValueError(
                "Portable completed PSA density differs from the declared derivation"
            )
        completions[index] = completed
    if set(completions) != set(range(1, 6)) or config.get("primary_imputation") != 1:
        raise ValueError(
            "Portable run requires five completions and primary completion 1"
        )
    files = evidence["files"]
    expected_names = set(config["modalities"].values())
    if (
        len(files) != len(expected_names)
        or {r["name"] for r in files} != expected_names
    ):
        raise ValueError("Portable modality source coverage differs")
    for record in files:
        old = read_csv(checked_path(record["baseline"], record["previous_sha256"]))
        new = read_csv(checked_path("data/" + record["name"], record["sha256"]))
        if not old.index.equals(original.index):
            raise ValueError("Portable baseline patient order differs")
        expected = old.copy()
        changes = 0
        for name in ("PSA_Total", "PSA_Density"):
            if name in expected:
                affected = expected[name].isna()
                if not affected.equals(missing):
                    raise ValueError("Modality clinical missingness differs")
                expected.loc[affected, name] = completions[1].loc[affected, name]
                changes += int(affected.sum())
        pd.testing.assert_frame_equal(new, expected, check_exact=True)
        if (
            changes != record["changed_cells"]
            or not np.isfinite(new.to_numpy(float)).all()
        ):
            raise ValueError(
                "Portable completion change count or finite-value requirement differs"
            )
        if record["name"] == config["modalities"]["Clinical_Only"]:
            pd.testing.assert_frame_equal(old, original, check_exact=True)
        if not np.array_equal(new.y, original.y):
            raise ValueError("Portable modality endpoint changed")
    if not config["original_mice"]["completed_data_before_cv"] or config[
        "original_mice"
    ]["imputation_features"] != ["Age", "Prostate_Volume", "csPCa"]:
        raise ValueError("Historical outcome-informed imputation policy changed")
    return dict(
        preparation_mode="portable_publication_inputs",
        input_file_sha256=hashes,
        supplied_completed_datasets_verified=5,
        observed_values_and_all_deep_features_preserved=True,
        changed_clinical_cells_per_table=14,
        missing_data_policy="fixed_completed_mice",
        pre_cv_outcome_informed_imputation=True,
        upstream_source_independence_verified=False,
        provenance_scope="Checks supplied tables/completions; original imaging provenance and original MICE generation are not independently verified",
    )


# Preparation


PACKAGE = Path(__file__).resolve().parent
STATISTICS = PACKAGE.parent / "statistical_analysis"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def completion_frame(path, index):
    """Read a historical per-completion export or the supplied R script's workbook."""
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(
            path, dtype={"patient_id": str}, float_precision="round_trip"
        )
    else:
        book = pd.ExcelFile(path)
        sheet = (
            f"Imputation_{index}"
            if f"Imputation_{index}" in book.sheet_names
            else "Folds"
        )
        frame = pd.read_excel(book, sheet_name=sheet)
    if "patient_id" not in frame:
        if "Study_ID" not in frame:
            raise ValueError(f"{path.name}: expected patient_id or Study_ID")
        ids = pd.to_numeric(frame.Study_ID, errors="coerce")
        frame = frame.loc[ids.notna()].copy()
        ids = ids.loc[ids.notna()]
        if not np.equal(ids, ids.astype(int)).all():
            raise ValueError("Study_ID must contain integer identifiers")
        frame["patient_id"] = ids.astype(int).map(lambda value: f"case{value:03d}")
    if frame.patient_id.isna().any() or frame.patient_id.duplicated().any():
        raise ValueError("Completion identifiers must be present and unique")
    return frame.set_index("patient_id")


def fill_table(source, target, completion, features):
    """Preserve original CSV tokens except declared missing PSA/PSA-density cells."""
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames, rows = reader.fieldnames, list(reader)
    changed = 0
    for row in rows:
        for feature in features:
            if feature in row and row[feature].strip().lower() in {"", "nan", "na"}:
                row[feature] = repr(float(completion.loc[row["patient_id"], feature]))
                changed += 1
    if changed:
        with target.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        shutil.copy2(source, target)
    return changed


def prepare(args):
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    original_path = args.input_dir / config["modalities"]["Clinical_Only"]
    original = pd.read_csv(
        original_path, dtype={"patient_id": str}, float_precision="round_trip"
    )
    names = config["clinical_features"]
    if set(original.columns) != {"patient_id", "y", *names}:
        raise ValueError(
            "Clinical_Only.csv must contain patient_id, y and the six protocol clinical features"
        )
    if original.patient_id.isna().any() or original.patient_id.duplicated().any():
        raise ValueError("Original clinical identifiers must be present and unique")
    if (
        len(original) != 100
        or not original.y.isin([0, 1]).all()
        or original.y.sum() != 15
    ):
        raise ValueError(
            "This study protocol requires 100 records and 15 Gleason >=7 outcomes"
        )
    missing = original.PSA_Total.isna()
    if (
        missing.sum() != 7
        or original.loc[missing, "y"].sum() != 0
        or not original.PSA_Density.isna().equals(missing)
    ):
        raise ValueError(
            "Expected seven PSA/PSA-density missing pairs, all in negative cases"
        )
    if not np.isfinite(
        original.drop(columns=["patient_id", "PSA_Total", "PSA_Density"]).to_numpy(
            float
        )
    ).all():
        raise ValueError("Unexpected missing or nonfinite observed clinical values")
    completed, sources = {}, {}
    clinical = original.set_index("patient_id")
    for index in range(1, 6):
        source = args.completions_workbook
        if source is None:
            alternatives = [
                args.completions_dir / f"clinical_imputation_{index}.csv",
                args.completions_dir / f"Dataset_imputed_{index}.xlsx",
            ]
            source = next((p for p in alternatives if p.is_file()), None)
            if source is None:
                raise FileNotFoundError(
                    f"Missing completion {index}: expected one of {alternatives}"
                )
        frame = completion_frame(source, index)
        if set(frame.index) != set(clinical.index):
            raise ValueError(f"Completion {index} patient coverage differs")
        frame = frame.loc[clinical.index]
        result = clinical.copy()
        for feature in names:
            observed = clinical[feature].notna()
            if feature in frame and not np.allclose(
                clinical.loc[observed, feature],
                frame.loc[observed, feature],
                rtol=1e-10,
                atol=1e-10,
            ):
                raise ValueError(f"Completion {index} changes observed {feature}")
            if feature in {"PSA_Total", "PSA_Density"}:
                result.loc[~observed, feature] = frame.loc[~observed, feature]
        if "y" in frame and not np.array_equal(frame.y, clinical.y):
            raise ValueError("Completion y differs from the present Gleason endpoint")
        if not np.isfinite(result.to_numpy(float)).all():
            raise ValueError("Completion is incomplete or nonfinite")
        affected = original.loc[missing, "patient_id"]
        if not np.allclose(
            result.loc[affected, "PSA_Density"],
            result.loc[affected, "PSA_Total"] / result.loc[affected, "Prostate_Volume"],
            rtol=0,
            atol=1e-15,
        ):
            raise ValueError(
                "Completed PSA density must equal PSA divided by prostate volume"
            )
        completed[index], sources[index] = result, source

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=output.name + "-preparing-", dir=output.parent)
    )
    try:
        for folder in (
            "data",
            "source",
            "source/pre_imputation",
            "audit",
            "results",
            "logs",
        ):
            (temporary / folder).mkdir(parents=True, exist_ok=True)
        code_destination = temporary / "code"
        code_destination.mkdir()
        for stage in (PACKAGE, STATISTICS):
            for source in sorted(stage.glob("*.py")):
                if source.name == "__init__.py":
                    continue
                target = code_destination / source.name
                if target.exists():
                    raise ValueError(f"Duplicate pipeline module: {source.name}")
                shutil.copy2(source, target)
        shutil.copy2(original_path, temporary / "source/original_clinical.csv")
        records = []
        for modality, filename in config["modalities"].items():
            if Path(filename).name != filename:
                raise ValueError(
                    "Protocol modality filenames must be plain CSV filenames"
                )
            source = args.input_dir / filename
            before = pd.read_csv(
                source, dtype={"patient_id": str}, float_precision="round_trip"
            )
            if not before.patient_id.equals(original.patient_id) or not before.y.equals(
                original.y
            ):
                raise ValueError(
                    f"{modality}: patient order or outcome differs from the clinical table"
                )
            supplied = [name for name in names if name in before]
            if supplied:
                pd.testing.assert_frame_equal(
                    before[supplied], original[supplied], check_exact=True
                )
            baseline = temporary / "source/pre_imputation" / filename
            shutil.copy2(source, baseline)
            target = temporary / "data" / filename
            changes = fill_table(
                source, target, completed[1], ("PSA_Total", "PSA_Density")
            )
            result = pd.read_csv(target, float_precision="round_trip")
            if not np.isfinite(result.drop(columns="patient_id").to_numpy(float)).all():
                raise ValueError(f"{modality}: uncompleted or nonnumeric predictors")
            records.append(
                dict(
                    name=filename,
                    baseline=baseline.relative_to(temporary).as_posix(),
                    previous_sha256=digest(baseline),
                    sha256=digest(target),
                    changed_cells=changes,
                )
            )
        completion_records = []
        for index in range(1, 6):
            source = sources[index]
            raw = (
                temporary
                / "source"
                / f"completion_{index}_original{source.suffix.lower()}"
            )
            shutil.copy2(source, raw)
            target = temporary / "source" / f"clinical_imputation_{index}.csv"
            fill_table(
                original_path, target, completed[index], ("PSA_Total", "PSA_Density")
            )
            completion_records.append(
                dict(
                    imputation=index,
                    copied=raw.relative_to(temporary).as_posix(),
                    copied_sha256=digest(raw),
                    prepared=target.relative_to(temporary).as_posix(),
                    prepared_sha256=digest(target),
                )
            )
        # Fix the analysis partitions from ordered IDs and the preserved seed.
        splits = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
        ids = original.patient_id.to_numpy()
        expected = [
            dict(
                outer_split=i,
                train_ids=ids[train].tolist(),
                test_ids=ids[test].tolist(),
            )
            for i, (train, test) in enumerate(
                splits.split(np.zeros(len(original)), original.y)
            )
        ]
        if args.splits_file:
            supplied = json.loads(args.splits_file.read_text())
            if isinstance(supplied, dict):
                supplied = supplied.get("splits", supplied)
            if [(r["train_ids"], r["test_ids"]) for r in supplied] != [
                (r["train_ids"], r["test_ids"]) for r in expected
            ]:
                raise ValueError(
                    "Supplied original splits differ from ordered seeded reconstruction"
                )
        write_json(temporary / "data/expected_outer_splits.json", expected)
        if args.original_workbook:
            shutil.copy2(
                args.original_workbook, temporary / "source/Dataset Original.xlsx"
            )
            workbook = pd.read_excel(args.original_workbook, sheet_name="Folds")
            workbook.columns = workbook.columns.str.strip()
            if not workbook.columns.is_unique:
                raise ValueError(
                    "Original workbook column names collide after trimming whitespace"
                )
            numeric = pd.to_numeric(workbook.Study_ID, errors="coerce")
            workbook = workbook.loc[numeric.notna()].copy()
            if not np.equal(numeric.dropna(), numeric.dropna().astype(int)).all():
                raise ValueError("Original workbook Study_ID must contain integers")
            workbook["patient_id"] = (
                numeric.dropna().astype(int).map(lambda value: f"case{value:03d}")
            )
            if workbook.patient_id.duplicated().any():
                raise ValueError("Original workbook has duplicate patient identifiers")
            workbook = workbook.set_index("patient_id").loc[ids]
            gleason = workbook[
                ["Gleason_Score_Primary", "Gleason_Score_Secondary"]
            ].apply(pd.to_numeric)
            if not np.isfinite(gleason.to_numpy()).all():
                raise ValueError("Original Gleason scores must be complete and finite")
            endpoint = (gleason.sum(axis=1) >= 7).astype(int)
            if not np.array_equal(endpoint, original.y):
                raise ValueError(
                    "Analysis y differs from the source Gleason >=7 endpoint"
                )
            original[["patient_id", "y"]].assign(
                **{"PI-RADS": workbook["PI-RADS"].to_numpy()}
            ).to_csv(temporary / "data/pirads.csv", index=False)
        config["control_reference_revision"] = "all_feature_controls"
        write_json(temporary / "protocol.json", config)
        for name in ("publication_status.json", "verified_method_references.json"):
            shutil.copy2(STATISTICS / "config" / name, temporary / "audit" / name)
        write_json(
            temporary / "audit/original_mice_inputs.json",
            dict(
                preparation_mode="portable_publication_inputs",
                status="verified_supplied_completed_inputs",
                primary_imputation=1,
                previous_revision="source/pre_imputation",
                missing_ids=ids[missing].tolist(),
                files=records,
                original_completed_datasets=completion_records,
                upstream_source_independence_verified=False,
                provenance_scope="Supplied tables and completions verified locally; original upstream extraction and historical imputation provenance are not independently established",
                generated_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )
        write_json(
            temporary / "audit/pre_model_clearance.json",
            dict(
                status="prepared_publication_reproduction",
                provenance_resolved=False,
                **clearance_requirements(temporary),
            ),
        )
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return output


def preparation_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Seven aligned pre-imputation modality CSVs",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--completions-dir",
        type=Path,
        help="clinical_imputation_N.csv or Dataset_imputed_N.xlsx, N=1..5",
    )
    group.add_argument(
        "--completions-workbook",
        type=Path,
        help="Workbook containing Imputation_1 through Imputation_5",
    )
    parser.add_argument(
        "--original-workbook",
        type=Path,
        help="Required for full PI-RADS/report verification; original Folds sheet",
    )
    parser.add_argument(
        "--splits-file",
        type=Path,
        help="Optional original expected_outer_splits.json to verify",
    )
    parser.add_argument("--config", type=Path, default=PACKAGE / "config/protocol.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New run directory; existing paths are rejected",
    )
    result = prepare(parser.parse_args())
    print(
        json.dumps(
            {
                "status": "prepared",
                "revision": str(result),
                "original_sources_changed": False,
            }
        )
    )


# Original MICE calculation

MICE_R_CODE = r"""
# Original MICE procedure with portable command-line input/output paths.
# Invoked by prediction_model.py impute; workbook paths arrive through Rscript stdin mode.
# Output has five Imputation_N sheets; the Python initializer accepts these.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Expected INPUT.xlsx and OUTPUT.xlsx arguments")
if (file.exists(args[2])) stop("Output exists; choose a new file")
# Load libraries
library(readxl)
library(mice)
library(openxlsx)
# 1) Load data
df <- read_excel(args[1])
names(df) <- make.names(trimws(names(df)), unique = TRUE)
# 2) Keep Study_ID separately (not used for imputation)
study_id <- df$Study_ID
# 3) Select ONLY variables for PSA imputation
df_sub <- df[, c(
"Age",
"Prostate_Volume",
"PSA_Total",
"csPCa"
)]
# 4) Types
df_sub$csPCa <- as.factor(df_sub$csPCa)
# 5) Check missingness
colSums(is.na(df_sub))
# 6) Initialize MICE
ini <- mice(df_sub, maxit = 0, printFlag = FALSE)
meth <- ini$method
pred <- ini$predictorMatrix
# 7) Configure:
# - Do NOT impute csPCa
# - USE the historical csPCa column as predictor (not the analysis endpoint)
meth["csPCa"] <- ""
pred[, "csPCa"] <- 1     # allow csPCa to help impute others
pred["csPCa", ] <- 0     # do not impute csPCa itself
diag(pred) <- 0          # no self-prediction
# 8) Methods (only for variables that may have missingness)
meth["Age"] <- "pmm"
meth["Prostate_Volume"] <- "pmm"
meth["PSA_Total"] <- "pmm"
# 9) Run MICE (5 imputations)
imp <- mice(
df_sub,
method = meth,
predictorMatrix = pred,
m = 5,
maxit = 20,
seed = 42
)
# 10) Create Excel workbook
wb <- createWorkbook()
# 11) Extract ALL 5 datasets, reattach Study_ID, compute PSAD, write sheets
for (i in 1:5) {
df_complete <- complete(imp, i)
# Reattach Study_ID
df_complete$Study_ID <- study_id
# Move Study_ID to first column
df_complete <- df_complete[, c("Study_ID", setdiff(names(df_complete), "Study_ID"))]
# Optional: compute PSA density AFTER imputation
df_complete$PSA_Density <- df_complete$PSA_Total / df_complete$Prostate_Volume
addWorksheet(wb, paste0("Imputation_", i))
writeData(wb, paste0("Imputation_", i), df_complete)
}
# 12) Save Excel file (with confirmation)
tryCatch({
saveWorkbook(wb, file = args[2], overwrite = FALSE)
print("Workbook saved successfully")
print(file.exists(args[2]))
}, error = function(e) {
stop(e$message)
})
"""


def imputation_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate the five original MICE completions using R."
    )
    parser.add_argument("--input-workbook", type=Path, required=True)
    parser.add_argument("--output-workbook", type=Path, required=True)
    args = parser.parse_args(argv)
    input_path = args.input_workbook.resolve()
    output_path = args.output_workbook.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    executable = shutil.which("Rscript")
    if executable is None:
        raise RuntimeError(
            "Install R with Rscript, readxl, mice and openxlsx to run imputation."
        )
    subprocess.run(
        [executable, "-", str(input_path), str(output_path)],
        input=MICE_R_CODE,
        text=True,
        check=True,
    )


def main(argv=None):
    """Run input preparation, both model sets, or the original imputation."""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    # Worker commands are used by the bounded-parallel training launcher.
    if argv and argv[0] == "_fit":
        return selection_main(argv[1:])
    if argv and argv[0] == "_controls":
        return controls_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "train", "impute"])
    parser.add_argument(
        "options",
        nargs=argparse.REMAINDER,
        help="Use STEP --help for inputs and options",
    )
    args = parser.parse_args(argv)
    if args.step == "train":
        return training_main(["all", *args.options])
    if args.step == "impute":
        return imputation_main(args.options)
    previous = sys.argv
    try:
        sys.argv = [previous[0] + " prepare", *args.options]
        return preparation_main()
    finally:
        sys.argv = previous
