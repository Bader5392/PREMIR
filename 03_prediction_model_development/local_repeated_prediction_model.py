"""Patient-stratified nested classifier development with fixed encoder features.

Commands: prepare, validate, train, summarize, verify, predict.
This extension uses five restricted outer repetitions, five folds per repetition and five inner folds.
Feature selection, scaling, hyperparameters and k are learned within classifier
training partitions. Clinical values are complete and no imputer is fitted.
Local feature coordinates may differ between outer encoders; each outer job uses
one internally consistent feature table for its training and test patients.
Historical encoder and segmentation provenance limitations remain explicit.
Previous runs must be archived before replacement. Checkpoints are hash-guarded.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
import time
import traceback
import warnings

# Parallelism is across outer jobs, never nested numerical libraries.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (auc, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost as xgb

ENGINE_VERSION = "premier_restricted_repeated_nested_complete_v1_unweighted_20261130"
MISSING_POLICIES = {"training_median", "training_pmm", "complete_case"}
CLINICAL = ["Age", "PSA_Total", "Prostate_Volume", "PSA_Density",
            "Weight_(Kg)", "Height_(cm)", "BMI"]
DEFAULT_CLINICAL = ["Age", "PSA_Total", "Prostate_Volume", "PSA_Density"]
CONTEXT = None
IMAGING = ["T2", "T2_DWI-ADC", "T2_DWI-ADC_DCE"]
MODALITIES = ["Clinical_Only", "T2", "T2_Clinical", "T2_DWI-ADC",
              "T2_DWI-ADC_Clinical", "T2_DWI-ADC_DCE", "T2_DWI-ADC_DCE_Clinical"]


def compact_grids():
    logistic = [{"C": strength, "l1_ratio": ratio}
                for strength in (0.01, 0.1, 1.0, 10.0) for ratio in (0.0, 0.5, 1.0)]
    xgboost = [{"max_depth": depth, "n_estimators": trees, "reg_lambda": regularization,
                "min_child_weight": child_weight, "learning_rate": 0.05,
                "reg_alpha": 0.0, "subsample": 1.0, "colsample_bytree": 1.0}
               for depth in (1, 2) for trees in (100, 300)
               for regularization in (1.0, 10.0) for child_weight in (1.0, 3.0)]
    return logistic, xgboost


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == value,
                "Refusing to replace an existing artifact; archive it first: " + str(path))
        return
    handle, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def atomic_csv(path, frame):
    atomic_bytes(path, frame.to_csv(index=False, float_format="%.17g").encode())


def contained(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root), "A configured path escapes the run: " + str(relative))
    return path


def dataset_key(specification):
    key = specification.get("dataset_id", specification["path"] + "__" + specification["modality"])
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", key) is not None, "Unsafe dataset ID")
    return key


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "xgboost": xgb.__version__,
            "joblib": joblib.__version__}


def read_inputs(path):
    """Reject duplicate CSV headers before pandas can rename them silently."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    require(bool(header) and len(header) == len(set(header)), "Empty or duplicate CSV column names: " + str(path))
    require(all(name.strip() for name in header), "CSV column names cannot be blank: " + str(path))
    return pd.read_csv(path, dtype={"patient_id": str}, float_precision="round_trip")


def checked_clinical(path, clinical_features=None):
    """Read complete selected predictors while preserving extra source columns."""
    clinical_features = list(clinical_features or DEFAULT_CLINICAL)
    require(len(clinical_features) == len(set(clinical_features))
            and set(clinical_features).issubset(CLINICAL), "Unsupported clinical predictor profile")
    require(set(DEFAULT_CLINICAL).issubset(clinical_features), "The four shared clinical predictors are required")
    frame = read_inputs(path)
    require({"patient_id", "y", *clinical_features}.issubset(frame.columns), "Selected clinical columns are missing")
    require(frame.patient_id.notna().all() and frame.patient_id.is_unique
            and frame.patient_id.str.strip().ne("").all(), "Patient identifiers must be present and unique")
    require(frame.y.isin([0, 1]).all() and set(frame.y) == {0, 1}, "Outcome y must contain both binary classes")
    frame = frame[["patient_id", "y"] + clinical_features].copy()
    for name in clinical_features:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    require(np.isfinite(frame[clinical_features].to_numpy(float)).all(),
            "Clinical predictors must be complete and finite; no imputation is permitted")
    require((frame[clinical_features] > 0).all().all(), "Selected clinical predictors must be positive")
    return frame


def outer_assignments(original, split_file=None, repeats=1):
    """Generate or validate patient-level stratified five-fold outer partitions."""
    require(isinstance(repeats, int) and repeats >= 1, "Outer repeats must be a positive integer")
    ids, y = original.patient_id.to_numpy(str), original.y.to_numpy(int)
    if split_file is None:
        require(np.bincount(y).min() >= 5, "Each outcome class needs at least five patients")
        partitions = (StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if repeats == 1 else
                      RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42))
        records = [{"outer_split": i, "repeat": i // 5, "fold": i % 5,
                    "train_ids": ids[train].tolist(), "test_ids": ids[test].tolist()}
                   for i, (train, test) in enumerate(partitions.split(ids, y))]
    else:
        records = json.loads(Path(split_file).read_text())
    require(isinstance(records, list) and len(records) == 5 * repeats, "Wrong number of outer partitions")
    all_ids = set(ids)
    endpoint = dict(zip(ids, y))
    for index, record in enumerate(records):
        require(int(record.get("outer_split", index)) == index, "Outer partition order differs from outer_split identifiers")
        train, test = record["train_ids"], record["test_ids"]
        require(len(train) == len(set(train)) and len(test) == len(set(test)), "Repeated ID within a partition")
        require(set(train).isdisjoint(test) and set(train) | set(test) == all_ids,
                "Each outer split must partition the original cohort")
        require(set(endpoint[i] for i in test) == {0, 1}, "An outer test fold lacks an outcome class")
        require(min(sum(endpoint[i] == label for i in train) for label in (0, 1)) >= 5,
                "An outer training set has fewer than five patients in an outcome class; inner CV is not feasible")
    for repeat in range(repeats):
        repeated_records = records[repeat*5:(repeat+1)*5]
        test_ids = [i for record in repeated_records for i in record["test_ids"]]
        require(len(test_ids) == len(ids) and set(test_ids) == all_ids,
                "Each patient must occur once in the five test folds of each repetition")
        for label in (0, 1):
            counts = [sum(endpoint[i] == label for i in record["test_ids"]) for record in repeated_records]
            require(max(counts) - min(counts) <= 1, "Provided outer partitions are not outcome-stratified")
    return records


def prepare_run(inputs, output, pirads=None, split_file=None, complete_case=False, pmm_draw=None,
                clinical_features=None, imaging_modalities=None, include_modalities=None,
                outer_feature_manifest=None, provenance_manifest=None, analysis_label=None):
    source, run = Path(inputs).resolve(), Path(output).resolve()
    require(not (run / "protocol.json").exists() and all(not (run / name).exists()
            or not any((run / name).iterdir()) for name in ["source", "data", "code", "checkpoints", "results"]),
            "Archive previous analysis state before preparing a replacement run")
    require(not (run / "audit/input_manifest.json").exists(), "An existing input manifest must be archived first")
    require(pmm_draw is None, "The revised complete-record protocol does not permit imputation")
    clinical_features = list(clinical_features or DEFAULT_CLINICAL)
    imaging_modalities = list(imaging_modalities or IMAGING)
    require(imaging_modalities and len(imaging_modalities) == len(set(imaging_modalities))
            and set(imaging_modalities).issubset(IMAGING), "Invalid imaging configurations")
    available_modalities = ["Clinical_Only"] + [name for m in imaging_modalities for name in [m, m + "_Clinical"]]
    modalities = list(include_modalities or available_modalities)
    require(modalities and len(modalities) == len(set(modalities))
            and set(modalities).issubset(available_modalities), "Invalid requested model input sets")
    clinical_source = source / "original_clinical.csv"
    require(clinical_source.is_file(), "Inputs must include original_clinical.csv")
    original = checked_clinical(clinical_source, clinical_features)
    clinical = original.copy()
    policy, scenario = "complete_case", "complete_case"
    splits = outer_assignments(original, split_file, repeats=5)
    outer_source = None
    outer_records = {}
    if outer_feature_manifest:
        outer_source = Path(outer_feature_manifest).resolve()
        outer_value = json.loads(outer_source.read_text())
        require(outer_value.get("schema_version") == 1 and isinstance(outer_value.get("folds"), list),
                "Unrecognized outer-feature manifest")
        outer_records = {int(record["outer_split"]): record for record in outer_value["folds"]}
        require(len(outer_records) == len(outer_value["folds"]) == len(splits)
                and set(outer_records) == set(range(len(splits))), "Outer features must cover each outer fold exactly once")
        for record in outer_records.values():
            require(set(record["features"]) == set(imaging_modalities), "Outer feature configurations differ")
    source_paths = {clinical_source.name: clinical_source}
    for modality in imaging_modalities:
        path = source / (modality + ".csv")
        if not path.is_file() and outer_records:
            path = (outer_source.parent / outer_records[0]["features"][modality]).resolve()
        require(path.is_file(), "Missing imaging feature CSV: " + modality)
        source_paths[modality + ".csv"] = path
    filenames = list(source_paths)
    for folder in ("source", "data", "audit", "code"):
        (run / folder).mkdir(parents=True, exist_ok=True)
    for name in filenames:
        shutil.copy2(source_paths[name], run / "source" / name)
        require(sha256(source_paths[name]) == sha256(run / "source" / name), "Source copy differs")
    if outer_source:
        shutil.copy2(outer_source, run / "source/outer_feature_manifest.json")
        require(sha256(outer_source) == sha256(run / "source/outer_feature_manifest.json"), "Outer manifest copy differs")
    if provenance_manifest:
        shutil.copy2(Path(provenance_manifest), run / "source/provenance.json")
        require(sha256(provenance_manifest) == sha256(run / "source/provenance.json"), "Provenance copy differs")
    atomic_json(run / "data/expected_outer_splits.json", splits)
    if pirads:
        comparison = read_inputs(pirads)
        if "pirads" in comparison.columns and "PI-RADS" not in comparison.columns:
            comparison = comparison.rename(columns={"pirads": "PI-RADS"})
        require({"patient_id", "PI-RADS"}.issubset(comparison.columns), "PI-RADS CSV needs patient_id,PI-RADS")
        require(comparison.patient_id.is_unique and set(comparison.patient_id) == set(original.patient_id),
                "PI-RADS must cover the original cohort exactly once")
        comparison = comparison.set_index("patient_id").loc[original.patient_id].reset_index()
        require(comparison["PI-RADS"].isin([1, 2, 3, 4, 5]).all(), "PI-RADS categories must be integers 1–5")
        if "y" in comparison:
            require(np.array_equal(comparison.y, original.y), "PI-RADS endpoint differs from clinical records")
        comparison["y"] = original.y.to_numpy()
        atomic_csv(run / "data/pirads.csv", comparison[["patient_id", "y", "PI-RADS"]])
    frames = {"Clinical_Only": clinical}
    for modality in imaging_modalities:
        frame = read_inputs(source_paths[modality + ".csv"])
        require(frame[["patient_id", "y"]].equals(original[["patient_id", "y"]]), "Patient alignment differs")
        require(list(frame.columns[:2]) == ["patient_id", "y"] and frame.shape[1] > 2
                and frame.columns.is_unique and not set(frame.columns[2:]).intersection(CLINICAL),
                "Imaging columns must be patient_id,y followed by distinct nonclinical feature names")
        require(np.isfinite(frame.iloc[:, 2:].to_numpy(float)).all(), "Invalid deep features")
        frame = frame.set_index("patient_id").loc[clinical.patient_id].reset_index()
        frames[modality] = frame
        combined = frame.copy()
        for name in clinical_features:
            combined[name] = clinical[name]
        frames[modality + "_Clinical"] = combined
    specifications = []
    for modality in modalities:
        frame = frames[modality]
        atomic_csv(run / "data" / (modality + ".csv"), frame)
        clinical_count = sum(name in clinical_features for name in frame.columns)
        deep_count = frame.shape[1] - 2 - clinical_count
        for path in ("A", "B"):
            specifications.append({"dataset_id": path + "__" + modality, "path": path,
                "modality": modality, "file": "data/" + modality + ".csv",
                "clinical_feature_count": clinical_count, "deep_feature_count": deep_count})
    outer_files, outer_identities = {}, {}
    for outer, record in sorted(outer_records.items()):
        outer_files[str(outer)] = {}
        outer_identities[str(outer)] = {key: value for key, value in record.items() if key != "features"}
        for modality in imaging_modalities:
            path = (outer_source.parent / record["features"][modality]).resolve()
            frame = read_inputs(path)
            require(frame[["patient_id", "y"]].equals(original[["patient_id", "y"]]), "Outer feature patient/outcome alignment differs")
            require(list(frame.columns) == list(frames[modality].columns)
                    and np.isfinite(frame.iloc[:, 2:].to_numpy(float)).all(), "Outer encoder feature coordinates or values differ")
            folder = "outer_features/outer_%03d" % outer
            source_copy = run / "source" / folder / (modality + ".csv")
            source_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, source_copy)
            require(sha256(path) == sha256(source_copy), "Outer source copy differs")
            for combined in [False, True]:
                name = modality + ("_Clinical" if combined else "")
                if name not in modalities:
                    continue
                output_frame = frame.copy()
                if combined:
                    for feature in clinical_features:
                        output_frame[feature] = clinical[feature]
                relative = "data/" + folder + "/" + name + ".csv"
                atomic_csv(run / relative, output_frame)
                outer_files[str(outer)][name] = relative
    logistic_grid, xgboost_grid = compact_grids()
    config = {"class_weighting": "none", "protocol_version": ENGINE_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": specifications, "algorithms": ["logistic", "xgboost"], "seed": 42,
        "outer_folds": 5, "outer_repeats": 5, "inner_folds": 5, "inner_repeats": 1,
        "outer_splits_file": "data/expected_outer_splits.json", "input_manifest_file": "audit/input_manifest.json",
        "clinical_features": clinical_features, "modalities": modalities,
        "imaging_modalities": imaging_modalities, "analysis_label": analysis_label or "complete_records",
        "outer_feature_files": outer_files, "outer_encoder_identity": outer_identities,
        "encoder_coordinates_vary_by_outer_split": bool(outer_files),
        "provenance_file": "source/provenance.json" if provenance_manifest else None,
        "clinical_source_extra_columns": [name for name in read_inputs(clinical_source).columns if name not in ["patient_id", "y"] + clinical_features],
        "logistic_grid": logistic_grid,
        "xgboost_grid": xgboost_grid, "logistic_max_iter": 100000,
        "logistic_tol": 1e-4, "classification_threshold": 0.5,
        "logistic_fixed": {"solver": "saga", "penalty": "elasticnet", "class_weight": None,
            "max_iter": 100000, "tol": 1e-4,
            "numerical_weight_rescaling": "none; nominal grid C is used directly"},
        "xgboost_fixed": {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
            "device": "cpu", "n_jobs": 1, "scale_pos_weight": 1.0,
            "learning_rate": 0.05, "reg_alpha": 0.0, "subsample": 1.0, "colsample_bytree": 1.0},
        "path_A": "All original inputs; classifier hyperparameters selected within five inner folds",
        "path_B": "Feature count and matching ranking/classifier settings selected within the same five inner folds",
        "k_values": {m: list(range(1, min(15, frames[m].shape[1] - 2) + 1)) for m in modalities},
        "candidate_ranking": "Absolute standardized logistic coefficients or mean absolute native TreeSHAP on inner-training patients",
        "ranking_and_classifier_settings": "Each candidate uses the same hyperparameters for its all-feature ranking model and reduced classifier",
        "ranking_refit": "Refit all-feature ranking model on complete outer training set using inner-selected settings, then select top k",
        "ranking_ties": "Descending importance then ascending feature name; retain partial zero ties; all-zero rankers are ineligible for Path B",
        "zero_ranking_policy": "Path A remains eligible if its classifier converges. Path B requires at least one positive ranking importance in every inner training fold; numerical zeros are not represented as informative rankings",
        "grid_profile": "Prespecified compact grids: 12 logistic and 16 XGBoost settings; same settings for both paths",
        "candidate_selection": "Highest mean inner-fold ROC AUC; exact ties favor smaller k, then stronger logistic regularization or simpler trees",
        "fixed_k_supplement": "Each k has hyperparameters selected using inner folds; all outer results retained without choosing an outer-AUC winner",
        "feature_filtering": "none", "pca": None, "unpenalized_logistic": False,
        "missing_data_policy": policy, "scenario": scenario,
        "pmm_draw": pmm_draw,
        "within_cv_imputation": {"performed": False, "outcome_used": False,
            "imputed_variable": None, "preserve_observed_values": True,
            "density": "Use the input density derived from observed PSA and prostate volume; no imputation"},
        "cohort_n": len(clinical), "cohort_events": int(clinical.y.sum()), "original_cohort_n": len(original),
        "preprocessing": ("Training-partition median PSA; fill missing PSA density only; preserve observed values" if policy == "training_median" else
            "Training-partition predictive mean matching for PSA using age and prostate volume only; fill missing PSA density only" if policy == "training_pmm" else
            "Complete-case observed clinical values; preserve PSA and PSA density exactly; no imputation")
            + "; logistic scaling fitted on each training partition; XGBoost uses raw feature values",
        "partition_policy": "Five encoder-compatible restricted stratified outer folds repeated five times; 55 retained cases stay in their compatible encoder fold; 45 new cases are reassigned; five inner folds per outer fit; identical splits across procedures",
        "cohort_standardization": False, "encoder_group_standardization": False,
        "encoder_scope": "Classifier validation conditional on audited fixed historical encoders and segmentation inputs; inner classifier tuning is conditional on the outer encoder. No nnU-Net retraining or newly invented training history.",
        "inner_partition_seed": "42 + 7919 + outer_split * 1009",
        "inner_estimator_seed": "42 + 7919 + outer_split * 1009 + inner_split * 101",
        "outer_estimator_seed": "42 + 200003 + outer_split * 1009",
        "reporting": "Arithmetic mean of individual outer-test metrics; paired Path B minus Path A effects; no patient-probability averaging",
        "uncertainty": "Approximate corrected-resampled t intervals accounting for overlapping folds; not independent validation datasets",
        "known_limitations": ["Classifier validation is conditional on supplied feature tables; upstream imaging preprocessing and encoder training require separate validation"],
        "software": versions()}
    atomic_json(run / "protocol.json", config)
    files = {str(path.relative_to(run)): sha256(path) for folder in ("data", "source")
             for path in sorted((run / folder).rglob("*")) if path.is_file()}
    atomic_json(run / "audit/input_manifest.json", {"protocol_sha256": sha256(run / "protocol.json"), "files": files,
                "source_directory": str(source), "source_hashes": {name: sha256(path) for name, path in source_paths.items()},
                "source_paths": {name: str(path) for name, path in source_paths.items()},
                "scenario": scenario,
                "observed_clinical_values_preserved": True})
    shutil.copy2(__file__, run / "code/prediction_model.py")
    return run


def load_context(run):
    root = Path(run).resolve()
    config = json.loads((root / "protocol.json").read_text())
    require(config.get("class_weighting") == "none" and config["logistic_fixed"]["class_weight"] is None and config["xgboost_fixed"]["scale_pos_weight"] == 1.0, "Unweighted protocol metadata changed")
    manifest_path = root / config["input_manifest_file"]
    manifest = json.loads(manifest_path.read_text())
    require(manifest["protocol_sha256"] == sha256(root / "protocol.json"), "Protocol changed")
    for relative, expected in manifest["files"].items():
        require(sha256(contained(root, relative)) == expected, "Input changed: " + relative)
    require(config["protocol_version"] == ENGINE_VERSION, "Incompatible engine; use the frozen code saved with that run")
    require(sha256(root / "code/prediction_model.py") == sha256(__file__), "Code changed after prepare; use the frozen run/code/prediction_model.py or prepare a new run")
    require((config["logistic_grid"], config["xgboost_grid"]) == compact_grids(), "Approved compact grids differ")
    require((config["outer_folds"], config["outer_repeats"], config["inner_folds"], config["inner_repeats"]) == (5, 5, 5, 1),
            "Expected five repetitions of five-fold outer CV and one pass of five-fold inner CV")
    clinical_features, modalities = config["clinical_features"], config["modalities"]
    require(set(DEFAULT_CLINICAL).issubset(clinical_features) and set(clinical_features).issubset(CLINICAL)
            and config["feature_filtering"] == "none" and config["pca"] is None,
            "Predictor policy changed")
    require(not config["cohort_standardization"] and not config["encoder_group_standardization"], "Global scaling is prohibited")
    policy = config["missing_data_policy"]
    require(policy == "complete_case", "The revised run permits no imputation")
    original = checked_clinical(root / "source/original_clinical.csv", clinical_features)
    expected_clinical = original
    cohort_n = len(expected_clinical)
    require(config["cohort_n"] == cohort_n and config["cohort_events"] == int(expected_clinical.y.sum()), "Scenario population differs")
    specs = config["datasets"]
    require({(s["path"], s["modality"]) for s in specs} == {(p, m) for p in ("A", "B") for m in modalities}, "Path coverage differs")
    datasets, reference = {}, None
    def validate_frame(frame, modality, paired, expected_columns=None):
        identity = frame[["patient_id", "y"]]
        require(identity.equals(expected_clinical[["patient_id", "y"]]), "Scenario patient membership or order differs")
        require(len(frame) == cohort_n and frame.patient_id.is_unique and frame.y.isin([0, 1]).all()
                and frame.y.sum() == config["cohort_events"], "Invalid cohort")
        has_clinical = paired[0]["clinical_feature_count"] > 0
        if has_clinical:
            require(np.array_equal(frame[clinical_features].to_numpy(float), expected_clinical[clinical_features].to_numpy(float)),
                    "Clinical values differ from the preserved observed records")
        X = frame.drop(columns=["patient_id", "y"]).astype(float)
        require(X.columns.is_unique and np.isfinite(X.to_numpy()).all(), "Inputs must be complete and finite")
        require(X.shape[1] == paired[0]["deep_feature_count"] + paired[0]["clinical_feature_count"], "Feature count differs")
        if expected_columns is not None:
            require(list(X.columns) == list(expected_columns), "Outer feature coordinates differ from the declared columns")
        return {"X": X, "y": frame.y.to_numpy(int), "ids": frame.patient_id.to_numpy(str)}
    for modality in modalities:
        paired = [s for s in specs if s["modality"] == modality]
        require(paired[0]["file"] == paired[1]["file"], "Paths must start from identical raw features")
        relative = paired[0]["file"]
        require(relative in manifest["files"], "Unprotected input")
        frame = pd.read_csv(contained(root, relative), dtype={"patient_id": str}, float_precision="round_trip")
        identity = frame[["patient_id", "y"]]
        if reference is None:
            reference = identity
        require(identity.equals(reference), "Patient order/outcome differs")
        datasets[modality] = validate_frame(frame, modality, paired)
    ids, y = reference.patient_id.to_numpy(str), reference.y.to_numpy(int)
    splits = outer_assignments(original, root / config["outer_splits_file"], config["outer_repeats"])
    outer_datasets = {}
    outer_files = config.get("outer_feature_files", {})
    require(bool(outer_files) == config["encoder_coordinates_vary_by_outer_split"], "Outer encoder policy differs")
    if outer_files:
        require(set(outer_files) == {str(i) for i in range(len(splits))}, "Outer feature coverage differs")
        expected_imaging = {m for m in modalities if m != "Clinical_Only"}
        for outer, files in outer_files.items():
            require(set(files) == expected_imaging, "Outer feature model input sets differ")
            outer_datasets[int(outer)] = {}
            for modality, relative in files.items():
                require(relative in manifest["files"], "Unprotected outer feature input")
                paired = [s for s in specs if s["modality"] == modality]
                frame = read_inputs(contained(root, relative))
                outer_datasets[int(outer)][modality] = validate_frame(frame, modality, paired, datasets[modality]["X"].columns)
    original_ids, original_y = original.patient_id.to_numpy(str), original.y.to_numpy(int)
    original_lookup = {patient: index for index, patient in enumerate(original_ids)}
    inner_assignments = []
    lookup = {patient: index for index, patient in enumerate(ids)}
    for outer, record in enumerate(splits):
        original_train = np.asarray([original_lookup[patient] for patient in record["train_ids"]])
        train_ids = [patient for patient in record["train_ids"] if patient in lookup]
        test_ids = [patient for patient in record["test_ids"] if patient in lookup]
        train = np.asarray([lookup[patient] for patient in train_ids], dtype=int)
        test = np.asarray([lookup[patient] for patient in test_ids], dtype=int)
        require(len(set(train_ids + test_ids)) == cohort_n and set(train_ids).isdisjoint(test_ids), "Scenario split is not a partition")
        require(set(y[train]) == set(y[test]) == {0, 1}, "Scenario split lost an outcome class")
        seed = 42 + 7919 + outer * 1009
        original_inner = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(original_train, original_y[original_train]))
        train_lookup = {patient: index for index, patient in enumerate(train_ids)}
        inner = []
        for fit, validation in original_inner:
            fit_ids = [patient for patient in original_ids[original_train[fit]] if patient in train_lookup]
            validation_ids = [patient for patient in original_ids[original_train[validation]] if patient in train_lookup]
            fit = np.asarray([train_lookup[patient] for patient in fit_ids], dtype=int)
            validation = np.asarray([train_lookup[patient] for patient in validation_ids], dtype=int)
            require(len(set(fit_ids + validation_ids)) == len(train) and set(fit_ids).isdisjoint(validation_ids),
                    "Scenario inner split is not a partition")
            require(set(y[train[fit]]) == set(y[train[validation]]) == {0, 1}, "Scenario inner split lost an outcome class")
            inner.append((fit, validation))
        record.update(train_ids=train_ids, test_ids=test_ids, train_indices=train.tolist(),
                      test_indices=test.tolist(), inner_indices=inner, outer_split=outer)
        inner_assignments.append({"outer_split": outer, "partition_seed": seed, "inner_folds": [
            {"inner_split": i, "train_ids": ids[train[fit]].tolist(), "validation_ids": ids[train[val]].tolist()}
            for i, (fit, val) in enumerate(inner)]})
    identity = {"engine_version": ENGINE_VERSION, "engine_sha256": sha256(__file__),
        "protocol_sha256": sha256(root / "protocol.json"), "input_manifest_sha256": sha256(manifest_path),
        "input_files": manifest["files"], "versions": versions()}
    context = {"root": root, "config": config, "datasets": datasets, "outer_datasets": outer_datasets, "splits": splits,
        "inner_assignments": inner_assignments, "identity": identity,
        "identity_sha256": hashlib.sha256(canonical(identity).encode()).hexdigest()}
    return context


def context_dataset(context, modality, outer):
    """An outer encoder supplies both training and test coordinates for its job."""
    return context["outer_datasets"].get(outer, {}).get(modality, context["datasets"][modality])


def freeze_run(context):
    root = context["root"]
    target = root / "audit/runner_identity.json"
    if target.exists():
        require(json.loads(target.read_text()) == context["identity"],
                "Existing run identity changed; archive the run before replacing it")
    else:
        require(not any((root / "checkpoints").glob("**/manifest.json")), "Checkpoints exist without a run identity")
        atomic_json(target, context["identity"])
    assignments = root / "audit/inner_assignments.json"
    if assignments.exists():
        require(json.loads(assignments.read_text()) == context["inner_assignments"], "Inner assignments changed")
    else:
        atomic_json(assignments, context["inner_assignments"])


def input_stage(config):
    return ("outer_specific_" if config["encoder_coordinates_vary_by_outer_split"] else "fixed_") + \
        "historical_encoder_features_plus_complete_observed_clinical"


def fit_pmm(X, draw):
    """One training-only Bayesian predictive-mean-matching draw for PSA.

    Only age, volume and observed PSA are accepted; no outcome is available here.
    Five independently seeded runs assess imputation sensitivity. With one
    genuinely missing variable, iterative chained-equation updates are unnecessary.
    """
    predictors = X[["Age", "Prostate_Volume"]].to_numpy(float)
    target = X.PSA_Total.to_numpy(float)
    observed = np.isfinite(target)
    require(observed.sum() > 3 and np.isfinite(predictors).all(), "Insufficient PMM training data")
    center, scale = predictors.mean(axis=0), predictors.std(axis=0)
    require((scale > 0).all(), "PMM requires variation in age and prostate volume within the training partition")
    scale[scale == 0] = 1.
    design = np.column_stack([np.ones(len(X)), (predictors-center)/scale])
    z, values = design[observed], target[observed]
    cross = z.T @ z
    inverse = np.linalg.inv(cross + np.diag(np.diag(cross))*1e-5)
    beta = inverse @ z.T @ values
    identity = np.column_stack([predictors, target]).astype('<f8').tobytes()
    seed = int.from_bytes(hashlib.sha256(identity + ("42:"+str(draw)).encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    residual_ss = float(np.sum((values-z@beta)**2))
    sigma = np.sqrt(residual_ss/rng.chisquare(len(values)-z.shape[1]))
    drawn_beta = beta + sigma * np.linalg.cholesky(inverse) @ rng.normal(size=z.shape[1])
    return {"center": center.tolist(), "scale": scale.tolist(), "beta_draw": drawn_beta.tolist(),
            "donor_predictions": (z@beta).tolist(), "donor_values": values.tolist(),
            "training_donor_indices": X.index[observed].tolist(), "seed": seed, "draw": draw,
            "donors": min(5, len(values)), "predictors": ["Age", "Prostate_Volume"], "outcome_used": False}


def apply_pmm(state, predictors):
    predictors = np.asarray(predictors, float)
    design = np.column_stack([np.ones(len(predictors)),
                              (predictors-np.asarray(state['center']))/np.asarray(state['scale'])])
    predicted = design @ np.asarray(state['beta_draw'])
    donors, values = np.asarray(state['donor_predictions']), np.asarray(state['donor_values'])
    result = []
    for row, estimate in zip(predictors, predicted):
        closest = np.argsort(np.abs(donors-estimate), kind='stable')[:state['donors']]
        key = str(state['seed']).encode()+np.asarray(row, dtype='<f8').tobytes()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
        index = np.random.default_rng(seed).integers(len(closest))
        result.append(values[closest[index]])
    return np.asarray(result)


def transform_inputs(preprocessor, X):
    require(list(X.columns) == preprocessor["feature_names"], "Prediction predictor order differs from fitted model")
    values = X.to_numpy(float, copy=True)
    names = preprocessor["feature_names"]
    policy = preprocessor.get("missing_data_policy", "training_median")
    require(policy in MISSING_POLICIES, "Unknown fitted missing-data policy")
    if preprocessor["clinical_present"] and policy in {"training_median", "training_pmm"}:
        psa = names.index("PSA_Total")
        missing = np.isnan(values[:, psa])
        if policy == "training_median":
            values[missing, psa] = preprocessor["psa_training_median"]
        else:
            values[missing, psa] = apply_pmm(preprocessor["pmm"], X.loc[missing, ["Age", "Prostate_Volume"]])
        volume = values[:, names.index("Prostate_Volume")]
        require(np.isfinite(volume).all() and (volume > 0).all(), "Invalid prostate volume")
        density = names.index("PSA_Density")
        missing_density = np.isnan(values[:, density])
        values[missing_density, density] = values[missing_density, psa] / volume[missing_density]
    require(np.isfinite(values).all(), "Nonfinite model input after clinical preprocessing")
    scaler = preprocessor.get("scaler")
    return values if scaler is None else scaler.transform(values)


def fit_preprocessor(X, algorithm, config=None):
    policy = (config or {}).get("missing_data_policy", "training_median")
    require(policy in MISSING_POLICIES, "Unknown missing-data policy")
    clinical_present = "PSA_Total" in X.columns
    median = float(X.PSA_Total.median()) if clinical_present and policy == "training_median" else None
    require(median is None or np.isfinite(median), "PSA is entirely missing in a training subset")
    preprocessor = {"feature_names": list(X.columns), "clinical_present": clinical_present,
                    "psa_training_median": median, "scaler": None, "missing_data_policy": policy,
                    "imputation_fitted": clinical_present and policy in {"training_median", "training_pmm"},
                    "pmm": fit_pmm(X, config['pmm_draw']) if clinical_present and policy == "training_pmm" else None,
                    "psa_density_rule": ("Fill missing PSA_Density only as PSA_Total / Prostate_Volume; preserve observed values" if policy in {"training_median", "training_pmm"}
                                         else "Preserve stored observed/completed PSA_Density exactly"),
                    "mri_transform": "raw_frozen_encoder_features; no cohort-level standardization"}
    values = transform_inputs(preprocessor, X)
    if algorithm == "logistic":
        preprocessor["scaler"] = StandardScaler().fit(values)
    preprocessor["training_n"] = len(X)
    preprocessor["training_missing_psa"] = int(X.PSA_Total.isna().sum()) if clinical_present else 0
    return preprocessor


def model_spec(algorithm, params, y, seed, config):
    counts = np.bincount(y, minlength=2)
    require((counts > 0).all(), "Both outcome classes are required in training")
    require(config.get("class_weighting") == "none", "This engine requires unweighted fitting")
    if algorithm == "logistic":
        require(set(params) == {"C", "l1_ratio"}, "Unsupported logistic hyperparameter")
        estimator = LogisticRegression(penalty="elasticnet", solver="saga",
            C=float(params["C"]), l1_ratio=float(params["l1_ratio"]),
            class_weight=None, random_state=seed,
            max_iter=int(config.get("logistic_max_iter", 100000)),
            tol=float(config.get("logistic_tol", 1e-4)))
        specification = {"nominal_C": float(params["C"]), "effective_C": float(params["C"]),
                         "class_weight": None, "weight_divisor": 1.0,
                         "sample_weight_used": False, "class_weighting": "none"}
    else:
        require(not set(params).intersection({"scale_pos_weight", "n_jobs", "random_state", "device", "tree_method"}),
                "Grid overrides a controlled XGBoost setting")
        estimator = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", n_jobs=1, random_state=seed, device="cpu", verbosity=0,
            scale_pos_weight=1.0, **params)
        specification = {"scale_pos_weight": 1.0, "sample_weight_used": False,
                         "class_weighting": "none"}
    return estimator, specification



def fit_estimator(algorithm, params, values, y, seed, config):
    estimator, estimation = model_spec(algorithm, params, y, seed, config)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        estimator.fit(values, y)
    messages = [{"category": warning.category.__name__, "message": str(warning.message)} for warning in captured]
    converged = not any(issubclass(warning.category, ConvergenceWarning) for warning in captured)
    diagnostics = {"warnings": messages, "estimation": estimation, "seed": seed,
                   "training_n": len(y), "training_events": int(y.sum())}
    if algorithm == "logistic":
        iterations = int(np.max(estimator.n_iter_))
        converged = converged and iterations < estimator.max_iter and np.isfinite(estimator.coef_).all() and np.isfinite(estimator.intercept_).all()
        diagnostics["iterations"] = iterations
    diagnostics["converged"] = bool(converged)
    return estimator, diagnostics


def complexity(algorithm, params):
    if algorithm == "logistic":
        return (float(params["C"]), -float(params["l1_ratio"]), canonical(params))
    return (int(params["max_depth"]), int(params["n_estimators"]),
            -float(params.get("reg_lambda", 0)), -float(params.get("min_child_weight", 0)), canonical(params))


def metrics(y, probability):
    require(np.isfinite(probability).all(), "Nonfinite outer predictions")
    predicted = probability >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, probability)
    return {"n": len(y), "events": int(y.sum()), "auc": float(roc_auc_score(y, probability)),
            "pr_auc": float(auc(recall, precision)),
            "brier": float(brier_score_loss(y, probability)),
            "log_loss": float(log_loss(y, probability, labels=[0, 1])),
            "accuracy_at_0_5": float((tp + tn) / len(y)),
            "sensitivity_at_0_5": float(tp / (tp + fn)),
            "specificity_at_0_5": float(tn / (tn + fp)),
            "true_positive": int(tp), "false_positive": int(fp),
            "true_negative": int(tn), "false_negative": int(fn)}


def importance_frame(estimator, algorithm, values, names):
    if algorithm == "logistic":
        signed = np.asarray(estimator.coef_).reshape(-1)
        absolute = np.abs(signed)
        definition = "absolute_training_standardized_coefficient"
        check = {"scale": "log_odds_per_training_standard_deviation"}
    else:
        matrix = xgb.DMatrix(values)
        contribution = estimator.get_booster().predict(matrix, pred_contribs=True)
        margin = estimator.get_booster().predict(matrix, output_margin=True)
        error = float(np.max(np.abs(contribution.sum(axis=1) - margin)))
        require(np.allclose(contribution.sum(axis=1), margin, atol=2e-5, rtol=2e-5), "TreeSHAP additivity check failed")
        signed = contribution[:, :-1].mean(axis=0)
        absolute = np.abs(contribution[:, :-1]).mean(axis=0)
        definition = "training_mean_absolute_TreeSHAP"
        check = {"scale": "raw_margin_log_odds", "max_additivity_error": error,
                 "reference": "XGBoost native tree-path-dependent contributions"}
    frame = pd.DataFrame({"feature": names, "signed_importance": signed,
                          "importance": absolute, "definition": definition})
    frame = frame.sort_values(["importance", "feature"], ascending=[False, True], kind="stable")
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    require(len(frame) == len(names), "Incomplete predictor ranking")
    return frame, check


def evaluate_candidates(X, y, inner_splits, algorithm, grid, ks, outer, config):
    """Accept outer-training patients only; each inner ranking excludes validation."""
    candidates = {(index, k): {"candidate_index": index, "k": k, "hyperparameters": params,
        "eligible": True, "inner_folds": [], "oof_probability": np.full(len(y), np.nan)}
        for index, params in enumerate(grid) for k in [0] + ks}
    preprocessing_records, rank_records = [], []
    names = list(X.columns)
    for inner, (fit, validation) in enumerate(inner_splits):
        preprocessor = fit_preprocessor(X.iloc[fit], algorithm, config)
        fit_values = transform_inputs(preprocessor, X.iloc[fit])
        validation_values = transform_inputs(preprocessor, X.iloc[validation])
        seed = 42 + 7919 + outer * 1009 + inner * 101
        preprocessing_records.append({"inner_split": inner, "training_n": len(fit),
            "training_events": int(y[fit].sum()), "psa_training_median": preprocessor["psa_training_median"],
            "pmm_state": preprocessor.get("pmm"), "outcome_used_for_imputation": False,
            "training_missing_psa": preprocessor["training_missing_psa"], "scaled": algorithm == "logistic",
            "missing_data_policy": preprocessor["missing_data_policy"], "imputation_fitted": preprocessor["imputation_fitted"],
            "training_indices_within_outer_training": np.asarray(fit).tolist(),
            "validation_indices_within_outer_training": np.asarray(validation).tolist()})
        for index, params in enumerate(grid):
            ranker, ranking, rank_failure, full_failure, full_diagnostic = None, None, None, None, {}
            try:
                ranker, full_diagnostic = fit_estimator(algorithm, params, fit_values, y[fit], seed, config)
                require(full_diagnostic["converged"], "All-feature ranking model did not converge")
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                full_failure = type(error).__name__ + ": " + str(error)
            if full_failure is None:
                try:
                    ranking, check = importance_frame(ranker, algorithm, fit_values, names)
                    require(np.isfinite(ranking.importance).all(), "Nonfinite ranking")
                    rank_records.append({"inner_split": inner, "candidate_index": index,
                        "top_features": ranking.feature.iloc[:max(ks)].tolist(),
                        "top_importance": ranking.importance.iloc[:max(ks)].tolist(),
                        "zero_importance_count": int((ranking.importance == 0).sum()), "check": check})
                    require(bool((ranking.importance > 0).any()), "All-zero feature ranking: no informative top-k subset")
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                    rank_failure = type(error).__name__ + ": " + str(error)
            for k in [0] + ks:
                candidate = candidates[index, k]
                row = {"inner_split": inner, "auc": None, "status": "failed"}
                try:
                    require(full_failure is None, full_failure or "Full model failed")
                    if k:
                        require(rank_failure is None, rank_failure or "Ranking failed")
                    selected_names = names if k == 0 else ranking.feature.iloc[:k].tolist()
                    columns = [j for j, name in enumerate(names) if name in set(selected_names)]
                    require(len(columns) == (len(names) if k == 0 else k), "Wrong selected feature count")
                    if len(columns) == len(names):
                        estimator, diagnostic = ranker, full_diagnostic
                    else:
                        estimator, diagnostic = fit_estimator(algorithm, params, fit_values[:, columns], y[fit], seed, config)
                    row.update(diagnostic)
                    require(diagnostic["converged"], "Reduced classifier did not converge")
                    probability = estimator.predict_proba(validation_values[:, columns])[:, 1]
                    require(np.isfinite(probability).all(), "Nonfinite inner predictions")
                    candidate["oof_probability"][validation] = probability
                    row.update(status="complete", auc=float(roc_auc_score(y[validation], probability)),
                               feature_count=len(columns), selected_features=[names[j] for j in columns])
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                    row["reason"] = type(error).__name__ + ": " + str(error)
                    candidate["eligible"] = False
                candidate["inner_folds"].append(row)
    for candidate in candidates.values():
        candidate["mean_inner_auc"] = (float(np.mean([r["auc"] for r in candidate["inner_folds"]]))
                                         if candidate["eligible"] else None)
        if candidate["eligible"]:
            require(np.isfinite(candidate["oof_probability"]).all(), "Incomplete inner prediction coverage")
    return list(candidates.values()), preprocessing_records, rank_records


def choose_candidates(candidates, ks, algorithm):
    chosen = {}
    for k in [0] + ks:
        eligible = [c for c in candidates if c["k"] == k and c["eligible"]]
        require(bool(eligible), "No complete converged inner candidate at k=" + str(k))
        chosen[k] = min(eligible, key=lambda c: (-c["mean_inner_auc"], complexity(algorithm, c["hyperparameters"])))
    selected = min([chosen[k] for k in ks], key=lambda c: (-c["mean_inner_auc"], c["k"],
                                                          complexity(algorithm, c["hyperparameters"])))
    return chosen, selected["k"]


def refit_selected(X, y, algorithm, chosen, outer, config):
    """No outer test inputs are accepted by this refitting function."""
    preprocessor = fit_preprocessor(X, algorithm, config)
    values = transform_inputs(preprocessor, X)
    names, rankers, fitted = list(X.columns), {}, {}
    seed = 42 + 200003 + outer * 1009
    for k, candidate in chosen.items():
        index, params = candidate["candidate_index"], candidate["hyperparameters"]
        if index not in rankers:
            ranker, diagnostics = fit_estimator(algorithm, params, values, y, seed, config)
            require(diagnostics["converged"], "Selected outer-training ranker failed convergence")
            ranking, check = importance_frame(ranker, algorithm, values, names)
            rankers[index] = {"estimator": ranker, "ranking": ranking, "diagnostics": diagnostics, "check": check}
        ranker = rankers[index]
        selected_names = names if k == 0 else ranker["ranking"].feature.iloc[:k].tolist()
        if k:
            require(bool((ranker["ranking"].importance > 0).any()), "Selected outer ranker has all-zero importance")
        columns = [j for j, name in enumerate(names) if name in set(selected_names)]
        require(len(columns) == (len(names) if k == 0 else k), "Outer subset count differs")
        if len(columns) == len(names):
            estimator, diagnostic = ranker["estimator"], ranker["diagnostics"]
        else:
            estimator, diagnostic = fit_estimator(algorithm, params, values[:, columns], y, seed, config)
        require(diagnostic["converged"], "Selected outer-training classifier failed convergence")
        importance, check = importance_frame(estimator, algorithm, values[:, columns], [names[j] for j in columns])
        fitted[k] = {"estimator": estimator, "columns": columns, "feature_names": [names[j] for j in columns],
            "ranking_order": selected_names, "candidate_index": index, "hyperparameters": params,
            "mean_inner_auc": candidate["mean_inner_auc"], "diagnostics": diagnostic,
            "importance": importance, "importance_check": check}
    return preprocessor, fitted, rankers


def checkpoint_path(context, modality, algorithm, outer):
    return context["root"] / "checkpoints" / modality / algorithm / ("outer_%02d" % outer)


def checkpoint_valid(context, modality, algorithm, outer):
    path = checkpoint_path(context, modality, algorithm, outer)
    if not (path / "manifest.json").exists():
        require(not path.exists() or not any(path.iterdir()), "Incomplete checkpoint requires archival")
        return False
    manifest = json.loads((path / "manifest.json").read_text())
    require(manifest["identity_sha256"] == context["identity_sha256"] and manifest["status"] == "complete", "Checkpoint identity changed")
    require((manifest["modality"], manifest["algorithm"], manifest["outer_split"]) == (modality, algorithm, outer), "Checkpoint job differs")
    for relative, digest in manifest["files"].items():
        require(sha256(contained(path.resolve(), relative)) == digest, "Checkpoint artifact changed")
    return True


def train_job(context, modality, algorithm, outer):
    if checkpoint_valid(context, modality, algorithm, outer):
        return {"modality": modality, "algorithm": algorithm, "outer_split": outer, "status": "resumed"}
    started = time.monotonic()
    dataset, config, split = context_dataset(context, modality, outer), context["config"], context["splits"][outer]
    clinical_names = set(config["clinical_features"])
    train, test = np.asarray(split["train_indices"]), np.asarray(split["test_indices"])
    X, y, ids = dataset["X"], dataset["y"], dataset["ids"]
    ks = config["k_values"][modality]
    candidates, inner_preprocessing, inner_rankings = evaluate_candidates(X.iloc[train], y[train], split["inner_indices"],
        algorithm, config[algorithm + "_grid"], ks, outer, config)
    chosen, selected_k = choose_candidates(candidates, ks, algorithm)
    preprocessor, fitted, rankers = refit_selected(X.iloc[train], y[train], algorithm, chosen, outer, config)
    # Only after selection/refitting are outer test patients transformed or scored.
    test_values = transform_inputs(preprocessor, X.iloc[test])
    probabilities = {k: fit["estimator"].predict_proba(test_values[:, fit["columns"]])[:, 1] for k, fit in fitted.items()}
    common = {"modality": modality, "algorithm": algorithm, "outer_split": outer, "repeat": outer // 5, "fold": outer % 5}
    metric_rows, prediction_frames, importance_frames, ranking_frames = [], [], [], []
    fixed_metrics, fixed_predictions = [], []
    for path, k in [("A", 0), ("B", selected_k)]:
        fit = fitted[k]
        fields = {**common, "dataset": path + "__" + modality, "path": path}
        metric_rows.append({**fields, **metrics(y[test], probabilities[k]), "n_train": len(train),
            "selected_k": len(fit["columns"]), "selected_deep_count": sum(n not in clinical_names for n in fit["feature_names"]),
            "selected_clinical_count": sum(n in clinical_names for n in fit["feature_names"]),
            "selected_features_json": canonical(fit["feature_names"]), "hyperparameters_json": canonical(fit["hyperparameters"]),
            "mean_inner_auc": fit["mean_inner_auc"]})
        predictions = pd.DataFrame({"patient_id": ids[test], "y": y[test], "probability": probabilities[k]})
        importance = fit["importance"].copy()
        importance["selected"] = True
        importance["importance_source"] = "final_classifier"
        ranking = rankers[fit["candidate_index"]]["ranking"].copy()
        ranking["selected"] = ranking.feature.isin(fit["feature_names"])
        ranking["importance_source"] = "all_feature_ranking_model"
        for name, value in fields.items():
            predictions[name], importance[name], ranking[name] = value, value, value
        prediction_frames.append(predictions)
        importance_frames.append(importance)
        ranking_frames.append(ranking)
    for k in ks:
        fit = fitted[k]
        fields = {**common, "dataset": "B__" + modality, "path": "B", "k": k}
        fixed_metrics.append({**fields, **metrics(y[test], probabilities[k]), "n_train": len(train),
            "selected_features_json": canonical(fit["feature_names"]), "hyperparameters_json": canonical(fit["hyperparameters"]),
            "selected_deep_count": sum(n not in clinical_names for n in fit["feature_names"]),
            "selected_clinical_count": sum(n in clinical_names for n in fit["feature_names"]), "mean_inner_auc": fit["mean_inner_auc"]})
        frame = pd.DataFrame({"patient_id": ids[test], "y": y[test], "probability": probabilities[k]})
        for name, value in fields.items():
            frame[name] = value
        fixed_predictions.append(frame)
    metadata = {**common, "selected_k": selected_k, "training_ids": ids[train].tolist(), "test_ids": ids[test].tolist(),
        "feature_input_file": config.get("outer_feature_files", {}).get(str(outer), {}).get(modality,
            next(s["file"] for s in config["datasets"] if s["modality"] == modality)),
        "outer_encoder_identity": config.get("outer_encoder_identity", {}).get(str(outer)),
        "encoder_coordinates_vary_by_outer_split": config["encoder_coordinates_vary_by_outer_split"],
        "inner_preprocessing": inner_preprocessing, "selection_uses_outer_test": False,
        "selected_candidates": {str(k): {"candidate_index": c["candidate_index"], "hyperparameters": c["hyperparameters"],
                                        "mean_inner_auc": c["mean_inner_auc"]} for k, c in chosen.items()},
        "elapsed_seconds": time.monotonic() - started}
    checkpoint = checkpoint_path(context, modality, algorithm, outer)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".outer_%02d-" % outer, dir=checkpoint.parent))
    try:
        for filename, frame in [("outer_metrics.csv", pd.DataFrame(metric_rows)),
            ("outer_predictions.csv", pd.concat(prediction_frames)), ("outer_feature_importance.csv", pd.concat(importance_frames)),
            ("outer_feature_rankings.csv", pd.concat(ranking_frames)), ("fixed_k_metrics.csv", pd.DataFrame(fixed_metrics)),
            ("fixed_k_predictions.csv", pd.concat(fixed_predictions))]:
            atomic_csv(staging / filename, frame)
        atomic_json(staging / "selection.json", metadata)
        atomic_json(staging / "inner_rankings.json", inner_rankings)
        atomic_json(staging / "inner_candidates.json", [{name: value for name, value in c.items() if name != "oof_probability"} for c in candidates])
        chosen_oof = []
        for path, k in [("A", 0), ("B", selected_k)]:
            frame = pd.DataFrame({"patient_id": ids[train], "y": y[train], "probability": chosen[k]["oof_probability"], "path": path})
            chosen_oof.append(frame)
        atomic_csv(staging / "selected_inner_oof.csv", pd.concat(chosen_oof))
        joblib.dump({"preprocessor": preprocessor, "models": fitted, "ranking_models": rankers,
            "selected_k": selected_k, "identity_sha256": context["identity_sha256"], "metadata": metadata,
            "input_stage": input_stage(config), "protocol": config},
            staging / "pipelines.joblib", compress=3)
        files = {p.name: sha256(p) for p in staging.iterdir() if p.is_file()}
        atomic_json(staging / "manifest.json", {"status": "complete", **common,
            "identity_sha256": context["identity_sha256"], "files": files})
        require(not checkpoint.exists(), "Refusing checkpoint overwrite")
        os.rename(staging, checkpoint)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {**common, "status": "complete", "selected_k": selected_k,
        "auc_A": metric_rows[0]["auc"], "auc_B": metric_rows[1]["auc"], "elapsed_seconds": time.monotonic() - started}


def predict_saved(bundle, frame, path="B", k=None):
    names = bundle["preprocessor"]["feature_names"]
    values = transform_inputs(bundle["preprocessor"], frame.loc[:, names])
    selected = (0 if path == "A" else bundle["selected_k"]) if k is None else k
    model = bundle["models"][selected]
    return model["estimator"].predict_proba(values[:, model["columns"]])[:, 1]


def initialize_worker(run, identity_sha256):
    global CONTEXT
    threadpool_limits(limits=1)
    CONTEXT = load_context(run)
    require(CONTEXT["identity_sha256"] == identity_sha256, "Worker inputs changed")


def worker(task):
    return train_job(CONTEXT, *task)


def collect(context, allow_partial=False, write=True):
    filenames = ["outer_metrics.csv", "outer_predictions.csv", "outer_feature_importance.csv", "outer_feature_rankings.csv",
                 "fixed_k_metrics.csv", "fixed_k_predictions.csv"]
    frames, missing, jobs = {name: [] for name in filenames}, [], 0
    modalities = context["config"]["modalities"]
    outer_count = len(context["splits"])
    repeats = context["config"]["outer_repeats"]
    for modality in modalities:
        for algorithm in context["config"]["algorithms"]:
            for outer in range(outer_count):
                if not checkpoint_valid(context, modality, algorithm, outer):
                    missing.append([modality, algorithm, outer])
                    continue
                jobs += 1
                if write:
                    for name in filenames:
                        frames[name].append(pd.read_csv(checkpoint_path(context, modality, algorithm, outer) / name,
                            dtype={"patient_id": str}, float_precision="round_trip"))
    require(allow_partial or not missing, "Incomplete run: %d jobs missing" % len(missing))
    cohort_n = context["config"]["cohort_n"]
    algorithms_n = len(context["config"]["algorithms"])
    expected_primary_predictions = 2 * len(modalities) * algorithms_n * cohort_n * repeats
    expected_primary_metrics = 2 * len(modalities) * algorithms_n * outer_count
    expected_jobs = len(modalities) * algorithms_n * outer_count
    expected_fixed_metrics = sum(len(context["config"]["k_values"][m]) for m in modalities) * algorithms_n * outer_count
    expected_fixed_predictions = sum(len(context["config"]["k_values"][m]) for m in modalities) * algorithms_n * cohort_n * repeats
    report = {"complete": not missing, "expected_jobs": expected_jobs, "completed_jobs": jobs,
        "expected_outer_fits": 2 * expected_jobs, "completed_outer_fits": 2 * jobs, "missing": missing,
        "identity_sha256": context["identity_sha256"], "scope": context["config"]["encoder_scope"],
        "cohort_n": cohort_n, "cohort_events": context["config"]["cohort_events"],
        "scenario": context["config"]["scenario"], "missing_data_policy": context["config"]["missing_data_policy"]}
    if not write:
        return report
    require(not missing, "Only completed runs can write final result tables")
    for name in filenames:
        table = pd.concat(frames[name], ignore_index=True)
        if name == "outer_predictions.csv":
            require(len(table) == expected_primary_predictions and not table.duplicated(["dataset", "algorithm", "outer_split", "patient_id"]).any(), "Prediction coverage differs")
            require((table.groupby(["dataset", "algorithm", "patient_id"]).size() == repeats).all(), "Patient prediction coverage differs")
        if name == "outer_metrics.csv":
            require(len(table) == expected_primary_metrics and (table.groupby(["dataset", "algorithm"]).size() == outer_count).all(), "Metric coverage differs")
        if name == "fixed_k_metrics.csv":
            require(len(table) == expected_fixed_metrics and not table.duplicated(["modality", "algorithm", "outer_split", "k"]).any(), "Fixed-k metric coverage differs")
            require((table.groupby(["modality", "algorithm", "k"]).size() == outer_count).all(), "Incomplete fixed-k fold coverage")
        if name == "fixed_k_predictions.csv":
            require(len(table) == expected_fixed_predictions and not table.duplicated(["modality", "algorithm", "outer_split", "k", "patient_id"]).any(), "Fixed-k prediction coverage differs")
            require((table.groupby(["modality", "algorithm", "k", "patient_id"]).size() == repeats).all(), "Incomplete fixed-k patient coverage")
        atomic_csv(context["root"] / "results" / name, table)
        report[name.replace(".csv", "_rows")] = len(table)
    atomic_json(context["root"] / "results/verification.json", report)
    return report


def verify_saved(context):
    """Reproduce saved predictions, metrics and candidate choices without refitting."""
    verified, checked_inner, max_error = 0, 0, 0.0
    for modality in context["config"]["modalities"]:
        for algorithm in context["config"]["algorithms"]:
            for outer, split in enumerate(context["splits"]):
                data = context_dataset(context, modality, outer)
                require(checkpoint_valid(context, modality, algorithm, outer), "Missing checkpoint")
                checkpoint = checkpoint_path(context, modality, algorithm, outer)
                bundle = joblib.load(checkpoint / "pipelines.joblib")
                records = json.loads((checkpoint / "inner_candidates.json").read_text())
                chosen, best_k = choose_candidates(records, context["config"]["k_values"][modality], algorithm)
                require(best_k == bundle["selected_k"], "Saved selected k differs from inner criterion")
                train, test = np.array(split["train_indices"]), np.array(split["test_indices"])
                require(bundle["metadata"]["training_ids"] == data["ids"][train].tolist(), "Training IDs differ")
                require(bundle["metadata"]["test_ids"] == data["ids"][test].tolist(), "Test IDs differ")
                expected_preprocessor = fit_preprocessor(data["X"].iloc[train], algorithm, context["config"])
                for key in ("psa_training_median", "pmm", "training_n", "training_missing_psa", "missing_data_policy", "imputation_fitted", "psa_density_rule"):
                    require(expected_preprocessor[key] == bundle["preprocessor"][key], "Saved preprocessing policy or fitted state differs")
                if algorithm == "logistic":
                    for attribute in ("mean_", "scale_"):
                        require(np.allclose(getattr(expected_preprocessor["scaler"], attribute), getattr(bundle["preprocessor"]["scaler"], attribute)), "Scaler differs from training-only fit")
                saved_predictions = pd.read_csv(checkpoint / "outer_predictions.csv", dtype={"patient_id": str}, float_precision="round_trip")
                saved_metrics = pd.read_csv(checkpoint / "outer_metrics.csv", float_precision="round_trip")
                fixed = pd.read_csv(checkpoint / "fixed_k_predictions.csv", dtype={"patient_id": str}, float_precision="round_trip")
                fixed_metrics = pd.read_csv(checkpoint / "fixed_k_metrics.csv", float_precision="round_trip")
                for k, model in bundle["models"].items():
                    require(model["candidate_index"] == chosen[k]["candidate_index"], "Selected settings differ")
                    expected_features = (list(data["X"].columns) if k == 0 else
                        bundle["ranking_models"][model["candidate_index"]]["ranking"].feature.iloc[:k].tolist())
                    require(set(expected_features) == set(model["feature_names"]), "Final subset differs from training ranking")
                    prediction = predict_saved(bundle, data["X"].iloc[test], k=k)
                    stored = saved_predictions[saved_predictions.path == "A"] if k == 0 else fixed[fixed.k == k]
                    require(stored.patient_id.tolist() == data["ids"][test].tolist(), "Prediction patient order differs")
                    error = float(np.max(np.abs(prediction - stored.probability.to_numpy())))
                    max_error = max(max_error, error)
                    require(error < 1e-12, "Saved model does not reproduce predictions")
                    if k:
                        metric_row = fixed_metrics[fixed_metrics.k == k].iloc[0]
                        for name, value in metrics(data["y"][test], prediction).items():
                            require(np.isclose(value, metric_row[name], atol=1e-12, rtol=1e-10), "Fixed-k metric mismatch: " + name)
                for path in ("A", "B"):
                    prediction = predict_saved(bundle, data["X"].iloc[test], path=path)
                    stored = saved_predictions[saved_predictions.path == path]
                    require(stored.patient_id.tolist() == data["ids"][test].tolist(), "Primary prediction patient order differs")
                    require(np.allclose(prediction, stored.probability.to_numpy(), atol=1e-12, rtol=0), "Primary prediction differs from saved model")
                    row = saved_metrics[saved_metrics.path == path].iloc[0]
                    for name, value in metrics(data["y"][test], prediction).items():
                        require(np.isclose(value, row[name], atol=1e-12, rtol=1e-10), "Metric mismatch: " + name)
                for candidate in records:
                    checked_inner += len(candidate["inner_folds"])
                    if candidate["eligible"]:
                        require(len(candidate["inner_folds"]) == 5 and all(r["status"] == "complete" for r in candidate["inner_folds"]), "Incomplete inner candidate")
                        require(np.isclose(candidate["mean_inner_auc"], np.mean([r["auc"] for r in candidate["inner_folds"]])), "Inner mean differs")
                verified += 1
    report = {"verified_jobs": verified, "verified_procedures": 2 * verified, "checked_inner_fit_records": checked_inner,
        "max_saved_prediction_error": max_error, "selection_uses_inner_scores_only": True,
        "fitted_scaling_matches_training_only_fit": True,
        "imputation_fitted_within_cv": context["config"]["missing_data_policy"] in {"training_median", "training_pmm"},
        "upstream_limitations_remain": True,
        "scenario": context["config"]["scenario"], "missing_data_policy": context["config"]["missing_data_policy"],
        "observed_clinical_values_preserved": True}
    atomic_json(context["root"] / "audit/saved_model_verification.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "validate", "train", "summarize", "verify", "predict"])
    parser.add_argument("--run", type=Path, default=Path("runs/primary"))
    parser.add_argument("--inputs", type=Path, help="Prepare: directory with observed clinical and imaging feature CSVs")
    parser.add_argument("--pirads", type=Path, help="Prepare: optional patient_id,pirads comparison CSV")
    parser.add_argument("--split-file", type=Path, help="Prepare: optional five patient-level outer partitions; otherwise stratified with seed 42")
    parser.add_argument("--complete-case", action="store_true", help="Compatibility flag: revised inputs must already contain complete clinical records")
    parser.add_argument("--pmm-draw", type=int, choices=range(1, 6), help=argparse.SUPPRESS)
    parser.add_argument("--clinical-features", nargs="+", choices=CLINICAL,
                        help="Prepare: active clinical predictors; extra source columns remain provenance only")
    parser.add_argument("--imaging-modalities", nargs="+", choices=IMAGING,
                        help="Prepare: available imaging configurations (default all three)")
    parser.add_argument("--include-modalities", nargs="+", choices=MODALITIES,
                        help="Prepare: freeze only these model input sets, e.g. matched-clinical sensitivity")
    parser.add_argument("--outer-feature-manifest", type=Path,
                        help="Prepare: schema-v1 fold-specific imaging CSV manifest")
    parser.add_argument("--provenance-manifest", type=Path,
                        help="Prepare: source/cohort/encoder provenance JSON copied unchanged")
    parser.add_argument("--analysis-label", help="Prepare: descriptive clinical/cohort profile label")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, help="Train: optionally run a subset of jobs")
    parser.add_argument("--outer-splits", nargs="+", type=int, help="Train: optionally run zero-based outer split indices")
    parser.add_argument("--algorithms", nargs="+", choices=["logistic", "xgboost"], default=["logistic", "xgboost"])
    parser.add_argument("--model", type=Path, help="Predict: saved pipelines.joblib from a trusted run")
    parser.add_argument("--features", type=Path, help="Predict: CSV with patient_id and the original input feature columns")
    parser.add_argument("--output", type=Path, help="Predict: output CSV; must not exist")
    parser.add_argument("--path", choices=["A", "B"], default="B", help="Predict: all-feature or inner-selected model")
    args = parser.parse_args(argv)
    if args.command == "predict":
        require(args.model is not None and args.features is not None and args.output is not None,
                "Predict requires --model, --features and --output")
        bundle = joblib.load(args.model)
        frame = read_inputs(args.features)
        require("patient_id" in frame and frame.patient_id.notna().all() and frame.patient_id.is_unique,
                "Prediction inputs need unique patient_id values")
        probability = predict_saved(bundle, frame, path=args.path)
        atomic_csv(args.output, pd.DataFrame({"patient_id": frame.patient_id, "probability": probability}))
        print(json.dumps({"predictions": len(frame), "path": args.path, "output": str(args.output)}), flush=True)
        return
    require(args.model is None and args.features is None and args.output is None,
            "Model/features/output arguments apply only to predict")
    if args.command == "prepare":
        require(args.inputs is not None, "Prepare requires --inputs")
        prepare_run(args.inputs, args.run, args.pirads, args.split_file, args.complete_case, args.pmm_draw,
                    args.clinical_features, args.imaging_modalities, args.include_modalities,
                    args.outer_feature_manifest, args.provenance_manifest, args.analysis_label)
    else:
        require(args.inputs is None and args.pirads is None and args.split_file is None
                and not args.complete_case and args.pmm_draw is None and args.clinical_features is None
                and args.imaging_modalities is None and args.include_modalities is None
                and args.outer_feature_manifest is None and args.provenance_manifest is None
                and args.analysis_label is None, "Input/scenario arguments apply only to prepare")
    context = load_context(args.run)
    if args.command in {"prepare", "validate"}:
        print(json.dumps({"status": "validated", "datasets": len(context["config"]["datasets"]), "outer_splits": len(context["splits"]),
                          "scenario": context["config"]["scenario"], "cohort_n": context["config"]["cohort_n"],
                          "identity_sha256": context["identity_sha256"]}), flush=True)
        return
    freeze_run(context)
    if args.command == "summarize":
        print(json.dumps(collect(context)), flush=True)
        return
    if args.command == "verify":
        print(json.dumps(verify_saved(context)), flush=True)
        return
    require(args.workers > 0, "Worker count must be positive")
    modalities = args.modalities or context["config"]["modalities"]
    require(set(modalities).issubset(context["config"]["modalities"]), "Requested model input set is absent from the run")
    outers = args.outer_splits if args.outer_splits is not None else list(range(len(context["splits"])))
    require(set(outers).issubset(range(len(context["splits"]))) and len(outers) == len(set(outers)), "Invalid outer splits")
    require(len(modalities) == len(set(modalities)), "Duplicate modality")
    require(len(args.algorithms) == len(set(args.algorithms)), "Duplicate algorithm")
    tasks = [(m, a, o) for o in outers for m in modalities for a in args.algorithms]
    started, records, failures = time.monotonic(), [], []
    print(json.dumps({"event": "starting", "command": args.command, "jobs": len(tasks), "workers": args.workers}), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(str(context["root"]), context["identity_sha256"])) as pool:
        futures = {pool.submit(worker, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(json.dumps(record), flush=True)
            except Exception as error:
                failure = {"task": task, "error": type(error).__name__ + ": " + str(error), "traceback": traceback.format_exc()}
                failures.append(failure)
                print(json.dumps({"event": "failed", **failure}), flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    atomic_json(context["root"] / "audit" / ("execution_" + stamp + ".json"),
        {"command": args.command, "workers": args.workers, "results": records, "failures": failures,
         "elapsed_seconds": time.monotonic() - started, "identity_sha256": context["identity_sha256"]})
    require(not failures, "%d jobs failed; completed checkpoints preserved" % len(failures))
    audit = collect(context, allow_partial=True, write=False)
    if audit["complete"]:
        audit = collect(context)
    print(json.dumps({"event": "finished", "elapsed_seconds": time.monotonic() - started,
                      "completed_jobs": audit["completed_jobs"], "complete": audit["complete"]}), flush=True)


if __name__ == "__main__":
    main()


