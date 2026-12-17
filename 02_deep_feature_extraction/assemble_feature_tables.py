"""Assemble complete-case clinical and whole-gland feature CSVs per fixed encoder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd


MODALITIES = ("T2", "T2_DWI-ADC", "T2_DWI-ADC_DCE")
SHARED_CLINICAL = ("Age", "PSA_Total", "Prostate_Volume", "PSA_Density")
CHANNELS = 320


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_clinical(path: Path, predictors: list[str]) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)) or any(not x.strip() for x in header):
        raise ValueError("Clinical CSV headers must be nonempty and unique")
    if not predictors or len(predictors) != len(set(predictors)):
        raise ValueError("Clinical predictor names must be nonempty and unique")
    if set(predictors) - {*SHARED_CLINICAL, "BMI"}:
        raise ValueError("Use the four shared clinical predictors and optionally BMI")
    columns = ["patient_id", "y", *predictors]
    if set(columns) - set(header):
        raise ValueError(f"Missing clinical columns: {sorted(set(columns) - set(header))}")
    frame = pd.read_csv(
        path, dtype={"patient_id": str}, keep_default_na=False, float_precision="round_trip"
    )[columns]
    ids = frame.patient_id
    if frame.empty or ids.duplicated().any() or not ids.map(
        lambda value: bool(re.fullmatch(r"[A-Za-z0-9_-]+", value))
    ).all():
        raise ValueError("Patient IDs must be unique, nonempty safe filename stems")
    for column in ["y", *predictors]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or nonfinite values in {column}; no imputation is performed")
    if not frame.y.isin([0, 1]).all() or frame.y.nunique() != 2:
        raise ValueError("y must contain both binary outcomes 0 and 1")
    frame["y"] = frame.y.astype(int)
    if (frame[predictors] <= 0).any().any():
        raise ValueError("Active clinical predictors must be positive")
    return frame


def load_vectors(cache: Path, patient_ids: list[str], *, external: bool) -> tuple[np.ndarray, dict]:
    manifest = cache / "extraction_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing completed extraction manifest: {manifest}")
    state = json.loads(manifest.read_text())
    if state.get("status") != "complete":
        raise ValueError(f"Extraction is not complete: {cache}")
    values, hashes = [], {}
    for pid in patient_ids:
        path = cache / f"{pid}.npz"
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["patient_id"].item()) != pid:
                raise ValueError(f"Cache patient ID mismatch: {path}")
            vector = np.asarray(saved["features"])
            if vector.shape != (CHANNELS * 3,) or not np.isfinite(vector).all():
                raise ValueError(f"Expected 960 finite whole-gland features: {path}")
            training = saved["encoder_training_patient"].item()
            if not isinstance(training, (bool, np.bool_)):
                raise ValueError(f"Encoder-membership flag must be Boolean: {path}")
            if external and training:
                raise ValueError(f"External case is marked as an encoder-training case: {path}")
            # Cache order: ch0 mean/max/SD, ch1 mean/max/SD, ... .
            # CSV order: all channel means, all maxima, all population SDs.
            values.append(vector.reshape(CHANNELS, 3).T.reshape(-1).astype(np.float64))
        hashes[pid] = sha256(path)
    return np.stack(values), {
        "extraction_manifest_sha256": sha256(manifest), "cache_sha256": hashes
    }


def read_outer_splits(path: Path, clinical: pd.DataFrame, folds: list[int]) -> list[dict]:
    records = json.loads(path.read_text())
    if not isinstance(records, list) or len(records) != 25:
        raise ValueError("Local repeated nested CV requires 25 ordered outer-split records")
    all_ids = set(clinical.patient_id)
    labels = dict(zip(clinical.patient_id, clinical.y))
    for index, record in enumerate(records):
        expected = {"outer_split": index, "repeat": index // 5, "fold": index % 5}
        for key, value in expected.items():
            if type(record.get(key)) is not int or record[key] != value:
                raise ValueError(f"Outer-split {key} differs from the ordered 5-by-5 structure")
        context = record.get("encoder_context")
        if type(context) is not int or context not in folds:
            raise ValueError("Every local outer split needs an explicit exported encoder_context")
        train, test = record["train_ids"], record["test_ids"]
        if not isinstance(train, list) or not isinstance(test, list):
            raise ValueError("Outer train_ids and test_ids must be lists")
        if len(train) != len(set(train)) or len(test) != len(set(test)):
            raise ValueError("Repeated patient ID within an outer partition")
        if not set(train).isdisjoint(test) or set(train) | set(test) != all_ids:
            raise ValueError("Each outer split must partition the complete clinical cohort")
        if set(labels[pid] for pid in test) != {0, 1}:
            raise ValueError("Every outer test fold must contain both outcome classes")
        if min(sum(labels[pid] == label for pid in train) for label in (0, 1)) < 5:
            raise ValueError("Each outer training class needs at least five cases for inner CV")
    for repeat in range(5):
        rows = records[repeat * 5:(repeat + 1) * 5]
        held_out = [pid for record in rows for pid in record["test_ids"]]
        if len(held_out) != len(all_ids) or set(held_out) != all_ids:
            raise ValueError("Each patient must be held out once in each repetition")
        for label in (0, 1):
            counts = [sum(labels[pid] == label for pid in row["test_ids"]) for row in rows]
            if max(counts) - min(counts) > 1:
                raise ValueError("Outer partitions must be outcome-stratified")
    return records


def assemble(args: argparse.Namespace) -> None:
    clinical = read_clinical(args.clinical, args.clinical_features)
    folds = args.encoder_folds
    if len(folds) != len(set(folds)) or any(f < 0 for f in folds):
        raise ValueError("Encoder folds must be unique nonnegative integers")
    if args.public_encoder_mean and len(folds) != 5:
        raise ValueError("Public positional-mean mode requires exactly five distinct encoder folds")
    required_clinical = set(SHARED_CLINICAL) | (set() if args.public_encoder_mean else {"BMI"})
    if set(args.clinical_features) != required_clinical:
        raise ValueError("Use all five local clinical predictors or exactly the four public predictors")
    if args.public_encoder_mean:
        if args.outer_splits is not None:
            raise ValueError("Public positional-mean assembly does not accept --outer-splits")
        outer_splits = None
    else:
        if args.outer_splits is None:
            raise ValueError("Local assembly requires the private 25-record --outer-splits file")
        outer_splits = read_outer_splits(args.outer_splits, clinical, folds)
    if len(args.modalities) != len(set(args.modalities)):
        raise ValueError("Modalities must be unique")
    if args.public_encoder_mean and "T2_DWI-ADC_DCE" in args.modalities:
        raise ValueError("The public positional-mean workflow has no DCE inputs")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing assemblies are never replaced")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}_", dir=output.parent))
    evidence, features_by_encoder = {}, {}
    public_vectors = {modality: [] for modality in args.modalities}
    try:
        clinical.to_csv(temporary / "original_clinical.csv", index=False, float_format="%.17g")
        for fold in folds:
            features = {}
            for modality in args.modalities:
                cache = args.cache_root / modality / f"outer_{fold:03d}"
                values, provenance = load_vectors(
                    cache, clinical.patient_id.tolist(), external=args.public_encoder_mean
                )
                names = [
                    f"{modality}_bottleneck_{stat}_channel_{channel:03d}"
                    for stat in ("avg", "max", "std") for channel in range(CHANNELS)
                ]
                evidence[f"{modality}/outer_{fold:03d}"] = provenance
                if args.public_encoder_mean:
                    public_vectors[modality].append(values)
                    continue
                frame = pd.DataFrame(values, columns=names)
                frame.insert(0, "y", clinical.y.to_numpy())
                frame.insert(0, "patient_id", clinical.patient_id.to_numpy())
                relative = Path("tables") / f"outer_{fold:03d}" / f"{modality}.csv"
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(target, index=False, float_format="%.17g")
                features[modality] = str(relative)
            features_by_encoder[fold] = features
        if args.public_encoder_mean:
            for modality, vectors in public_vectors.items():
                # Match the saved analysis: patients x encoders x positions,
                # converted to float64 before taking the equal encoder mean.
                values = np.stack(vectors, axis=1).astype(np.float64).mean(axis=1)
                names = [f"{modality}_bottleneck_{stat}_channel_{channel:03d}"
                         for stat in ("avg", "max", "std") for channel in range(CHANNELS)]
                frame = pd.DataFrame(values, columns=names)
                frame.insert(0, "y", clinical.y.to_numpy())
                frame.insert(0, "patient_id", clinical.patient_id.to_numpy())
                frame.to_csv(temporary / f"{modality}.csv", index=False, float_format="%.17g")
        else:
            routing = [{"outer_split": row["outer_split"],
                        "encoder_context": row["encoder_context"],
                        "features": features_by_encoder[row["encoder_context"]]}
                       for row in outer_splits]
            (temporary / "outer_feature_manifest.json").write_text(
                json.dumps({"schema_version": 1, "folds": routing}, indent=2) + "\n"
            )
        manifest = {
            "status": "complete", "n_patients": len(clinical),
            "clinical_features": args.clinical_features, "modalities": args.modalities,
            "encoder_folds": folds, "fixed_external_encoders": args.public_encoder_mean,
            "aggregation": ("equal arithmetic mean of five separately pooled 960-position vectors"
                            if args.public_encoder_mean else "separate encoder-specific tables"),
            "channel_interpretation": "Equal channel indices across independent encoders are unaligned learned signals",
            "clinical_sha256": sha256(args.clinical), "assembler_sha256": sha256(Path(__file__)),
            "outer_splits_sha256": sha256(args.outer_splits) if outer_splits is not None else None,
            "feature_order": "mean channels 000-319, max channels 000-319, population SD channels 000-319",
            "imputation": False, "sources": evidence,
        }
        (temporary / "assembly_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists():
            raise FileExistsError("Output directory appeared during assembly")
        os.rename(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(json.dumps({"status": "complete", "patients": len(clinical), "output": str(output)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clinical-features", nargs="+", default=[*SHARED_CLINICAL, "BMI"])
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    parser.add_argument("--encoder-folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--public-encoder-mean", action="store_true",
                        help="Export the equal positional mean of exactly five fixed public encoders")
    parser.add_argument("--outer-splits", type=Path,
                        help="Local-only private 25-record partitions with explicit encoder_context")
    args = parser.parse_args()
    assemble(args)


if __name__ == "__main__":
    main()
