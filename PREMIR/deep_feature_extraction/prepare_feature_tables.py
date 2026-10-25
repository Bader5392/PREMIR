"""Assemble the seven study feature tables using original held-out encoder assignments."""

from __future__ import annotations


# Tables

import argparse
import csv
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import hashlib
import json
import re


def read_table(path: Path, delimiter: str = ",") -> pd.DataFrame:
    """Read identifiers as literal strings and reject ambiguous CSV headers."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter=delimiter), [])
    if (
        not header
        or len(header) != len(set(header))
        or any(not name.strip() for name in header)
    ):
        raise ValueError("CSV column names must be nonempty and unique")
    return pd.read_csv(
        path,
        sep=delimiter,
        dtype={"patient_id": str},
        keep_default_na=False,
        float_precision="round_trip",
    )


def validate_table(
    frame: pd.DataFrame, *, require_outcome: bool = False, allow_missing: bool = False
) -> pd.DataFrame:
    """Validate a copy; caller-owned frames are never changed."""
    if not len(frame) or frame.columns.duplicated().any():
        raise ValueError("Tables must have rows and unique column names")
    if "patient_id" not in frame:
        raise ValueError("Every table requires patient_id")
    result = frame.copy(deep=True).reset_index(drop=True)
    ids = result.patient_id
    if ids.isna().any() or not ids.map(lambda value: isinstance(value, str)).all():
        raise ValueError("patient_id must contain nonmissing string identifiers")
    if (
        ids.str.strip().eq("").any()
        or not ids.eq(ids.str.strip()).all()
        or ids.duplicated().any()
    ):
        raise ValueError(
            "patient_id must be unique and nonblank, without surrounding whitespace"
        )
    if require_outcome and "y" not in result:
        raise ValueError("The reference table requires binary y")
    for name in result.columns.drop("patient_id"):
        result[name] = pd.to_numeric(result[name].replace("", np.nan), errors="raise")
        values = result[name].to_numpy(dtype=float)
        if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
            raise ValueError(
                "Predictors must be finite; missing values require explicit permission"
            )
    if "y" in result:
        if not result.y.isin([0, 1]).all() or result.y.nunique() != 2:
            raise ValueError("y must contain both nonmissing binary outcomes 0 and 1")
        result["y"] = result.y.astype(int)
    return result


def join_tables(
    reference: pd.DataFrame, tables: list[pd.DataFrame], *, allow_missing: bool = False
) -> pd.DataFrame:
    """Perform strict one-to-one joins without silently dropping any records."""
    result = validate_table(
        reference, require_outcome=True, allow_missing=allow_missing
    )
    ids = result.patient_id.tolist()
    for frame in tables:
        incoming = validate_table(frame, allow_missing=allow_missing)
        if set(incoming.patient_id) != set(ids):
            raise ValueError("Patient identifier sets differ; no rows were joined")
        aligned = incoming.set_index("patient_id").loc[ids].reset_index()
        if "y" in aligned and not np.array_equal(
            aligned.y.to_numpy(), result.y.to_numpy()
        ):
            raise ValueError("Outcomes disagree after identifier alignment")
        predictors = aligned.columns.drop(["patient_id", "y"], errors="ignore")
        if not len(predictors):
            raise ValueError("An added table contains no predictor columns")
        if set(predictors) & set(result.columns):
            raise ValueError(
                "Predictor names overlap; use explicit modality/statistic prefixes"
            )
        result = pd.concat([result, aligned[predictors]], axis=1)
    return result


def write_table(frame: pd.DataFrame, output: Path, *, overwrite: bool = False) -> None:
    """Write a full-precision CSV after all input checks succeed."""
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(
            "Output exists; choose a new path or explicitly allow overwrite"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".tmp",
            dir=output.parent,
            encoding="utf-8",
            newline="",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            frame.to_csv(stream, index=False, float_format="%.17g")
        if not overwrite and output.exists():
            raise FileExistsError("Output appeared while preparing the table")
        os.replace(temporary_name, output)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


# Assembly


MODALITIES = ("T2", "T2_DWI-ADC", "T2_DWI-ADC_DCE")
CLINICAL = (
    "Age",
    "PSA_Total",
    "Prostate_Volume",
    "PSA_Density",
    "Weight_(Kg)",
    "Height_(cm)",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistic_blocks(vector: np.ndarray, channels: int = 320) -> np.ndarray:
    """Convert [ch0 mean,max,std; ch1 ...] to mean/max/std channel blocks."""
    if vector.shape != (channels * 3,) or not np.isfinite(vector).all():
        raise ValueError(
            "Cache features must contain the expected finite channel/statistic vector"
        )
    return vector.reshape(channels, 3).T.reshape(-1).astype(np.float64)


def validate_assignments(
    assignments: pd.DataFrame, patient_ids: list[str]
) -> pd.DataFrame:
    required = {"patient_id", "source_id", "encoder_fold"}
    if assignments.columns.duplicated().any() or set(assignments.columns) != required:
        raise ValueError(
            "Assignments require exactly patient_id,source_id,encoder_fold"
        )
    result = assignments.copy()
    for column in ("patient_id", "source_id"):
        if result[column].isna().any() or result[column].duplicated().any():
            raise ValueError(
                "Each patient and source identifier must occur exactly once"
            )
        if (
            not result[column]
            .map(
                lambda value: isinstance(value, str)
                and bool(value.strip())
                and value == value.strip()
            )
            .all()
        ):
            raise ValueError("Assignments require nonblank literal identifiers")
    if not result.source_id.map(
        lambda value: bool(re.fullmatch(r"[A-Za-z0-9_-]+", value))
    ).all():
        raise ValueError("source_id must be a safe cache filename stem")
    if set(result.patient_id) != set(patient_ids):
        raise ValueError("Assignments and clinical identifier sets differ")
    folds = pd.to_numeric(result.encoder_fold, errors="raise").to_numpy(dtype=float)
    if (
        not np.isfinite(folds).all()
        or (folds < 0).any()
        or not np.equal(folds, np.floor(folds)).all()
    ):
        raise ValueError("encoder_fold must contain nonnegative integers")
    result["encoder_fold"] = folds.astype(int)
    return result.set_index("patient_id").loc[patient_ids].reset_index()


def assemble(
    clinical: pd.DataFrame,
    assignments: pd.DataFrame,
    cache_root: Path,
    *,
    allow_missing_clinical: bool = False,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    clinical = validate_table(
        clinical, require_outcome=True, allow_missing=allow_missing_clinical
    )
    if set(clinical.columns) != {"patient_id", "y", *CLINICAL}:
        raise ValueError(
            "Clinical table must contain patient_id, y and the six study clinical predictors"
        )
    clinical = clinical[["patient_id", "y", *CLINICAL]]
    assignments = validate_assignments(assignments, clinical.patient_id.tolist())
    tables = {"Clinical_Only": clinical}
    provenance = []
    for modality in MODALITIES:
        values = []
        for record in assignments.itertuples(index=False):
            cache = (
                Path(cache_root)
                / modality
                / f"outer_{record.encoder_fold:03d}"
                / f"{record.source_id}.npz"
            )
            with np.load(cache, allow_pickle=False) as saved:
                if str(saved["patient_id"].item()) != record.source_id:
                    raise ValueError("Cache source identifier differs from assignment")
                training = saved["encoder_training_patient"].item()
                if not isinstance(training, (bool, np.bool_)) or training:
                    raise ValueError(
                        "Each selected cache must explicitly identify an encoder-held-out record"
                    )
                values.append(statistic_blocks(saved["features"]))
            provenance.append(
                {
                    "modality": modality,
                    "encoder_fold": int(record.encoder_fold),
                    "cache_sha256": digest(cache),
                }
            )
        names = [
            f"{modality}_bottleneck_{stat}_channel_{channel:03d}"
            for stat in ("avg", "max", "std")
            for channel in range(320)
        ]
        deep = pd.DataFrame(np.stack(values), columns=names)
        deep.insert(0, "patient_id", clinical.patient_id)
        tables[modality] = join_tables(clinical[["patient_id", "y"]], [deep])
        tables[modality + "_Clinical"] = join_tables(
            clinical, [deep], allow_missing=allow_missing_clinical
        )
    return tables, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for seven canonical modality CSVs and an assembly manifest.",
    )
    parser.add_argument("--allow-missing-clinical", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new directory")
    with args.assignments.open(encoding="utf-8-sig", newline="") as stream:
        import csv

        header = next(csv.reader(stream), [])
    if len(header) != len(set(header)):
        parser.error("Duplicate assignment column names")
    assignments = pd.read_csv(
        args.assignments,
        dtype={"patient_id": str, "source_id": str},
        keep_default_na=False,
    )
    tables, cache_records = assemble(
        read_table(args.clinical),
        assignments,
        args.cache_root,
        allow_missing_clinical=args.allow_missing_clinical,
    )
    args.output.mkdir(parents=True)
    for modality, table in tables.items():
        write_table(table, args.output / f"{modality}.csv")
    manifest = {
        "representation": "fixed_original_held_out_encoder_vectors",
        "feature_order": "avg channels 0..319; max channels 0..319; population std channels 0..319",
        "clinical_sha256": digest(args.clinical),
        "assignments_sha256": digest(args.assignments),
        "clinical_missing_allowed": args.allow_missing_clinical,
        "source_cache_sha256": cache_records,
        "outputs": {
            name: {
                "sha256": digest(args.output / f"{name}.csv"),
                "rows": len(table),
                "predictors": table.shape[1] - 2,
            }
            for name, table in tables.items()
        },
        "limitation": "Encoder reuse is fixed before downstream CV; cache flags do not resolve source duplication or patient ownership.",
    }
    (args.output / "assembly_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"Wrote {len(tables)} modality tables to {args.output}")


if __name__ == "__main__":
    main()
