"""Prepare and run the supplied cohort-specific classifier-development engines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "validate", "train", "verify"))
    parser.add_argument("--cohort", choices=("local", "pi-cai"), help="Required for prepare")
    parser.add_argument("--inputs", type=Path, help="Prepare: private feature-table directory")
    parser.add_argument("--run", type=Path, required=True, help="New preparation or existing frozen run")
    parser.add_argument("--split-file", type=Path, help="Prepare: private 25-split patient partition JSON")
    parser.add_argument("--outer-feature-manifest", type=Path, help="Prepare local: private 25-record feature manifest")
    parser.add_argument("--provenance-manifest", type=Path, help="Prepare: private source/cohort/encoder provenance JSON")
    parser.add_argument("--workers", type=int, default=5, help="Train: parallel outer jobs")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "prepare":
        if args.cohort is None or args.inputs is None:
            parser.error("prepare requires --cohort and --inputs")
        root = Path(__file__).resolve().parent
        profile_name = "local.json" if args.cohort == "local" else "pi_cai.json"
        profile = json.loads((root / "configurations" / profile_name).read_text())
        if (profile.get("schema_version") != 1 or profile.get("imputation") is not False or profile.get("class_weighting") != "none"
                or profile.get("sample_weight_used") is not False
                or tuple(profile.get(k) for k in ("outer_folds", "outer_repeats", "inner_folds", "inner_repeats")) != (5, 5, 5, 1)):
            parser.error("Unsupported cohort configuration")
        if profile["split_file_required"] and args.split_file is None:
            parser.error("local preparation requires encoder-compatible --split-file")
        if profile["outer_feature_manifest_required"] and args.outer_feature_manifest is None:
            parser.error("local preparation requires --outer-feature-manifest")
        if args.cohort == "pi-cai" and args.outer_feature_manifest is not None:
            parser.error("the PI-CAI profile uses fixed feature tables without an outer feature manifest")
        engine = (root / profile["engine"]).resolve()
        if not engine.is_relative_to(root) or not engine.is_file():
            parser.error("Configured classifier engine is unavailable")
        command = [sys.executable, str(engine), "prepare", "--inputs", str(args.inputs.resolve()),
                   "--run", str(args.run.resolve()), "--clinical-features", *profile["clinical_features"],
                   "--imaging-modalities", *profile["imaging_modalities"],
                   "--analysis-label", profile["analysis_label"]]
        if args.split_file is not None:
            command += ["--split-file", str(args.split_file.resolve())]
        if args.outer_feature_manifest is not None:
            command += ["--outer-feature-manifest", str(args.outer_feature_manifest.resolve())]
        if args.provenance_manifest is not None:
            command += ["--provenance-manifest", str(args.provenance_manifest.resolve())]
    else:
        if any(value is not None for value in (args.cohort, args.inputs, args.split_file, args.outer_feature_manifest, args.provenance_manifest)):
            parser.error("cohort and input options apply only to prepare; later commands use the frozen run")
        engine = args.run.resolve() / "code" / "prediction_model.py"
        if not engine.is_file():
            parser.error("No frozen run script found; prepare this run first")
        command = [sys.executable, str(engine), args.command, "--run", str(args.run.resolve())]
        if args.command == "train":
            command += ["--workers", str(args.workers)]
    result = subprocess.run(command, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
