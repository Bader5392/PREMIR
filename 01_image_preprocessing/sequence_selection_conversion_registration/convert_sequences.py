"""Select MRI series and convert them from DICOM to NIfTI."""

from __future__ import annotations


# Sequence

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from collections import defaultdict

try:
    import pydicom
except ImportError:
    pydicom = None


def sequence_parse_args():
    parser = argparse.ArgumentParser(
        description="Scan a folder for targeted DICOM series, including DWI/ADC, and convert them to NIfTI."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Input folder to scan (defaults to current working directory)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output folder for exported DICOM (defaults to ./Targeted_DICOM under CWD)",
    )
    parser.add_argument(
        "--nifti",
        "-n",
        type=str,
        default=None,
        help="Output folder for NIfTI files (defaults to ./Targeted_Sequences_NIFTI under CWD)",
    )
    return parser.parse_args()


def sequence_extract_case_suffix(path: str) -> str:
    current = os.path.abspath(path)
    while True:
        folder_name = os.path.basename(current.rstrip(os.sep))
        matches = re.findall(r"\d+", folder_name)
        if matches:
            return f"_{matches[-1]}"

        parent = os.path.dirname(current)
        if parent == current:
            return ""
        current = parent


CASE_SUFFIX = ""

sequence_TARGETS = {
    "T2_AXIAL": {
        "contains_all": ["t2", "tse", "tra"],
        "exclude": [
            "cor",
            "sag",
            "adc",
            "diff",
            "dwi",
            " localizer",
            "posdisp",
            "csi3d",
            "nicht",
            "angulieren",
        ],
    },
    "DWI": {
        "contains_any": ["trace", "tracew", "dwi", "diff", "diffusion", "calc"],
        "exclude": ["adc", "tensor", "fa", "colfa", "zoomit"],
    },
    "ADC": {
        "contains_all": ["adc"],
        "exclude": ["bval", "zoomit", "calc"],
    },
    "T1_TRA": {
        "contains_all": ["t1", "tra"],
        "exclude": ["vibe", "dyn", "dce", "lymph-nodes"],
    },
    "DCE": {
        "contains_all": ["vibe", "dyn"],
        "exclude": ["dixon", "sub", "tse", "t2", "zoom"],
    },
    "Early_Enhancement": {
        "contains_any": ["arterial"],
        "exclude": ["sub", "mip", "range"],
    },
    "Peak_Enhancement": {
        "contains_any": ["venous"],
        "exclude": ["sub", "mip", "range", "art"],
    },
}


def sequence_matches_target(key: str, rule: dict) -> bool:
    series_key = (key or "").lower().strip()
    contains_all = [token.lower() for token in rule.get("contains_all", []) if token]
    contains_any = [token.lower() for token in rule.get("contains_any", []) if token]
    exclude = [token.lower() for token in rule.get("exclude", []) if token]

    if contains_all and not all(token in series_key for token in contains_all):
        return False
    if contains_any and not any(token in series_key for token in contains_any):
        return False
    if any(token in series_key for token in exclude):
        return False
    return bool(contains_all or contains_any)


def sequence_extract_sequence_tokens(sequence_name: str) -> list[str]:
    seq = (sequence_name or "").lower().strip()
    seq = re.sub(r"^[^a-z0-9]*", "", seq)
    seq = re.sub(r"^ep[0-9]*[_-]*", "", seq)
    seq = re.sub(r"t$", "", seq).strip("_- ")
    return [seq] if seq else []


def sequence_extract_series_name_tokens(files) -> tuple[str, ...]:
    for fpath, _ in files[:10]:
        try:
            dcm = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
        except Exception:
            continue

        tokens = sequence_extract_sequence_tokens(
            getattr(dcm, "SequenceName", "") or ""
        )
        if tokens:
            return tuple(tokens)

    return ()


def sequence_should_skip_export(matched: str, sequence_tokens: tuple[str, ...]) -> bool:
    return matched == "DWI" and any(token == "b0" for token in sequence_tokens)


def sequence_build_output_name(
    matched: str, sequence_tokens: tuple[str, ...], occurrence: int
) -> str:
    parts = [matched]
    parts.extend(sequence_tokens)
    if CASE_SUFFIX:
        parts.append(CASE_SUFFIX.lstrip("_"))
    if occurrence > 1:
        parts.append(f"s{occurrence:02d}")
    return "_".join(parts)


def _discover_series(input_dir: str):
    print(f"[INFO] Scanning input folder: {input_dir}")
    series_dict = defaultdict(list)

    for root, _, files in os.walk(input_dir):
        for filename in files:
            fpath = os.path.join(root, filename)
            try:
                dcm = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
                series_uid = dcm.SeriesInstanceUID
                desc = getattr(dcm, "SeriesDescription", "").lower()
                proto = getattr(dcm, "ProtocolName", "").lower()
                key = (desc + " " + proto).strip()
                series_dict[series_uid].append((fpath, key))
            except Exception as exc:
                print("[WARN] Skipping (not a valid DICOM?):", fpath, exc)

    print("\n--- Found Series ---")
    for uid, files in series_dict.items():
        if not files:
            continue
        _, key = files[0]
        print(f"{uid} | {key} | {len(files)} slices")

    return series_dict


def _convert_series(output_name: str, source_dir: str, nifti_dir: str):
    """Run conversion and require a new or updated NIfTI for this series."""
    destination = Path(nifti_dir)
    destination.mkdir(parents=True, exist_ok=True)

    def outputs():
        return {
            path: (path.stat().st_mtime_ns, path.stat().st_size)
            for path in destination.glob(output_name + "*")
            if path.is_file() and path.name.endswith((".nii", ".nii.gz"))
        }

    before = outputs()
    subprocess.run(
        [
            "dcm2niix",
            "-z",
            "y",
            "-m",
            "y",
            "-v",
            "n",
            "-f",
            output_name,
            "-o",
            str(destination),
            str(source_dir),
        ],
        check=True,
    )
    produced = [path for path, stamp in outputs().items() if before.get(path) != stamp]
    if not produced:
        raise RuntimeError(f"Conversion produced no new NIfTI files for {output_name}")
    print(f"[NIFTI] Converted {output_name}: {len(produced)} file(s) in {destination}")
    return produced


def _export_targeted_sequences(series_dict):
    converted = 0
    dce_series_counter = 0
    name_counts = defaultdict(int)

    for _, files in series_dict.items():
        if not files:
            continue

        _, key = files[0]
        matched = next(
            (
                name
                for name, rule in sequence_TARGETS.items()
                if sequence_matches_target(key, rule)
            ),
            None,
        )

        if not matched:
            print(f"[SKIP] Ignoring series: {key}")
            continue

        sequence_tokens = (
            sequence_extract_series_name_tokens(files)
            if matched in {"DWI", "ADC"}
            else ()
        )
        if sequence_should_skip_export(matched, sequence_tokens):
            print(f"[SKIP] Ignoring {matched} series with b0 only: {key}")
            continue

        if matched == "DCE":
            dce_series_counter += 1
            output_name = f"DCE_s{dce_series_counter:02d}"
            out_dir = os.path.join(EXPORT_DIR, output_name)
            os.makedirs(out_dir, exist_ok=True)
            print(f"[OK] Exporting {matched} -> {len(files)} DICOMs as {output_name}")
            for fpath, _ in files:
                shutil.copy2(fpath, out_dir)
            _convert_series(output_name, out_dir, os.path.join(NIFTI_DIR, "DCE"))
            converted += 1
            continue

        name_key = (matched, sequence_tokens)
        name_counts[name_key] += 1
        output_name = sequence_build_output_name(
            matched, sequence_tokens, name_counts[name_key]
        )
        out_dir = os.path.join(EXPORT_DIR, output_name)
        os.makedirs(out_dir, exist_ok=True)
        label = " ".join([matched, *sequence_tokens]).strip()
        print(f"[OK] Exporting {label} -> {len(files)} DICOMs as {output_name}")
        for fpath, _ in files:
            shutil.copy2(fpath, out_dir)
        _convert_series(output_name, out_dir, NIFTI_DIR)
        converted += 1
    if converted == 0:
        raise ValueError(
            "No matching MRI series were found; check the input and selection rules"
        )


def sequence_main():
    global INPUT_DIR, EXPORT_DIR, NIFTI_DIR, CASE_SUFFIX
    ARGS = sequence_parse_args()

    BASE_DIR = os.getcwd()
    INPUT_DIR = ARGS.input if ARGS.input else BASE_DIR
    EXPORT_DIR = (
        ARGS.output if ARGS.output else os.path.join(BASE_DIR, "Targeted_DICOM")
    )
    NIFTI_DIR = (
        ARGS.nifti
        if ARGS.nifti
        else os.path.join(
            os.path.dirname(os.path.abspath(EXPORT_DIR)),
            "Targeted_Sequences_NIFTI",
        )
    )

    os.makedirs(EXPORT_DIR, exist_ok=True)
    os.makedirs(NIFTI_DIR, exist_ok=True)

    CASE_SUFFIX = sequence_extract_case_suffix(INPUT_DIR)
    if pydicom is None:
        raise ImportError("Install pydicom before extracting DICOM series.")
    if shutil.which("dcm2niix") is None:
        raise FileNotFoundError("dcm2niix must be installed and available on PATH.")
    series_dict = _discover_series(INPUT_DIR)
    _export_targeted_sequences(series_dict)
    print(f"\n[OK] Conversion complete. NIfTI output is in: {NIFTI_DIR}")


# Diffusion


try:
    import pydicom
except ImportError:
    pydicom = None


def require_dependencies():
    if pydicom is None:
        raise ImportError("Install pydicom before extracting DICOM series.")
    if shutil.which("dcm2niix") is None:
        raise FileNotFoundError("dcm2niix must be installed and available on PATH.")


diffusion_TARGETS = {
    "DWI": {
        "contains_any": ["trace", "tracew", "dwi", "diff", "diffusion", "calc"],
        "exclude": ["adc", "tensor", "fa", "colfa", "zoomit"],
    },
    "ADC": {"contains_all": ["adc"], "exclude": ["bval", "zoomit", "calc"]},
}


def diffusion_parse_args():
    p = argparse.ArgumentParser(
        description="Scan a folder for DWI/ADC DICOM series, export all matching b-value variants, and convert them to NIfTI with the b-value added to the filename when available."
    )
    p.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Input folder to scan (defaults to current working directory)",
    )
    p.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output folder for exported DICOM (defaults to ./Targeted_DICOM under CWD)",
    )
    p.add_argument(
        "--nifti",
        "-n",
        type=str,
        default=None,
        help="Output folder for NIfTI files (defaults to ./Targeted_Sequences_NIFTI under CWD)",
    )
    return p.parse_args()


def diffusion_extract_case_suffix(path: str) -> str:
    current = os.path.abspath(path)
    while True:
        folder_name = os.path.basename(current.rstrip(os.sep))
        matches = re.findall(r"\d+", folder_name)
        if matches:
            return f"_{matches[-1]}"

        parent = os.path.dirname(current)
        if parent == current:
            return ""
        current = parent


def diffusion_matches_target(key: str, rule: dict) -> bool:
    s = (key or "").lower().strip()
    contains_all = [token.lower() for token in rule.get("contains_all", []) if token]
    contains_any = [token.lower() for token in rule.get("contains_any", []) if token]
    exclude = [token.lower() for token in rule.get("exclude", []) if token]

    if contains_all and not all(token in s for token in contains_all):
        return False
    if contains_any and not any(token in s for token in contains_any):
        return False
    if any(token in s for token in exclude):
        return False
    return bool(contains_all or contains_any)


def diffusion_extract_sequence_tokens(sequence_name: str, matched: str):
    """Extract filename tokens from SequenceName only by stripping the leading ep prefix and trailing t."""
    seq = (sequence_name or "").lower()
    seq = seq.strip()
    seq = re.sub(r"^[^a-z0-9]*", "", seq)
    seq = re.sub(r"^ep[0-9]*[_-]*", "", seq)
    seq = re.sub(r"t$", "", seq).strip("_- ")
    if not seq:
        return []
    return [seq]


def diffusion_extract_series_name_tokens(files, matched: str):
    """Read SequenceName from the series and turn it into output filename tokens."""
    for fpath, _ in files[:10]:
        try:
            dcm = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
        except Exception:
            continue

        sequence_name = getattr(dcm, "SequenceName", "") or ""
        tokens = diffusion_extract_sequence_tokens(sequence_name, matched)
        if tokens:
            return tokens

    return []


def diffusion_should_skip_export(matched: str, sequence_tokens) -> bool:
    return False


def diffusion_build_output_name(
    matched: str, case_suffix: str, sequence_tokens, occurrence: int
) -> str:
    parts = [matched]
    parts.extend(sequence_tokens)
    if case_suffix:
        parts.append(case_suffix.lstrip("_"))
    if occurrence > 1:
        parts.append(f"s{occurrence:02d}")
    return "_".join(parts)


def diffusion_main():
    ARGS = diffusion_parse_args()
    require_dependencies()
    BASE_DIR = os.getcwd()
    INPUT_DIR = ARGS.input if ARGS.input else BASE_DIR
    EXPORT_DIR = (
        ARGS.output if ARGS.output else os.path.join(BASE_DIR, "Targeted_DICOM")
    )
    NIFTI_DIR = (
        ARGS.nifti
        if ARGS.nifti
        else os.path.join(
            os.path.dirname(os.path.abspath(EXPORT_DIR)), "Targeted_Sequences_NIFTI"
        )
    )
    if not os.path.isdir(INPUT_DIR):
        raise NotADirectoryError(INPUT_DIR)
    os.makedirs(EXPORT_DIR, exist_ok=True)
    os.makedirs(NIFTI_DIR, exist_ok=True)
    CASE_SUFFIX = diffusion_extract_case_suffix(INPUT_DIR)
    print(f"[INFO] Scanning input folder: {INPUT_DIR}")

    series_dict = defaultdict(list)
    for root, _, files in os.walk(INPUT_DIR):
        for f in files:
            fpath = os.path.join(root, f)
            try:
                dcm = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
                series_uid = dcm.SeriesInstanceUID
                desc = getattr(dcm, "SeriesDescription", "").lower()
                proto = getattr(dcm, "ProtocolName", "").lower()
                key = (desc + " " + proto).strip()
                series_dict[series_uid].append((fpath, key))
            except Exception as e:
                print("[WARN] Skipping (not a valid DICOM?):", fpath, e)

    print("\n--- Found Series ---")
    for uid, files in series_dict.items():
        if not files:
            continue
        _, key = files[0]
        print(f"{uid} | {key} | {len(files)} slices")

    # Export and convert each matching diffusion series.
    converted = 0
    name_counts = defaultdict(int)

    for uid, files in series_dict.items():
        if not files:
            continue
        _, key = files[0]
        matched = None
        for outname, rule in diffusion_TARGETS.items():
            if diffusion_matches_target(key, rule):
                matched = outname
                break

        if not matched:
            print(f"[SKIP] Ignoring series: {key}")
            continue

        sequence_tokens = tuple(diffusion_extract_series_name_tokens(files, matched))
        if diffusion_should_skip_export(matched, sequence_tokens):
            print(f"[SKIP] Ignoring {matched} series with b0 only: {key}")
            continue
        name_key = (matched, sequence_tokens)
        name_counts[name_key] += 1
        output_name = diffusion_build_output_name(
            matched, CASE_SUFFIX, sequence_tokens, name_counts[name_key]
        )
        out_dir = os.path.join(EXPORT_DIR, output_name)
        os.makedirs(out_dir, exist_ok=True)
        label = " ".join([matched, *sequence_tokens]).strip()
        print(f"[OK] Exporting {label} -> {len(files)} DICOMs as {output_name}")
        for fpath, _ in files:
            shutil.copy2(fpath, out_dir)
        _convert_series(output_name, out_dir, NIFTI_DIR)
        converted += 1
        continue
    if converted == 0:
        raise ValueError(
            "No matching diffusion series were found; check the input and selection rules"
        )
    print(f"[OK] Conversion complete: {NIFTI_DIR}")


def main(argv=None):
    """Run one processing step; use STEP --help for its inputs and options."""
    import sys

    parser = argparse.ArgumentParser(
        description="Select MRI series and convert them from DICOM to NIfTI."
    )
    parser.add_argument("step", choices=["sequences", "diffusion"])
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="Arguments for the selected step"
    )
    args = parser.parse_args(argv)
    actions = {"sequences": sequence_main, "diffusion": diffusion_main}
    previous = sys.argv
    try:
        sys.argv = [previous[0] + " " + args.step, *args.options]
        return actions[args.step]()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    raise SystemExit(main())
