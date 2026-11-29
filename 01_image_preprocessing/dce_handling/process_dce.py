"""Extract DCE series and calculate early and peak signal maps."""

from __future__ import annotations


# Dicom

import argparse
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

try:
    import pydicom
except ImportError:
    pydicom = None

DCE_RULE = {
    "contains_any": [
        "dyn",
    ],
    "exclude": ["dixon", "sub"],
}


def dicom_parse_args():
    parser = argparse.ArgumentParser(
        description="Scan a folder for DCE DICOM series and export only those series."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Input folder to scan. Defaults to the current working directory.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output folder for extracted DCE DICOMs. Defaults to ./Extracted_DCE_DICOM under CWD.",
    )
    parser.add_argument(
        "--convert-to-nifti",
        action="store_true",
        help="After extraction, run dcm2niix on the extracted DICOM folder as-is.",
    )
    parser.add_argument(
        "--nifti-output",
        "-n",
        type=str,
        default=None,
        help="Output folder for NIfTI conversion. Defaults to ./Extracted_DCE_NIFTI under CWD.",
    )
    parser.add_argument(
        "--name",
        "-f",
        default="%p_%s",
        help="dcm2niix output naming pattern for optional conversion. Default: %%p_%%s",
    )
    return parser.parse_args()


def extract_case_suffix(path: str) -> str:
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


def matches_target(key: str, rule: dict) -> bool:
    s = (key or "").lower().strip()
    contains_any = [token.lower() for token in rule.get("contains_any", []) if token]
    exclude = [token.lower() for token in rule.get("exclude", []) if token]

    if contains_any and not any(token in s for token in contains_any):
        return False
    if any(token in s for token in exclude):
        return False
    return bool(contains_any)


def safe_text(value):
    return str(value).strip() if value is not None else ""


def dicom_main():
    ARGS = dicom_parse_args()
    if pydicom is None:
        raise ImportError("Install pydicom before extracting DICOM series.")

    BASE_DIR = os.getcwd()
    INPUT_DIR = ARGS.input if ARGS.input else BASE_DIR
    OUTPUT_DIR = (
        ARGS.output if ARGS.output else os.path.join(BASE_DIR, "Extracted_DCE_DICOM")
    )
    NIFTI_OUTPUT_DIR = (
        ARGS.nifti_output
        if ARGS.nifti_output
        else os.path.join(BASE_DIR, "Extracted_DCE_NIFTI")
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if ARGS.convert_to_nifti:
        os.makedirs(NIFTI_OUTPUT_DIR, exist_ok=True)

    CASE_SUFFIX = extract_case_suffix(INPUT_DIR)
    print(f"[INFO] Scanning input folder: {INPUT_DIR}")

    series_dict = defaultdict(list)
    series_meta = {}

    for root, _, files in os.walk(INPUT_DIR):
        for name in files:
            fpath = os.path.join(root, name)
            try:
                dcm = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
                series_uid = safe_text(getattr(dcm, "SeriesInstanceUID", ""))
                if not series_uid:
                    continue

                desc = safe_text(getattr(dcm, "SeriesDescription", "")).lower()
                proto = safe_text(getattr(dcm, "ProtocolName", "")).lower()
                key = (desc + " " + proto).strip()

                series_dict[series_uid].append(fpath)
                if series_uid not in series_meta:
                    series_meta[series_uid] = {
                        "key": key,
                        "description": desc,
                        "protocol": proto,
                    }
            except Exception as e:
                print(f"[WARN] Skipping (not a valid DICOM?): {fpath} {e}")

    print("\n--- Found Series ---")
    for uid, file_list in series_dict.items():
        meta = series_meta.get(uid, {})
        print(f"{uid} | {meta.get('key', '')} | {len(file_list)} slices")

    dce_counter = 0
    output_name = f"DCE{CASE_SUFFIX}" if CASE_SUFFIX else "DCE"
    flat_output_dir = os.path.join(OUTPUT_DIR, output_name)
    os.makedirs(flat_output_dir, exist_ok=True)
    series_exports = []

    for uid, file_list in series_dict.items():
        meta = series_meta.get(uid, {})
        key = meta.get("key", "")
        if not matches_target(key, DCE_RULE):
            continue

        dce_counter += 1
        series_slug = f"s{dce_counter:02d}"

        print(f"[OK] Exporting DCE series {series_slug} -> {len(file_list)} DICOMs")
        print(f"     key: {key}")
        print(f"     uid: {uid}")

        for fpath in file_list:
            out_name = f"{series_slug}_{os.path.basename(fpath)}"
            shutil.copy2(fpath, os.path.join(flat_output_dir, out_name))

        series_exports.append(
            {
                "slug": series_slug,
                "files": list(file_list),
            }
        )

    if dce_counter == 0:
        raise ValueError("No DCE series found; check the input and selection rules")
    else:
        print(f"\n[OK] Exported {dce_counter} DCE series to: {flat_output_dir}")
        if ARGS.convert_to_nifti:
            nifti_output_dir = os.path.join(NIFTI_OUTPUT_DIR, output_name)
            os.makedirs(nifti_output_dir, exist_ok=True)
            total_produced = 0
            for series_info in series_exports:
                series_slug = series_info["slug"]
                series_input_dir = os.path.join(flat_output_dir, series_slug)
                os.makedirs(series_input_dir, exist_ok=True)

                for fpath in series_info["files"]:
                    shutil.copy2(
                        fpath, os.path.join(series_input_dir, os.path.basename(fpath))
                    )

                name_pattern = (
                    ARGS.name.replace("%j", series_slug)
                    if "%j" in ARGS.name
                    else f"{series_slug}_{ARGS.name}"
                )

                before = {
                    path.name: (path.stat().st_mtime_ns, path.stat().st_size)
                    for path in Path(nifti_output_dir).iterdir()
                    if path.is_file()
                }
                try:
                    result = subprocess.run(
                        [
                            "dcm2niix",
                            "-z",
                            "y",
                            "-v",
                            "y",
                            "-f",
                            name_pattern,
                            "-o",
                            nifti_output_dir,
                            series_input_dir,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    produced = []
                    for fn in os.listdir(nifti_output_dir):
                        lf = fn.lower()
                        if (
                            lf.endswith(".nii") or lf.endswith(".nii.gz")
                        ) and series_slug.lower() in lf:
                            path = Path(nifti_output_dir) / fn
                            if before.get(fn) != (
                                path.stat().st_mtime_ns,
                                path.stat().st_size,
                            ):
                                produced.append(fn)

                    if result.stdout.strip():
                        print(result.stdout.strip())
                    if result.stderr.strip():
                        print(result.stderr.strip())

                    if produced:
                        total_produced += len(produced)
                        print(
                            f"[OK] Converted DCE series {series_slug} to NIfTI in: {nifti_output_dir}"
                        )
                        print(
                            f"[OK] Produced {len(produced)} NIfTI file(s) for {series_slug}."
                        )
                    else:
                        raise RuntimeError(
                            f"Conversion produced no NIfTI files for {series_slug}"
                        )
                except FileNotFoundError as error:
                    raise FileNotFoundError(
                        "dcm2niix must be installed and available on PATH"
                    ) from error
                except subprocess.CalledProcessError as error:
                    raise RuntimeError(
                        f"DCE conversion failed for {series_slug}: {error.stderr or error.stdout or error}"
                    ) from error

            if total_produced:
                print(f"[OK] Total NIfTI files produced: {total_produced}")


# Enhancement


_DEPENDENCY_ERROR = None
try:
    import nibabel as nib
    import numpy as np
    from nibabel.processing import resample_from_to
    from scipy.ndimage import gaussian_filter1d
except ImportError as exc:
    _DEPENDENCY_ERROR = exc


def load_nifti(path):
    img = nib.load(path)
    data = img.get_fdata()
    return img, data


def enhancement_parse_args():
    parser = argparse.ArgumentParser(
        description="Create DCE enhancement maps from a folder of 3D DCE phase NIfTIs."
    )
    parser.add_argument(
        "--dce-dir",
        required=True,
        help="Path to a folder containing one 3D NIfTI file per DCE phase/timepoint.",
    )
    parser.add_argument(
        "--mask",
        required=True,
        help="Path to a 3D prostate mask NIfTI file.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for generated enhancement maps.",
    )
    parser.add_argument(
        "--fixed-windows",
        action="store_true",
        help="Use fixed early/peak windows instead of dynamic windows from detected arrival/peak.",
    )
    parser.add_argument(
        "--baseline-n",
        type=int,
        default=3,
        help="Number of baseline frames at the start of the time series.",
    )
    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma applied to the prostate signal curve.",
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=2.0,
        help="Z-threshold above baseline for contrast arrival detection.",
    )
    parser.add_argument(
        "--fixed-early-start",
        type=int,
        default=4,
        help="Fixed early window start frame (inclusive).",
    )
    parser.add_argument(
        "--fixed-early-end",
        type=int,
        default=8,
        help="Fixed early window end frame (exclusive).",
    )
    parser.add_argument(
        "--fixed-peak-start",
        type=int,
        default=14,
        help="Fixed peak window start frame (inclusive).",
    )
    parser.add_argument(
        "--fixed-peak-end",
        type=int,
        default=18,
        help="Fixed peak window end frame (exclusive).",
    )
    return parser.parse_args()


def save_nifti(data, reference_img, out_path, dtype=None):
    if dtype is None:
        dtype = np.float32
    out_img = nib.Nifti1Image(
        data.astype(dtype), reference_img.affine, reference_img.header
    )
    nib.save(out_img, out_path)


def prepare_mask_for_dce(mask_path, dce_img, out_dir):
    mask_img = nib.load(mask_path)
    out_path = os.path.join(out_dir, "mask_DCE.nii.gz")

    same_shape = mask_img.shape == dce_img.shape[:3]
    same_affine = np.allclose(mask_img.affine, dce_img.affine)

    if same_shape and same_affine:
        mask_data = mask_img.get_fdata()
        out_img = nib.Nifti1Image(
            (mask_data > 0).astype(np.uint8), dce_img.affine, dce_img.header.copy()
        )
        nib.save(out_img, out_path)
        return out_path, out_img, out_img.get_fdata()

    resampled_mask = resample_from_to(
        mask_img, (dce_img.shape[:3], dce_img.affine), order=0
    )
    resampled_data = (resampled_mask.get_fdata() > 0.5).astype(np.uint8)
    out_img = nib.Nifti1Image(resampled_data, dce_img.affine, dce_img.header.copy())
    nib.save(out_img, out_path)
    return out_path, out_img, out_img.get_fdata()


def find_phase_files(dce_dir):
    dce_dir = Path(dce_dir)
    if not dce_dir.is_dir():
        raise FileNotFoundError(f"DCE directory not found: {dce_dir}")

    files = sorted([p for p in dce_dir.iterdir() if p.is_file() and _is_nifti_file(p)])
    if not files:
        raise FileNotFoundError(f"No NIfTI files found in {dce_dir}")
    return files


def _is_nifti_file(path):
    name = path.name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def extract_timepoint_key(path):
    name = Path(path).name
    patterns = [
        r"_t(\d+(?:\.\d+)?)s(?:\.nii(?:\.gz)?)?$",
        r"\bt(\d+(?:\.\d+)?)s\b",
        r"\btime[_-]?(\d+(?:\.\d+)?)\b",
        r"\bphase[_-]?(\d+(?:\.\d+)?)\b",
        r"_(\d+(?:\.\d+)?)s(?:\.nii(?:\.gz)?)?$",
    ]
    for pattern in patterns:
        match = re.search(pattern, name, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))

    numbers = re.findall(r"\d+(?:\.\d+)?", name)
    if numbers:
        return float(numbers[-1])

    raise ValueError(
        f"Could not extract a timepoint from filename '{name}'. "
        "Expected names containing tokens like t30s, time_30, phase_03, or a trailing number."
    )


def load_dce_series(dce_dir):
    phase_files = find_phase_files(dce_dir)
    ordered = sorted(phase_files, key=extract_timepoint_key)

    phase_imgs = []
    phase_arrays = []
    timepoints = []
    reference_shape = None
    reference_affine = None

    for phase_path in ordered:
        img, data = load_nifti(phase_path)
        if data.ndim != 3:
            raise ValueError(
                f"Expected 3D phase NIfTI, got {data.ndim}D for {phase_path}"
            )

        if reference_shape is None:
            reference_shape = data.shape
            reference_affine = img.affine
        else:
            if data.shape != reference_shape:
                raise ValueError(
                    f"Shape mismatch while stacking DCE phases: {phase_path} has {data.shape}, "
                    f"expected {reference_shape}"
                )
            if not np.allclose(img.affine, reference_affine):
                raise ValueError(
                    f"Affine mismatch while stacking DCE phases: {phase_path}"
                )

        phase_imgs.append(img)
        phase_arrays.append(data)
        timepoints.append(extract_timepoint_key(phase_path))

    # Build a time axis from individual 3D phase volumes for downstream processing.
    stacked = np.stack(phase_arrays, axis=3)
    reference_img = phase_imgs[0]
    return reference_img, stacked, list(zip([p.name for p in ordered], timepoints))


def moving_smooth(curve, sigma=1.0):
    return gaussian_filter1d(curve, sigma=sigma)


def compute_prostate_curve(dce_4d, mask_3d):
    """
    dce_4d shape: (X, Y, Z, T)
    mask_3d shape: (X, Y, Z)
    """
    if dce_4d.ndim != 4:
        raise ValueError(f"DCE must be 4D, got shape {dce_4d.shape}")
    if mask_3d.ndim != 3:
        raise ValueError(f"Mask must be 3D, got shape {mask_3d.shape}")
    if dce_4d.shape[:3] != mask_3d.shape:
        raise ValueError(
            f"Shape mismatch: DCE {dce_4d.shape[:3]} vs mask {mask_3d.shape}"
        )

    mask_bool = mask_3d > 0
    if mask_bool.sum() == 0:
        raise ValueError("Mask is empty.")

    T = dce_4d.shape[3]
    curve = np.zeros(T, dtype=np.float64)

    for t in range(T):
        frame = dce_4d[:, :, :, t]
        curve[t] = frame[mask_bool].mean()

    return curve


def detect_arrival(curve_smooth, baseline_n=3, z_threshold=2.0, require_rise=True):
    """
    Detect first sustained rise above baseline.
    """
    if len(curve_smooth) <= baseline_n + 2:
        raise ValueError("Curve too short for arrival detection.")

    baseline = curve_smooth[:baseline_n]
    baseline_mean = baseline.mean()
    baseline_sd = baseline.std()

    # Prevent division issues if baseline is extremely flat
    if baseline_sd < 1e-8:
        baseline_sd = 1e-8

    arrival = None
    for t in range(baseline_n, len(curve_smooth) - 2):
        cond1 = curve_smooth[t] > baseline_mean + z_threshold * baseline_sd

        if require_rise:
            cond2 = curve_smooth[t + 1] >= curve_smooth[t]
            cond3 = curve_smooth[t + 2] >= curve_smooth[t + 1]
            if cond1 and cond2 and cond3:
                arrival = t
                break
        else:
            if cond1:
                arrival = t
                break

    return arrival, baseline_mean, baseline_sd


def detect_peak(curve_smooth, arrival_idx):
    """
    Peak after contrast arrival.
    """
    if arrival_idx is None:
        return None
    if arrival_idx >= len(curve_smooth):
        return None

    peak_local = np.argmax(curve_smooth[arrival_idx:])
    peak_idx = arrival_idx + peak_local
    return peak_idx


def safe_window(center, half_width, max_len):
    start = max(0, center - half_width)
    end = min(max_len, center + half_width + 1)
    return start, end


def mean_frames(dce_4d, start, end):
    return dce_4d[:, :, :, start:end].mean(axis=3)


def create_enhancement_maps(
    dce_4d, baseline_frames=(0, 3), early_frames=(4, 7), peak_frames=(14, 17)
):
    """
    Frames follow Python slicing convention:
    (0, 3) means frames 0,1,2
    (4, 7) means frames 4,5,6
    """
    b0, b1 = baseline_frames
    e0, e1 = early_frames
    p0, p1 = peak_frames

    baseline_img = mean_frames(dce_4d, b0, b1)
    early_img = mean_frames(dce_4d, e0, e1)
    peak_img = mean_frames(dce_4d, p0, p1)

    # Baseline-subtracted
    early_sub = early_img - baseline_img
    peak_sub = peak_img - baseline_img

    # Relative enhancement
    eps = 1e-6
    early_rel = (early_img - baseline_img) / (baseline_img + eps)
    peak_rel = (peak_img - baseline_img) / (baseline_img + eps)

    return {
        "baseline": baseline_img,
        "early_raw": early_img,
        "peak_raw": peak_img,
        "early_sub": early_sub,
        "peak_sub": peak_sub,
        "early_rel": early_rel,
        "peak_rel": peak_rel,
    }


def create_dynamic_enhancement_maps(
    dce_4d,
    arrival_idx,
    peak_idx,
    baseline_n=3,
    early_offset_start=1,
    early_offset_end=4,
    peak_half_width=1,
):
    """
    Dynamic windows relative to detected arrival and peak.

    baseline: first baseline_n frames
    early: arrival+1 ... arrival+3 if early_offset_start=1, early_offset_end=4
    peak: peak-1 ... peak+1 if peak_half_width=1
    """
    T = dce_4d.shape[3]

    baseline_img = mean_frames(dce_4d, 0, baseline_n)

    # early window
    early_start = min(T, arrival_idx + early_offset_start)
    early_end = min(T, arrival_idx + early_offset_end)
    if early_end <= early_start:
        raise ValueError("Invalid early window.")

    early_img = mean_frames(dce_4d, early_start, early_end)

    # peak window
    p0, p1 = safe_window(peak_idx, peak_half_width, T)
    peak_img = mean_frames(dce_4d, p0, p1)

    eps = 1e-6
    early_sub = early_img - baseline_img
    peak_sub = peak_img - baseline_img
    early_rel = (early_img - baseline_img) / (baseline_img + eps)
    peak_rel = (peak_img - baseline_img) / (baseline_img + eps)

    return {
        "baseline": baseline_img,
        "early_raw": early_img,
        "peak_raw": peak_img,
        "early_sub": early_sub,
        "peak_sub": peak_sub,
        "early_rel": early_rel,
        "peak_rel": peak_rel,
        "early_window": (early_start, early_end),
        "peak_window": (p0, p1),
    }


def process_case(
    mask_path,
    out_dir,
    dce_dir,
    use_dynamic_windows=True,
    fixed_early=(4, 8),
    fixed_peak=(14, 18),
    baseline_n=3,
    smooth_sigma=1.0,
    z_threshold=2.0,
):
    os.makedirs(out_dir, exist_ok=True)

    dce_img, dce, phase_info = load_dce_series(dce_dir=dce_dir)
    mask_dce_path, _, mask = prepare_mask_for_dce(mask_path, dce_img, out_dir)
    print(f"Saved DCE-space mask: {mask_dce_path}")

    curve = compute_prostate_curve(dce, mask)
    curve_smooth = moving_smooth(curve, sigma=smooth_sigma)

    arrival_idx, baseline_mean, baseline_sd = detect_arrival(
        curve_smooth, baseline_n=baseline_n, z_threshold=z_threshold, require_rise=True
    )

    if arrival_idx is None:
        raise RuntimeError("Could not detect contrast arrival automatically.")

    peak_idx = detect_peak(curve_smooth, arrival_idx)
    if peak_idx is None:
        raise RuntimeError("Could not detect peak automatically.")

    if use_dynamic_windows:
        maps = create_dynamic_enhancement_maps(
            dce_4d=dce,
            arrival_idx=arrival_idx,
            peak_idx=peak_idx,
            baseline_n=baseline_n,
            early_offset_start=1,
            early_offset_end=4,  # gives frames arrival+1, +2, +3
            peak_half_width=1,  # gives peak-1, peak, peak+1
        )
    else:
        maps = create_enhancement_maps(
            dce_4d=dce,
            baseline_frames=(0, baseline_n),
            early_frames=fixed_early,
            peak_frames=fixed_peak,
        )

    # Save only the raw early/peak enhancement maps under the expected output names.
    save_nifti(
        maps["early_raw"], dce_img, os.path.join(out_dir, "Early_Enhancement.nii.gz")
    )
    save_nifti(
        maps["peak_raw"], dce_img, os.path.join(out_dir, "Peak_Enhancement.nii.gz")
    )

    # Save curve and metadata
    meta_path = os.path.join(out_dir, "dce_summary.txt")
    with open(meta_path, "w") as f:
        f.write(f"DCE shape: {dce.shape}\n")
        f.write(f"Baseline_n: {baseline_n}\n")
        f.write(f"Baseline mean: {baseline_mean:.6f}\n")
        f.write(f"Baseline SD: {baseline_sd:.6f}\n")
        f.write(f"Arrival frame: {arrival_idx}\n")
        f.write(f"Peak frame: {peak_idx}\n")
        if use_dynamic_windows:
            f.write(f"Early window: {maps['early_window']}\n")
            f.write(f"Peak window: {maps['peak_window']}\n")
        else:
            f.write(f"Fixed early window: {fixed_early}\n")
            f.write(f"Fixed peak window: {fixed_peak}\n")
        if phase_info:
            f.write("\nPhase order:\n")
            for phase_name, timepoint in phase_info:
                f.write(f"{phase_name}\t{timepoint}\n")

        f.write("\nRaw curve:\n")
        f.write(",".join(map(lambda x: f"{x:.6f}", curve)) + "\n")
        f.write("\nSmoothed curve:\n")
        f.write(",".join(map(lambda x: f"{x:.6f}", curve_smooth)) + "\n")

    print("Done.")
    print(f"Arrival frame: {arrival_idx}")
    print(f"Peak frame: {peak_idx}")
    if use_dynamic_windows:
        print(f"Early window: {maps['early_window']}")
        print(f"Peak window: {maps['peak_window']}")


def enhancement_main():
    args = enhancement_parse_args()
    if _DEPENDENCY_ERROR is not None:
        raise ImportError(
            "Install the imaging/deep-feature dependencies described in 01_image_preprocessing/README.md."
        ) from _DEPENDENCY_ERROR
    process_case(
        dce_dir=args.dce_dir,
        mask_path=args.mask,
        out_dir=args.out,
        use_dynamic_windows=not args.fixed_windows,
        fixed_early=(args.fixed_early_start, args.fixed_early_end),
        fixed_peak=(args.fixed_peak_start, args.fixed_peak_end),
        baseline_n=args.baseline_n,
        smooth_sigma=args.smooth_sigma,
        z_threshold=args.z_threshold,
    )


def split_phases(input_path: Path, output_dir: Path):
    """Split an ordered 4D NIfTI along its time axis without changing voxel values."""
    if _DEPENDENCY_ERROR is not None:
        raise ImportError(
            "Install requirements.txt before splitting DCE"
        ) from _DEPENDENCY_ERROR
    image = nib.load(str(input_path))
    if len(image.shape) != 4 or image.shape[3] < 2:
        raise ValueError("Expected a 4D NIfTI with at least two time points")
    if output_dir.exists():
        raise FileExistsError(f"Use a new phase directory: {output_dir}")
    import tempfile

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="dce-phases-", dir=output_dir.parent))
    try:
        for index in range(image.shape[3]):
            # nibabel's image slicer retains spatial geometry and applies storage scaling.
            phase = image.slicer[:, :, :, index]
            # Preserve scaled signal values without re-quantizing an integer header.
            phase.set_data_dtype(np.float64)
            phase.header.set_slope_inter(1.0, 0.0)
            nib.save(phase, str(staging / f"phase_{index:04d}.nii.gz"))
        staging.rename(output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"Wrote {image.shape[3]} ordered phases to {output_dir}")


def split_main():
    parser = argparse.ArgumentParser(
        description="Split a 4D DCE NIfTI in its stored time-axis order."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="4D NIfTI with verified chronological time-axis order",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for phase_0000.nii.gz, phase_0001.nii.gz, etc.",
    )
    args = parser.parse_args()
    split_phases(args.input, args.output)


def main(argv=None):
    """Run one processing step; use STEP --help for its inputs and options."""
    import sys

    parser = argparse.ArgumentParser(
        description="Extract DCE series and calculate early and peak signal maps."
    )
    parser.add_argument("step", choices=["extract", "split", "maps"])
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="Arguments for the selected step"
    )
    args = parser.parse_args(argv)
    actions = {"extract": dicom_main, "split": split_main, "maps": enhancement_main}
    previous = sys.argv
    try:
        sys.argv = [previous[0] + " " + args.step, *args.options]
        return actions[args.step]()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    raise SystemExit(main())
