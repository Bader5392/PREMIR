"""Prepare prostate segmentation inputs, measure volume and crop MRI channels."""

from __future__ import annotations


# Segmentation


import argparse
import re
import shutil
from pathlib import Path
import json
from dataclasses import dataclass


def segmentation_parse_args():
    parser = argparse.ArgumentParser(
        description="Copy a suffixed T2_AXIAL NIfTI into nnU-Net imagesTs as caseXXX_0000.nii.gz."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Case folder to search recursively for T2_AXIAL*.nii.gz.",
    )
    parser.add_argument(
        "--dest",
        required=True,
        help="Destination nnU-Net imagesTs directory.",
    )
    return parser.parse_args()


def find_t2_file(source_dir: Path) -> Path:
    candidates = sorted(source_dir.rglob("T2_AXIAL*.nii.gz"))
    if not candidates:
        raise FileNotFoundError(
            f"No T2_AXIAL NIfTI found under {source_dir}. "
            "If your NIfTI is stored elsewhere, pass that folder with --source."
        )
    if len(candidates) > 1:
        suffixed = [
            p for p in candidates if re.search(r"T2_AXIAL_\d+(\.nii\.gz)$", p.name)
        ]
        if len(suffixed) == 1:
            return suffixed[0]
    return candidates[0]


def segmentation_extract_case_id(source_dir: Path, t2_file: Path) -> str:
    match = re.search(r"T2_AXIAL_(\d+)\.nii\.gz$", t2_file.name)
    if match:
        numeric_id = int(match.group(1))
        return f"{numeric_id:03d}"

    for part in [source_dir, *source_dir.parents]:
        matches = re.findall(r"\d+", part.name)
        if matches:
            numeric_id = int(matches[-1])
            return f"{numeric_id:03d}"

    raise ValueError(
        f"Could not derive a numeric case ID from {t2_file} or its parent folders."
    )


def segmentation_main():
    args = segmentation_parse_args()
    source_dir = Path(args.source)
    dest_dir = Path(args.dest)

    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    dest_dir.mkdir(parents=True, exist_ok=True)

    t2_file = find_t2_file(source_dir)
    case_id = segmentation_extract_case_id(source_dir, t2_file)
    dest_path = dest_dir / f"case{case_id}_0000.nii.gz"

    shutil.copy2(t2_file, dest_path)
    print(f"Copied {t2_file} -> {dest_path}")


# Volume


_DEPENDENCY_ERROR = None
try:
    import numpy as np
    import SimpleITK as sitk
except ImportError as exc:
    _DEPENDENCY_ERROR = exc


def volume_parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate prostate volume from a binary NIfTI mask."
    )
    parser.add_argument(
        "--mask",
        required=True,
        help="Path to the prostate mask NIfTI file.",
    )
    return parser.parse_args()


def calculate_volume_ml(mask_img: sitk.Image) -> float:
    mask_arr = sitk.GetArrayFromImage(mask_img)
    num_voxels = int(np.count_nonzero(mask_arr))
    spacing = mask_img.GetSpacing()
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    return num_voxels * voxel_volume_mm3 / 1000.0


def volume_main():
    args = volume_parse_args()
    if _DEPENDENCY_ERROR is not None:
        raise ImportError(
            "Install the imaging/deep-feature dependencies described in 01_image_preprocessing/README.md."
        ) from _DEPENDENCY_ERROR
    mask_path = Path(args.mask)
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    mask_img = sitk.ReadImage(str(mask_path))
    volume_ml = calculate_volume_ml(mask_img)
    print(f"Prostate volume: {volume_ml:.2f} mL")


# Cropping


try:
    import numpy as np
except ImportError:
    np = None

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None


MODALITY_SUFFIXES = {
    "t2": "0000",
    "dwi_high_b": "0001",
    "adc": "0002",
    "early_enhancement": "0003",
    "peak_enhancement": "0004",
}


@dataclass(frozen=True)
class SequenceEntry:
    nifti_path: Path
    json_path: Path | None
    metadata: dict


@dataclass(frozen=True)
class HighBDWISelection:
    entry: SequenceEntry
    selected_b_value: float
    volume_index: int | None
    priority_index: int


def require_dependencies():
    missing: list[str] = []
    if np is None:
        missing.append("numpy")
    if sitk is None:
        missing.append("SimpleITK")
    if missing:
        joined = ", ".join(missing)
        raise ImportError(
            f"This script requires {joined}. Install the imaging dependencies described in 01_image_preprocessing/README.md."
        )


def cropping_parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Crop the non-_reg T2 plus _reg high-b DWI/ADC/Early/Peak from the specified input folder "
            "using the local case mask, and export the cropped images plus the cropped mask into a "
            "'cropped' folder with modality suffixes caseXXX_0000..caseXXX_0004."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=Path.cwd(),
        help="Input folder containing the NIfTI files for one case.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Destination folder for cropped outputs. Defaults to <input>/cropped.",
    )
    parser.add_argument(
        "--margin-mm",
        type=float,
        default=10.0,
        help="Physical margin in millimeters around the mask bounding box.",
    )
    parser.add_argument(
        "--high-b-values",
        type=str,
        default="2000,1400,1000",
        help=(
            "Comma-separated priority list for the high-b DWI to export. "
            "The first available value wins."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned outputs without writing files.",
    )
    return parser.parse_args()


def nifti_stem(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name[:-7]
    return path.stem


def is_nifti_file(path: Path) -> bool:
    return path.name.lower().endswith(".nii") or path.name.lower().endswith(".nii.gz")


def sidecar_json_path(nifti_path: Path) -> Path | None:
    if nifti_path.name.endswith(".nii.gz"):
        candidate = nifti_path.with_name(f"{nifti_stem(nifti_path)}.json")
    else:
        candidate = nifti_path.with_suffix(".json")
    return candidate if candidate.exists() else None


def load_json(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        print(f"[WARN] Failed to read JSON sidecar {path}: {exc}")
        return {}


def load_bvals(nifti_path: Path) -> list[float]:
    bval_path = nifti_path.with_suffix(".bval")
    if nifti_path.name.endswith(".nii.gz"):
        bval_path = nifti_path.with_name(f"{nifti_stem(nifti_path)}.bval")
    if not bval_path.exists():
        return []

    try:
        contents = bval_path.read_text(encoding="utf-8").strip()
    except Exception as exc:
        print(f"[WARN] Failed to read bval sidecar {bval_path}: {exc}")
        return []

    values: list[float] = []
    for token in contents.split():
        try:
            values.append(float(token))
        except Exception:
            continue
    return values


def sequence_text(entry: SequenceEntry) -> str:
    pieces = [
        nifti_stem(entry.nifti_path),
        str(entry.metadata.get("SeriesDescription", "")),
        str(entry.metadata.get("ProtocolName", "")),
        str(entry.metadata.get("SequenceName", "")),
    ]
    return " ".join(piece for piece in pieces if piece).lower()


def has_reg_suffix(entry: SequenceEntry) -> bool:
    return nifti_stem(entry.nifti_path).lower().endswith("_reg")


def looks_like_mask(entry: SequenceEntry) -> bool:
    stem = nifti_stem(entry.nifti_path).lower()
    return (stem.startswith("case") and stem[4:].isdigit()) or stem.startswith("mask")


def looks_like_t2(entry: SequenceEntry) -> bool:
    text = sequence_text(entry)
    return "t2" in text and not any(
        token in text for token in ("t2*", "flair", "mapping", "map", "star")
    )


def looks_like_dwi(entry: SequenceEntry) -> bool:
    stem = nifti_stem(entry.nifti_path).lower()
    if stem.startswith("dwi_") or stem.startswith("dwi"):
        return True

    text = sequence_text(entry)
    has_dwi = any(
        token in text for token in ("dwi", "diff", "diffusion", "trace", "tracew")
    )
    excluded = any(token in text for token in ("adc", "bval", "tensor", "fa", "colfa"))
    return has_dwi and not excluded


def looks_like_adc(entry: SequenceEntry) -> bool:
    text = sequence_text(entry)
    return "adc" in text and "calc" not in text and "bval" not in text


def looks_like_early_enhancement(entry: SequenceEntry) -> bool:
    return "early_enhancement" in sequence_text(entry)


def looks_like_peak_enhancement(entry: SequenceEntry) -> bool:
    return "peak_enhancement" in sequence_text(entry)


def choose_preferred(entries: list[SequenceEntry], label: str) -> SequenceEntry | None:
    if not entries:
        return None

    chosen = sorted(entries, key=lambda entry: entry.nifti_path.name.lower())[0]
    if len(entries) > 1:
        names = ", ".join(entry.nifti_path.name for entry in entries)
        print(
            f"[WARN] Multiple {label} candidates found. Using {chosen.nifti_path.name}: {names}"
        )
    return chosen


def choose_mask_entry(entries: list[SequenceEntry]) -> SequenceEntry | None:
    if not entries:
        return None

    def mask_priority(entry: SequenceEntry):
        stem = nifti_stem(entry.nifti_path).lower()
        return (
            0 if stem.startswith("case") else 1,
            1 if "dce" in stem else 0,
            stem,
        )

    chosen = sorted(entries, key=mask_priority)[0]
    if len(entries) > 1:
        names = ", ".join(entry.nifti_path.name for entry in entries)
        print(
            f"[WARN] Multiple mask candidates found. Using {chosen.nifti_path.name}: {names}"
        )
    return chosen


def parse_high_b_values(raw: str) -> list[float]:
    values: list[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise ValueError("At least one high-b value must be provided.")
    return values


def parse_b_value_from_text(text: str) -> float | None:
    match = re.search(
        r"(?:^|[^a-z0-9])b(?:-?value)?\s*([0-9]+)(?:[^0-9]|$)", text.replace("=", " ")
    )
    if match is None:
        return None
    try:
        return float(match.group(1))
    except Exception:
        return None


def candidate_b_values(entry: SequenceEntry) -> list[tuple[float, int | None]]:
    bvals = load_bvals(entry.nifti_path)
    if bvals:
        return [(float(value), index) for index, value in enumerate(bvals)]

    keys = ("DiffusionBValue", "BValue", "bval", "B_value")
    for key in keys:
        raw = entry.metadata.get(key)
        try:
            if raw is not None:
                return [(float(raw), None)]
        except Exception:
            continue

    parsed = parse_b_value_from_text(sequence_text(entry))
    if parsed is not None:
        return [(parsed, None)]

    return []


def b_value_matches(value: float, target: float, tolerance: float = 1.0) -> bool:
    return abs(value - target) <= tolerance


def choose_high_b_dwi(
    entries: list[SequenceEntry], preferred_b_values: list[float]
) -> HighBDWISelection | None:
    matches: list[HighBDWISelection] = []

    for entry in entries:
        values = candidate_b_values(entry)
        if not values:
            continue

        for priority_index, preferred_b_value in enumerate(preferred_b_values):
            matching_indices = [
                (value, volume_index)
                for value, volume_index in values
                if b_value_matches(value, preferred_b_value)
            ]
            if not matching_indices:
                continue

            selected_value, selected_volume_index = matching_indices[0]
            matches.append(
                HighBDWISelection(
                    entry=entry,
                    selected_b_value=selected_value,
                    volume_index=selected_volume_index,
                    priority_index=priority_index,
                )
            )
            break

    if not matches:
        return None

    matches.sort(
        key=lambda item: (
            item.priority_index,
            item.entry.nifti_path.name.lower(),
            -item.selected_b_value,
        )
    )
    chosen = matches[0]

    same_priority = [
        item
        for item in matches
        if item.priority_index == chosen.priority_index
        and b_value_matches(item.selected_b_value, chosen.selected_b_value)
    ]
    if len(same_priority) > 1:
        names = ", ".join(item.entry.nifti_path.name for item in same_priority)
        print(
            "[WARN] Multiple high-b DWI candidates found at "
            f"b{chosen.selected_b_value:g}. Using {chosen.entry.nifti_path.name}: {names}"
        )

    return chosen


def normalize_case_id(raw_digits: str) -> str:
    return f"{int(raw_digits):0{max(3, len(raw_digits))}d}"


def cropping_extract_case_id(folder: Path, selected_paths: list[Path]) -> str:
    explicit_patterns = (
        re.compile(r"(?:^|[_-])case(\d+)(?:$|[_-])", flags=re.IGNORECASE),
        re.compile(r"(?:^|[_-])p(\d+)(?:$|[_-])", flags=re.IGNORECASE),
    )
    generic_suffix_pattern = re.compile(
        r"_(\d+)(?:_(?:reg|crop|s\d+))*$", flags=re.IGNORECASE
    )

    for path in selected_paths:
        stem = nifti_stem(path)
        for pattern in explicit_patterns:
            match = pattern.search(stem)
            if match is not None:
                return normalize_case_id(match.group(1))

    for current in [folder, *folder.parents]:
        match = re.search(r"(\d+)", current.name)
        if match is not None:
            return normalize_case_id(match.group(1))

    for path in selected_paths:
        stem = nifti_stem(path)
        match = generic_suffix_pattern.search(stem)
        if match is not None:
            return normalize_case_id(match.group(1))

    raise ValueError(f"Could not derive a case number from {folder}")


def read_mask_image(mask_path: Path) -> sitk.Image:
    image = sitk.ReadImage(str(mask_path))
    if image.GetDimension() == 4:
        image = sitk.Extract(
            image,
            [image.GetSize()[0], image.GetSize()[1], image.GetSize()[2], 0],
            [0, 0, 0, 0],
        )
    if image.GetDimension() != 3:
        raise ValueError(f"Mask must be 3D after loading: {mask_path}")
    return sitk.Cast(image > 0, sitk.sitkUInt8)


def resample_mask_to_reference(
    mask_img: sitk.Image, reference_img: sitk.Image
) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(sitk.Transform())
    return sitk.Cast(resampler.Execute(mask_img), sitk.sitkUInt8)


def compute_bbox_from_mask(
    mask_img: sitk.Image, pad: int
) -> tuple[list[int], list[int]]:
    mask_array = sitk.GetArrayFromImage(mask_img)
    coords = np.where(mask_array > 0)
    if coords[0].size == 0:
        raise RuntimeError("Mask has no nonzero voxels.")

    z_min, y_min, x_min = np.min(coords, axis=1)
    z_max, y_max, x_max = np.max(coords, axis=1)

    spacing_x, spacing_y, spacing_z = mask_img.GetSpacing()
    pad_x = max(0, int(np.ceil(pad / spacing_x)))
    pad_y = max(0, int(np.ceil(pad / spacing_y)))
    pad_z = max(0, int(np.ceil(pad / spacing_z)))

    z_min = max(0, z_min - pad_z)
    y_min = max(0, y_min - pad_y)
    x_min = max(0, x_min - pad_x)

    z_max = min(mask_array.shape[0] - 1, z_max + pad_z)
    y_max = min(mask_array.shape[1] - 1, y_max + pad_y)
    x_max = min(mask_array.shape[2] - 1, x_max + pad_x)

    index = [int(x_min), int(y_min), int(z_min)]
    size = [
        int(x_max - x_min + 1),
        int(y_max - y_min + 1),
        int(z_max - z_min + 1),
    ]
    return index, size


def crop_image_with_mask_bbox(
    image: sitk.Image, mask_img: sitk.Image, margin_mm: float
) -> tuple[sitk.Image, list[int], list[int]]:
    if image.GetDimension() == 3:
        resampled_mask = resample_mask_to_reference(mask_img, image)
        index, size = compute_bbox_from_mask(resampled_mask, margin_mm)
        cropped = sitk.RegionOfInterest(image, size=size, index=index)
        return cropped, index, size

    if image.GetDimension() != 4:
        raise ValueError(f"Unsupported image dimensionality: {image.GetDimension()}D")

    first_volume = sitk.Extract(
        image,
        [image.GetSize()[0], image.GetSize()[1], image.GetSize()[2], 0],
        [0, 0, 0, 0],
    )
    resampled_mask = resample_mask_to_reference(mask_img, first_volume)
    index, size = compute_bbox_from_mask(resampled_mask, margin_mm)
    cropped = sitk.RegionOfInterest(
        image,
        size=[size[0], size[1], size[2], image.GetSize()[3]],
        index=[index[0], index[1], index[2], 0],
    )
    return cropped, index, size


def crop_mask_to_reference(
    mask_img: sitk.Image, reference_img: sitk.Image, margin_mm: float
) -> tuple[sitk.Image, list[int], list[int]]:
    resampled_mask = resample_mask_to_reference(mask_img, reference_img)
    index, size = compute_bbox_from_mask(resampled_mask, margin_mm)
    cropped_mask = sitk.RegionOfInterest(resampled_mask, size=size, index=index)
    return sitk.Cast(cropped_mask, sitk.sitkUInt8), index, size


def load_selected_dwi_image(selection: HighBDWISelection) -> sitk.Image:
    image = sitk.ReadImage(str(selection.entry.nifti_path))

    if image.GetDimension() == 3:
        return image

    if image.GetDimension() != 4:
        raise ValueError(
            f"Unsupported DWI dimensionality for {selection.entry.nifti_path}: {image.GetDimension()}D"
        )

    if selection.volume_index is None:
        raise ValueError(
            f"Cannot choose a single high-b DWI volume without b-values for {selection.entry.nifti_path}"
        )

    if selection.volume_index >= image.GetSize()[3]:
        raise IndexError(
            f"Selected DWI volume index {selection.volume_index} is out of range for {selection.entry.nifti_path}"
        )

    return sitk.Extract(
        image,
        [image.GetSize()[0], image.GetSize()[1], image.GetSize()[2], 0],
        [0, 0, 0, selection.volume_index],
    )


def load_selection_image(
    selected: SequenceEntry | HighBDWISelection,
) -> tuple[SequenceEntry, sitk.Image, float | None]:
    if isinstance(selected, HighBDWISelection):
        return (
            selected.entry,
            load_selected_dwi_image(selected),
            selected.selected_b_value,
        )
    return selected, sitk.ReadImage(str(selected.nifti_path)), None


def discover_entries_in_folder(input_root: Path) -> list[SequenceEntry]:
    entries: list[SequenceEntry] = []

    for nifti_path in sorted(input_root.iterdir()):
        if not nifti_path.is_file() or not is_nifti_file(nifti_path):
            continue

        json_path = sidecar_json_path(nifti_path)
        entries.append(
            SequenceEntry(
                nifti_path=nifti_path,
                json_path=json_path,
                metadata=load_json(json_path),
            )
        )

    return entries


def cropping_main():
    args = cropping_parse_args()
    require_dependencies()

    input_root = args.input.resolve()
    output_root = (
        args.output.resolve()
        if args.output is not None
        else (input_root / "cropped").resolve()
    )
    preferred_high_b_values = parse_high_b_values(args.high_b_values)

    if not input_root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_root}")
    if not input_root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_root}")

    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)

    entries = discover_entries_in_folder(input_root)
    if not entries:
        print(f"[INFO] No NIfTI files found directly in {input_root}")
        return

    written_files = 0
    mask_entry = choose_mask_entry(
        [entry for entry in entries if looks_like_mask(entry)]
    )
    if mask_entry is None:
        print(f"[SKIP] No case mask found in {input_root}")
        return

    registered_entries = [entry for entry in entries if has_reg_suffix(entry)]
    selections: dict[str, SequenceEntry | HighBDWISelection | None] = {
        "t2": choose_preferred(
            [
                entry
                for entry in entries
                if looks_like_t2(entry) and not has_reg_suffix(entry)
            ],
            "T2",
        ),
        "adc": choose_preferred(
            [entry for entry in registered_entries if looks_like_adc(entry)], "ADC_reg"
        ),
        "early_enhancement": choose_preferred(
            [
                entry
                for entry in registered_entries
                if looks_like_early_enhancement(entry)
            ],
            "Early enhancement_reg",
        ),
        "peak_enhancement": choose_preferred(
            [
                entry
                for entry in registered_entries
                if looks_like_peak_enhancement(entry)
            ],
            "Peak enhancement_reg",
        ),
        "dwi_high_b": choose_high_b_dwi(
            [entry for entry in registered_entries if looks_like_dwi(entry)],
            preferred_high_b_values,
        ),
    }

    if all(selected is None for selected in selections.values()):
        print(f"[SKIP] No target modalities found in {input_root}")
        return

    present_paths = [mask_entry.nifti_path]
    for selected in selections.values():
        if isinstance(selected, HighBDWISelection):
            present_paths.append(selected.entry.nifti_path)
        elif isinstance(selected, SequenceEntry):
            present_paths.append(selected.nifti_path)

    try:
        case_id = cropping_extract_case_id(input_root, present_paths)
    except ValueError as exc:
        print(f"[SKIP] {exc}")
        return

    try:
        mask_img = read_mask_image(mask_entry.nifti_path)
    except Exception as exc:
        print(f"[SKIP] Failed to load mask {mask_entry.nifti_path}: {exc}")
        return

    print(f"[CASE] {input_root} -> case{case_id}")

    mask_reference_image = mask_img
    for modality in MODALITY_SUFFIXES:
        selected = selections[modality]
        if selected is None:
            continue
        try:
            _, mask_reference_image, _ = load_selection_image(selected)
            break
        except Exception as exc:
            print(f"  [WARN] Could not load {modality} as mask crop reference: {exc}")

    mask_destination = output_root / mask_entry.nifti_path.name
    try:
        cropped_mask, _, _ = crop_mask_to_reference(
            mask_img, mask_reference_image, args.margin_mm
        )
    except Exception as exc:
        print(f"  [FAIL] mask: {mask_entry.nifti_path.name} -> {exc}")
    else:
        if args.dry_run:
            print(f"  [PLAN] {mask_entry.nifti_path.name} -> {mask_destination.name}")
        else:
            sitk.WriteImage(cropped_mask, str(mask_destination))
            written_files += 1
            print(f"  [OK] {mask_entry.nifti_path.name} -> {mask_destination.name}")

    for modality, suffix in MODALITY_SUFFIXES.items():
        selected = selections[modality]
        if selected is None:
            print(f"  [MISS] {modality}")
            continue

        try:
            source_entry, image, selected_b_value = load_selection_image(selected)
            cropped_image, _, _ = crop_image_with_mask_bbox(
                image, mask_img, args.margin_mm
            )
        except Exception as exc:
            source_name = (
                selected.entry.nifti_path.name
                if isinstance(selected, HighBDWISelection)
                else selected.nifti_path.name
            )
            print(f"  [FAIL] {modality}: {source_name} -> {exc}")
            continue

        destination = output_root / f"case{case_id}_{suffix}.nii.gz"

        if args.dry_run:
            b_value_text = (
                f" b{selected_b_value:g}" if selected_b_value is not None else ""
            )
            print(
                f"  [PLAN] {source_entry.nifti_path.name}{b_value_text} -> {destination.name}"
            )
            continue

        sitk.WriteImage(cropped_image, str(destination))
        written_files += 1

        b_value_text = f" b{selected_b_value:g}" if selected_b_value is not None else ""
        print(
            f"  [OK] {source_entry.nifti_path.name}{b_value_text} -> {destination.name}"
        )

    if args.dry_run:
        print(f"[OK] Planned cropped exports for {input_root}.")
    else:
        print(
            f"[OK] Wrote {written_files} cropped file(s) from {input_root}. Output: {output_root}"
        )


def main(argv=None):
    """Run one processing step; use STEP --help for its inputs and options."""
    import sys

    parser = argparse.ArgumentParser(
        description="Prepare prostate segmentation inputs, measure volume and crop MRI channels."
    )
    parser.add_argument("step", choices=["prepare", "volume", "crop"])
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="Arguments for the selected step"
    )
    args = parser.parse_args(argv)
    actions = {
        "prepare": segmentation_main,
        "volume": volume_main,
        "crop": cropping_main,
    }
    previous = sys.argv
    try:
        sys.argv = [previous[0] + " " + args.step, *args.options]
        return actions[args.step]()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    raise SystemExit(main())
