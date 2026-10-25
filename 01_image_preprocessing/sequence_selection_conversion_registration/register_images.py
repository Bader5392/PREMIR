"""Register diffusion, ADC and DCE images to the T2 reference."""

from __future__ import annotations


# Registration

import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
import argparse
import math
import os
from functools import lru_cache
from typing import Any

try:
    import itk
except ImportError:
    itk = None

try:
    import nibabel as nib
except ImportError:
    nib = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    from scipy import ndimage
except ImportError:
    ndimage = None


@dataclass(frozen=True)
class SequenceEntry:
    nifti_path: Path
    json_path: Path | None
    relative_parent: Path
    is_t2: bool
    is_case_mask: bool
    is_adc: bool
    is_dwi: bool
    is_b0: bool
    is_t1: bool
    is_early_enhancement: bool
    is_peak_enhancement: bool


def nifti_stem(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name[:-7]
    return path.stem


def is_nifti_file(path: Path) -> bool:
    return path.name.lower().endswith(".nii") or path.name.lower().endswith(".nii.gz")


def load_json(path: Path | None) -> dict:
    if path is None or not path.exists():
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
    values = []
    for token in contents.split():
        try:
            values.append(float(token))
        except Exception:
            continue
    return values


def sequence_text(nifti_path: Path, metadata: dict) -> str:
    candidates = [
        nifti_stem(nifti_path),
        str(metadata.get("SeriesDescription", "")),
        str(metadata.get("ProtocolName", "")),
        str(metadata.get("SequenceName", "")),
    ]
    return " ".join(candidates).lower()


def looks_like_t2(nifti_path: Path, metadata: dict) -> bool:
    text = sequence_text(nifti_path, metadata)
    has_t2 = "t2" in text
    excluded = any(
        token in text for token in ("t2*", "flair", "mapping", "map", "star")
    )
    return has_t2 and not excluded


def looks_like_dwi(nifti_path: Path, metadata: dict) -> bool:
    stem = nifti_stem(nifti_path).lower()
    if stem.startswith("dwi_") or stem.startswith("dwi"):
        return True

    text = sequence_text(nifti_path, metadata)
    has_dwi = any(
        token in text for token in ("dwi", "diff", "diffusion", "trace", "tracew")
    )
    excluded = any(token in text for token in ("adc", "bval", "tensor", "fa", "colfa"))
    return has_dwi and not excluded


def looks_like_adc(nifti_path: Path, metadata: dict) -> bool:
    text = sequence_text(nifti_path, metadata)
    return "adc" in text and "calc" not in text and "bval" not in text


def looks_like_t1(nifti_path: Path, metadata: dict) -> bool:
    text = sequence_text(nifti_path, metadata)
    if "t1" not in text:
        return False
    excluded = (
        "early_enhancement",
        "peak_enhancement",
        "dce",
        "dynamic",
        "dyn",
    )
    return not any(token in text for token in excluded)


def looks_like_case_mask(nifti_path: Path) -> bool:
    stem = nifti_stem(nifti_path).lower()
    return (stem.startswith("case") and stem[4:].isdigit()) or stem.startswith("mask")


def diffusion_b_value(nifti_path: Path, metadata: dict) -> float | None:
    bvals = load_bvals(nifti_path)
    if bvals:
        try:
            return float(bvals[0])
        except Exception:
            pass

    for key in ("DiffusionBValue", "BValue", "bval", "B_value"):
        raw = metadata.get(key)
        try:
            if raw is not None:
                return float(raw)
        except Exception:
            pass

    text = sequence_text(nifti_path, metadata).replace("=", " ")
    match = re.search(r"(?:^|[^a-z0-9])b(?:-?value)?\s*([0-9]+)(?:[^0-9]|$)", text)
    if match:
        try:
            return float(match.group(1))
        except Exception:
            return None
    return None


def b_value_matches(
    b_value: float | None, target: float, tolerance: float = 1.0
) -> bool:
    return b_value is not None and abs(b_value - target) <= tolerance


def looks_like_b0(nifti_path: Path, metadata: dict) -> bool:
    return b_value_matches(diffusion_b_value(nifti_path, metadata), 0.0, tolerance=1e-6)


def looks_like_early_enhancement(nifti_path: Path, metadata: dict) -> bool:
    return "early_enhancement" in sequence_text(nifti_path, metadata)


def looks_like_peak_enhancement(nifti_path: Path, metadata: dict) -> bool:
    return "peak_enhancement" in sequence_text(nifti_path, metadata)


def determine_registration_mode(entry: SequenceEntry) -> str:
    if entry.is_t2:
        return "identity"
    return "rigid_itk_elastix"


def require_nifti_deps():
    if nib is None or np is None:
        raise ImportError(
            "nibabel and numpy are required for itk-elastix registration. "
            "Install the imaging dependencies described in 01_image_preprocessing/README.md."
        )


def require_mask_processing_deps():
    if ndimage is None:
        raise ImportError(
            "scipy is required for mask-based registration preprocessing. Install `scipy` in the active environment."
        )


def require_itk_elastix():
    if itk is None:
        raise ImportError(
            "itk-elastix is required for registration. Install `itk-elastix` in the active environment."
        )
    if not hasattr(itk, "ParameterObject") or not hasattr(
        itk, "elastix_registration_method"
    ):
        raise ImportError(
            "The installed itk package does not expose elastix registration APIs."
        )


def copy_json_sidecar(
    source_json: Path | None,
    destination_json: Path,
    fixed_name: str,
    transform_name: str,
    registration_mode: str,
):
    payload = load_json(source_json)
    payload["RegistrationReference"] = fixed_name
    payload["RegistrationTransform"] = transform_name
    payload["RegistrationMode"] = registration_mode
    destination_json.parent.mkdir(parents=True, exist_ok=True)
    with destination_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def output_nifti_path(
    input_root: Path, output_root: Path, entry: SequenceEntry, suffix: str
) -> Path:
    stem = nifti_stem(entry.nifti_path)
    extension = (
        ".nii.gz"
        if entry.nifti_path.name.endswith(".nii.gz")
        else entry.nifti_path.suffix
    )
    filename = f"{stem}{suffix}{extension}"
    if output_root == input_root:
        return entry.nifti_path.with_name(filename)
    return output_root / entry.relative_parent / filename


def output_json_path(nifti_output_path: Path) -> Path:
    return nifti_output_path.with_name(f"{nifti_stem(nifti_output_path)}.json")


def choose_preferred_entry(
    entries: list[SequenceEntry], label: str
) -> SequenceEntry | None:
    if not entries:
        return None
    chosen = sorted(entries, key=lambda item: item.nifti_path.name.lower())[0]
    if len(entries) > 1:
        names = ", ".join(entry.nifti_path.name for entry in entries)
        print(
            f"[WARN] Multiple {label} candidates found. Using {chosen.nifti_path.name}: {names}"
        )
    return chosen


def choose_fixed_mask_entry(entries: list[SequenceEntry]) -> SequenceEntry | None:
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


def save_volume(image: nib.Nifti1Image, path: Path):
    require_nifti_deps()
    nib.save(image, str(path))


def extract_first_volume(path: Path, temp_dir: Path) -> Path:
    require_nifti_deps()
    image = nib.load(str(path))
    if image.ndim == 3:
        return path
    if image.ndim != 4:
        raise ValueError(
            f"Unsupported image dimensionality for registration: {path} ({image.ndim}D)"
        )
    first_volume = nib.Nifti1Image(
        np.asarray(image.dataobj[..., 0]), image.affine, image.header
    )
    first_volume_path = temp_dir / f"{nifti_stem(path)}_vol0.nii.gz"
    save_volume(first_volume, first_volume_path)
    return first_volume_path


def cropped_affine(affine: np.ndarray, start_index: tuple[int, int, int]) -> np.ndarray:
    result = affine.copy()
    start_point = nib.affines.apply_affine(affine, np.asarray(start_index, dtype=float))
    result[:3, 3] = start_point
    return result


def itk_image_from_path(path: Path):
    require_itk_elastix()
    return itk.imread(str(path), itk.F)


def itk_mask_image_from_path(path: Path):
    require_itk_elastix()
    return itk.imread(str(path), itk.UC)


def configure_registration_map(
    parameter_map,
    *,
    initialization_method: str,
    iterations: int,
    spatial_samples: int,
    use_mask: bool,
):
    parameter_map["AutomaticTransformInitialization"] = ["true"]
    parameter_map["AutomaticTransformInitializationMethod"] = [initialization_method]
    parameter_map["WriteResultImage"] = ["false"]
    parameter_map["ResultImageFormat"] = ["nii.gz"]
    parameter_map["NumberOfResolutions"] = ["4"]
    parameter_map["MaximumNumberOfIterations"] = [str(iterations)]
    parameter_map["Metric"] = ["AdvancedMattesMutualInformation"]
    parameter_map["NumberOfHistogramBins"] = ["64"]
    parameter_map["ImageSampler"] = [
        "RandomSparseMask" if use_mask else "RandomCoordinate"
    ]
    parameter_map["NumberOfSpatialSamples"] = [str(spatial_samples)]
    parameter_map["NewSamplesEveryIteration"] = ["true"]
    parameter_map["MaximumNumberOfSamplingAttempts"] = ["16"]
    parameter_map["RequiredRatioOfValidSamples"] = ["0.05"]
    parameter_map["AutomaticParameterEstimation"] = ["true"]
    parameter_map["AutomaticScalesEstimation"] = ["true"]
    parameter_map["UseAdaptiveStepSizes"] = ["true"]
    parameter_map["MaximumStepLength"] = ["1.0"]
    parameter_map["NumberOfGradientMeasurements"] = ["0"]
    parameter_map["NumberOfJacobianMeasurements"] = ["2000"]
    parameter_map["NumberOfSamplesForExactGradient"] = ["2000"]
    parameter_map["DefaultPixelValue"] = ["0.0"]
    parameter_map["FinalBSplineInterpolationOrder"] = ["1"]
    if use_mask:
        parameter_map["ErodeFixedMask"] = ["false"]


def make_rigid_parameter_object(
    use_mask: bool = False, initialization_method: str = "CenterOfGravity"
):
    require_itk_elastix()
    parameter_object = itk.ParameterObject.New()
    translation_map = parameter_object.GetDefaultParameterMap("translation")
    configure_registration_map(
        translation_map,
        initialization_method=initialization_method,
        iterations=1000,
        spatial_samples=4000 if use_mask else 8000,
        use_mask=use_mask,
    )
    parameter_object.AddParameterMap(translation_map)

    if use_mask:
        return parameter_object

    rigid_map = parameter_object.GetDefaultParameterMap("rigid")
    configure_registration_map(
        rigid_map,
        initialization_method=initialization_method,
        iterations=1500,
        spatial_samples=6000 if use_mask else 12000,
        use_mask=use_mask,
    )
    parameter_object.AddParameterMap(rigid_map)
    return parameter_object


def prepare_fixed_mask_for_registration(
    mask_path: Path, fixed_path: Path, temp_root: Path
) -> Path:
    require_nifti_deps()
    require_mask_processing_deps()
    fixed_image = nib.load(str(fixed_path))
    mask_image = nib.load(str(mask_path))
    if mask_image.ndim == 4:
        mask_data = np.asarray(mask_image.dataobj[..., 0]) > 0
    elif mask_image.ndim == 3:
        mask_data = np.asarray(mask_image.dataobj) > 0
    else:
        raise ValueError(
            f"Unsupported mask dimensionality for registration: {mask_path} ({mask_image.ndim}D)"
        )

    if mask_data.shape != fixed_image.shape[:3]:
        raise ValueError(
            f"Mask shape {mask_data.shape} does not match fixed image shape {fixed_image.shape[:3]} for {mask_path}"
        )
    if not np.any(mask_data):
        raise ValueError(
            f"Mask is empty and cannot be used for registration: {mask_path}"
        )

    spacing = fixed_image.header.get_zooms()[:3]
    dilation_mm = 15.0
    dilation_iterations = [
        max(1, int(round(dilation_mm / max(float(axis_spacing), 1e-3))))
        for axis_spacing in spacing
    ]
    structure = np.ones(
        tuple(2 * iterations + 1 for iterations in dilation_iterations), dtype=bool
    )
    dilated_mask = ndimage.binary_dilation(mask_data, structure=structure)

    prepared_mask = nib.Nifti1Image(
        dilated_mask.astype(np.uint8), fixed_image.affine, fixed_image.header.copy()
    )
    prepared_mask.header.set_data_dtype(np.uint8)
    prepared_mask_path = temp_root / f"{nifti_stem(mask_path)}_registration_mask.nii.gz"
    save_volume(prepared_mask, prepared_mask_path)
    return prepared_mask_path


def mask_world_bounds(mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    require_nifti_deps()
    mask_image = nib.load(str(mask_path))
    mask_data = np.asarray(mask_image.dataobj) > 0
    if not np.any(mask_data):
        raise ValueError(
            f"Mask is empty and cannot define registration bounds: {mask_path}"
        )
    indices = np.argwhere(mask_data)
    start = indices.min(axis=0)
    stop = indices.max(axis=0) + 1
    corners = np.asarray(
        [
            [start[0], start[1], start[2]],
            [start[0], start[1], stop[2]],
            [start[0], stop[1], start[2]],
            [start[0], stop[1], stop[2]],
            [stop[0], start[1], start[2]],
            [stop[0], start[1], stop[2]],
            [stop[0], stop[1], start[2]],
            [stop[0], stop[1], stop[2]],
        ],
        dtype=float,
    )
    world_corners = nib.affines.apply_affine(mask_image.affine, corners)
    return world_corners.min(axis=0), world_corners.max(axis=0)


def crop_image_to_world_bounds(
    path: Path, world_min: np.ndarray, world_max: np.ndarray, temp_root: Path
) -> Path:
    require_nifti_deps()
    image = nib.load(str(path))
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image for ROI crop: {path} ({image.ndim}D)")

    corners = np.asarray(
        [
            [world_min[0], world_min[1], world_min[2]],
            [world_min[0], world_min[1], world_max[2]],
            [world_min[0], world_max[1], world_min[2]],
            [world_min[0], world_max[1], world_max[2]],
            [world_max[0], world_min[1], world_min[2]],
            [world_max[0], world_min[1], world_max[2]],
            [world_max[0], world_max[1], world_min[2]],
            [world_max[0], world_max[1], world_max[2]],
        ],
        dtype=float,
    )
    voxel_corners = nib.affines.apply_affine(np.linalg.inv(image.affine), corners)
    start = np.maximum(np.floor(voxel_corners.min(axis=0)).astype(int), 0)
    stop = np.minimum(
        np.ceil(voxel_corners.max(axis=0)).astype(int),
        np.asarray(image.shape[:3], dtype=int),
    )
    if np.any(stop <= start):
        raise ValueError(f"Computed invalid ROI crop for moving image: {path}")

    data = np.asarray(image.dataobj)[
        start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]
    ]
    cropped_image = nib.Nifti1Image(
        data, cropped_affine(image.affine, tuple(start)), image.header.copy()
    )
    cropped_path = temp_root / f"{nifti_stem(path)}_roi.nii.gz"
    save_volume(cropped_image, cropped_path)
    return cropped_path


def transformix_filter(image, parameter_object):
    require_itk_elastix()
    if hasattr(itk, "transformix_filter"):
        return itk.transformix_filter(image, parameter_object)
    if hasattr(itk, "transformix_filter_method"):
        return itk.transformix_filter_method(image, parameter_object)
    raise ImportError(
        "The installed itk-elastix build does not expose a transformix filter API."
    )


def apply_transform_to_path(
    volume_path: Path,
    transform_parameter_object,
    reference_path: Path,
) -> nib.Nifti1Image:
    require_nifti_deps()
    with tempfile.TemporaryDirectory(prefix="itk_transformix_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        itk_result = transformix_filter(
            itk_image_from_path(volume_path), transform_parameter_object
        )
        result_path = temp_dir / f"{nifti_stem(volume_path)}_result.nii.gz"
        itk.imwrite(itk_result, str(result_path))
        loaded = nib.load(str(result_path))
        materialized = np.asarray(loaded.dataobj).copy()
        reference_image = nib.load(str(reference_path))
        reference_header = reference_image.header.copy()
        reference_header.set_data_shape(materialized.shape)
        return nib.Nifti1Image(materialized, reference_image.affine, reference_header)


def run_elastix_registration(
    *,
    fixed_registration_path: Path,
    moving_registration_path: Path,
    fixed_mask_path: Path | None,
    temp_root: Path,
    use_mask: bool,
    initialization_method: str,
    crop_moving_to_fixed_mask_bounds: bool,
):
    registration_kwargs = {
        "parameter_object": make_rigid_parameter_object(
            use_mask=use_mask,
            initialization_method=initialization_method,
        ),
        "log_to_console": False,
    }
    if use_mask and fixed_mask_path is not None:
        prepared_mask_path = prepare_fixed_mask_for_registration(
            fixed_mask_path, fixed_registration_path, temp_root
        )
        if crop_moving_to_fixed_mask_bounds:
            world_min, world_max = mask_world_bounds(prepared_mask_path)
            moving_registration_path = crop_image_to_world_bounds(
                moving_registration_path,
                world_min,
                world_max,
                temp_root,
            )
        registration_kwargs["fixed_mask"] = itk_mask_image_from_path(prepared_mask_path)
    _, transform_parameter_object = itk.elastix_registration_method(
        itk_image_from_path(fixed_registration_path),
        itk_image_from_path(moving_registration_path),
        **registration_kwargs,
    )
    return transform_parameter_object


def register_with_itk_elastix(
    fixed_path: Path,
    moving_path: Path,
    fixed_mask_path: Path | None = None,
    *,
    registration_label: str = "generic",
):
    require_itk_elastix()
    require_nifti_deps()
    with tempfile.TemporaryDirectory(prefix="itk_elastix_reg_") as temp_root_str:
        temp_root = Path(temp_root_str)
        fixed_registration_path = extract_first_volume(fixed_path, temp_root)
        moving_registration_path = extract_first_volume(moving_path, temp_root)
        if (
            "b0_to_t2" in registration_label
            or "b50_to_t2" in registration_label
            or "b100_to_t2" in registration_label
        ):
            attempts = [
                (True, "GeometricalCenter", True),
                (False, "GeometricalCenter", False),
                (False, "CenterOfGravity", False),
            ]
        elif (
            "early_direct_to_t2" in registration_label
            or "peak_direct_to_t2" in registration_label
        ):
            # Keep the full moving volume for dynamic contrast maps so through-plane slice offsets
            # can still be recovered while the fixed mask focuses the metric on the prostate.
            attempts = [
                (fixed_mask_path is not None, "CenterOfGravity", False),
                (False, "CenterOfGravity", False),
                (False, "GeometricalCenter", False),
            ]
        else:
            attempts = [
                (fixed_mask_path is not None, "CenterOfGravity", True),
            ]
        last_exc = None
        transform_parameter_object = None
        for (
            use_mask,
            initialization_method,
            crop_moving_to_fixed_mask_bounds,
        ) in attempts:
            try:
                transform_parameter_object = run_elastix_registration(
                    fixed_registration_path=fixed_registration_path,
                    moving_registration_path=moving_registration_path,
                    fixed_mask_path=fixed_mask_path,
                    temp_root=temp_root,
                    use_mask=use_mask,
                    initialization_method=initialization_method,
                    crop_moving_to_fixed_mask_bounds=crop_moving_to_fixed_mask_bounds,
                )
                break
            except Exception as exc:
                last_exc = exc
        if transform_parameter_object is None:
            raise RuntimeError(
                "itk-elastix registration failed for "
                f"moving={moving_path} fixed={fixed_path}."
            ) from last_exc

        moving_image = nib.load(str(moving_path))
        if moving_image.ndim == 3:
            registered_image = apply_transform_to_path(
                moving_path,
                transform_parameter_object,
                fixed_path,
            )
        elif moving_image.ndim == 4:
            registered_volumes = []
            for volume_index in range(moving_image.shape[3]):
                volume_image = nib.Nifti1Image(
                    np.asarray(moving_image.dataobj[..., volume_index]),
                    moving_image.affine,
                    moving_image.header,
                )
                volume_path = (
                    temp_root
                    / f"{nifti_stem(moving_path)}_vol{volume_index:04d}.nii.gz"
                )
                save_volume(volume_image, volume_path)
                transformed = apply_transform_to_path(
                    volume_path,
                    transform_parameter_object,
                    fixed_path,
                )
                registered_volumes.append(np.asarray(transformed.dataobj))
                transformed_header = transformed.header
                transformed_affine = transformed.affine
            stacked = np.stack(registered_volumes, axis=3)
            registered_image = nib.Nifti1Image(
                stacked, transformed_affine, transformed_header
            )
        else:
            raise ValueError(
                f"Unsupported image dimensionality for registration: {moving_path} ({moving_image.ndim}D)"
            )

        return registered_image, transform_parameter_object


def describe_transform(transform_name: str, requested_mode: str) -> tuple[str, str]:
    return transform_name, requested_mode


def register_entry(
    fixed_path: Path,
    fixed_reference_name: str,
    entry: SequenceEntry,
    input_root: Path,
    output_root: Path,
    suffix: str,
    fixed_mask_path: Path | None = None,
    registration_mode: str | None = None,
) -> tuple[Path, object | None]:
    destination_nifti = output_nifti_path(input_root, output_root, entry, suffix)
    destination_nifti.parent.mkdir(parents=True, exist_ok=True)

    transform_mode = registration_mode or determine_registration_mode(entry)
    print(
        f"  [REG] {entry.nifti_path.name} -> {Path(fixed_path).name} ({transform_mode})"
    )
    registered_image, transform_parameter_object = register_with_itk_elastix(
        fixed_path=fixed_path,
        moving_path=entry.nifti_path,
        fixed_mask_path=fixed_mask_path,
        registration_label=transform_mode,
    )
    nib.save(registered_image, str(destination_nifti))
    transform_name, registration_mode = describe_transform(
        "in_memory_only",
        transform_mode,
    )
    copy_json_sidecar(
        entry.json_path,
        output_json_path(destination_nifti),
        fixed_reference_name,
        transform_name,
        registration_mode,
    )
    return destination_nifti, transform_parameter_object


def log_registration_failure(entry: SequenceEntry, fixed_path: Path, exc: Exception):
    print(f"  [FAIL] {entry.nifti_path.name} -> {fixed_path.name}: {exc}")


# Alignment


@dataclass(frozen=True)
class ScoreContext:
    fixed_data: Any
    fixed_scaled: Any
    fixed_gradient: Any
    fixed_mask: Any | None
    score_mask: Any | None
    overlap_mask: Any | None


@dataclass(frozen=True)
class RegisteredCandidate:
    entry: SequenceEntry
    registered_image: Any
    transform_parameter_object: Any | None
    registration_mode: str
    score: float
    b_value: float | None
    source_description: str


@dataclass(frozen=True)
class ScoredOption:
    mode: str
    registered_image: Any
    transform_parameter_object: Any | None
    score: float
    source_description: str


@dataclass(frozen=True)
class ADCOption:
    mode: str
    registered_image: Any
    score: float
    source_description: str


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Register sequences to the local T2 reference using itk-elastix. "
            "DWI and ADC can keep the identity resample when it "
            "scores as well as or better than rigid registration. The best-scoring DWI "
            "candidate is then used as the ADC reuse source when a reusable transform exists. "
            "Early and Peak enhancement are registered directly to T2."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=Path.cwd(),
        help="Root folder containing NIfTI files and optional dcm2niix JSON sidecars.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional separate output root. If omitted, registered files are written next to the originals.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_reg",
        help="Suffix added to registered NIfTI filenames.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned registrations without writing output files.",
    )
    parser.add_argument(
        "--diffusion-source-mode",
        choices=("best_registered", "low_b_priority"),
        default="best_registered",
        help=(
            "How to choose the DWI transform reused for ADC. "
            "`best_registered` picks the successful DWI with the best score against T2. "
            "`low_b_priority` keeps the old b0/b50/b100 preference."
        ),
    )
    parser.add_argument(
        "--diffusion-source-bvalue",
        type=float,
        default=None,
        help=(
            "Optional override for the ADC reuse source. "
            "When set, the successful DWI candidate closest to this b-value is reused for ADC."
        ),
    )
    parser.add_argument(
        "--adc-reuse-score-margin",
        type=float,
        default=0.01,
        help=(
            "If ADC reuse is within this combined reliability-score margin of direct ADC registration, "
            "prefer the reused DWI transform to keep the diffusion family consistent."
        ),
    )
    parser.add_argument(
        "--identity-score-margin",
        type=float,
        default=0.01,
        help=(
            "If the identity resample is within this combined reliability-score margin "
            "of the best transformed option, keep the identity result."
        ),
    )
    return parser.parse_args()


def is_skipped_case_folder(case_key: Path) -> bool:
    return any(part.upper() == "DCE" for part in case_key.parts)


def discover_sequences_skip_dce(
    input_root: Path,
    generated_suffix: str,
) -> dict[Path, list[SequenceEntry]]:
    groups: dict[Path, list[SequenceEntry]] = {}

    for current_root, dirnames, filenames in os.walk(input_root):
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if dirname.upper() != "DCE" and dirname != "Registered_to_T2"
        ]

        current_dir = Path(current_root)
        relative_parent = current_dir.relative_to(input_root)
        if is_skipped_case_folder(relative_parent):
            continue

        for filename in sorted(filenames):
            nifti_path = current_dir / filename
            if not is_nifti_file(nifti_path):
                continue
            if generated_suffix and nifti_stem.endswith(generated_suffix):
                continue

            json_path = nifti_path.with_suffix(".json")
            if nifti_path.name.endswith(".nii.gz"):
                json_path = nifti_path.with_name(f"{nifti_stem(nifti_path)}.json")
            if not json_path.exists():
                json_path = None

            metadata = load_json(json_path)
            is_dwi = looks_like_dwi(nifti_path, metadata)
            entry = SequenceEntry(
                nifti_path=nifti_path,
                json_path=json_path,
                relative_parent=relative_parent,
                is_t2=looks_like_t2(nifti_path, metadata),
                is_case_mask=looks_like_case_mask(nifti_path),
                is_adc=looks_like_adc(nifti_path, metadata),
                is_dwi=is_dwi,
                is_b0=is_dwi and looks_like_b0(nifti_path, metadata),
                is_t1=looks_like_t1(nifti_path, metadata),
                is_early_enhancement=looks_like_early_enhancement(nifti_path, metadata),
                is_peak_enhancement=looks_like_peak_enhancement(nifti_path, metadata),
            )
            groups.setdefault(relative_parent, []).append(entry)

    return groups


def extract_3d_data(image) -> Any:
    require_nifti_deps()
    data = np.asarray(image.dataobj)
    if image.ndim == 4:
        data = data[..., 0]
    elif image.ndim != 3:
        raise ValueError(f"Unsupported image dimensionality for scoring: {image.ndim}D")
    return np.asarray(data, dtype=np.float32)


def build_scoring_mask(mask_data, reference_image, dilation_mm: float = 10.0):
    if mask_data is None:
        return None
    if ndimage is None:
        return mask_data

    spacing = reference_image.header.get_zooms()[:3]
    dilation_iterations = [
        max(1, int(round(dilation_mm / max(float(axis_spacing), 1e-3))))
        for axis_spacing in spacing
    ]
    structure = np.ones(
        tuple(2 * iterations + 1 for iterations in dilation_iterations), dtype=bool
    )
    return ndimage.binary_dilation(mask_data, structure=structure)


def robust_rescale(data, valid_mask, lower_pct: float = 1.0, upper_pct: float = 99.0):
    values = np.asarray(data[valid_mask], dtype=np.float32)
    if values.size == 0:
        raise ValueError("No valid voxels available for robust rescaling.")

    lower = float(np.percentile(values, lower_pct))
    upper = float(np.percentile(values, upper_pct))
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("Robust rescaling encountered non-finite percentile bounds.")
    if upper <= lower + 1e-6:
        mean = float(values.mean())
        std = float(values.std())
        if std <= 1e-6:
            std = 1.0
        scaled = (np.asarray(data, dtype=np.float32) - mean) / std
        scaled = 0.5 + 0.2 * scaled
        return np.clip.astype(np.float32, copy=False)

    clipped = np.clip(np.asarray(data, dtype=np.float32), lower, upper)
    scaled = (clipped - lower) / (upper - lower)
    scaled[~np.isfinite(scaled)] = 0.0
    return scaled.astype(np.float32, copy=False)


def gradient_magnitude(data):
    working = np.asarray(data, dtype=np.float32)
    if ndimage is not None:
        working = ndimage.gaussian_filter(working, sigma=0.75)
    gradients = np.gradient(working)
    squared = np.zeros_like(working, dtype=np.float32)
    for gradient in gradients:
        squared += np.asarray(gradient, dtype=np.float32) ** 2
    return np.sqrt.astype(np.float32, copy=False)


def downsample_pair(
    fixed_values, moving_values, max_voxels: int = 750_000
) -> tuple[Any, Any]:
    if fixed_values.size > max_voxels:
        step = int(math.ceil(fixed_values.size / max_voxels))
        fixed_values = fixed_values[::step]
        moving_values = moving_values[::step]
    return fixed_values, moving_values


def edge_agreement_score(fixed_gradient, moving_gradient, valid_mask) -> float:
    fixed_values = np.asarray.ravel()
    moving_values = np.asarray.ravel()
    fixed_values, moving_values = downsample_pair(
        fixed_values, moving_values, max_voxels=400_000
    )

    if fixed_values.size < 128:
        return 0.5

    fixed_std = float(fixed_values.std())
    moving_std = float(moving_values.std())
    if fixed_std <= 1e-6 or moving_std <= 1e-6:
        return 0.5

    correlation = float(np.corrcoef(fixed_values, moving_values)[0, 1])
    if not math.isfinite(correlation):
        return 0.5
    return float(min(1.0, max(0.0, 0.5 * (correlation + 1.0))))


def signal_overlap_ratio(moving_data, support_mask) -> float:
    if support_mask is None or np.count_nonzero(support_mask) == 0:
        return 1.0
    support = np.asarray(support_mask, dtype=bool)
    moving_present = np.isfinite(moving_data) & (np.abs(moving_data) > 1e-6)
    overlap = np.count_nonzero(moving_present & support)
    total = np.count_nonzero(support)
    if total == 0:
        return 1.0
    return float(overlap / total)


def load_score_context(fixed_path: Path, fixed_mask_path: Path | None) -> ScoreContext:
    require_nifti_deps()
    fixed_image = nib.load(str(fixed_path))
    fixed_data = extract_3d_data(fixed_image)

    fixed_mask = None
    score_mask = None
    overlap_mask = None
    if fixed_mask_path is not None:
        try:
            mask_image = nib.load(str(fixed_mask_path))
            mask_data = extract_3d_data(mask_image) > 0
            if mask_data.shape != fixed_data.shape:
                print(
                    f"[WARN] Ignoring mask {fixed_mask_path.name} for scoring because "
                    f"its shape {mask_data.shape} does not match T2 shape {fixed_data.shape}."
                )
            elif not np.any(mask_data):
                print(f"[WARN] Ignoring empty scoring mask: {fixed_mask_path.name}")
            else:
                fixed_mask = mask_data
                score_mask = build_scoring_mask(
                    mask_data, fixed_image, dilation_mm=10.0
                )
                if score_mask is None or not np.any(score_mask):
                    score_mask = mask_data
                overlap_mask = (
                    mask_data if np.count_nonzero(mask_data) >= 512 else score_mask
                )
                if overlap_mask is not None and np.count_nonzero(overlap_mask) < 128:
                    overlap_mask = score_mask
                if score_mask is not None and np.count_nonzero(
                    score_mask
                ) > np.count_nonzero(mask_data):
                    print(
                        f"[INFO] Expanded scoring mask from {np.count_nonzero(mask_data)} to "
                        f"{np.count_nonzero(score_mask)} voxels for more reliable score comparison."
                    )
        except Exception as exc:
            print(f"[WARN] Failed to load scoring mask {fixed_mask_path}: {exc}")

    fixed_valid = np.isfinite(fixed_data)
    if score_mask is not None:
        fixed_valid &= score_mask
    elif fixed_mask is not None:
        fixed_valid &= fixed_mask
    else:
        fixed_valid &= fixed_data != 0

    if np.count_nonzero(fixed_valid) < 512:
        fixed_valid = np.isfinite(fixed_data)

    fixed_scaled = robust_rescale(fixed_data, fixed_valid)
    fixed_gradient = gradient_magnitude(fixed_scaled)

    return ScoreContext(
        fixed_data=fixed_data,
        fixed_scaled=fixed_scaled,
        fixed_gradient=fixed_gradient,
        fixed_mask=fixed_mask,
        score_mask=score_mask,
        overlap_mask=overlap_mask,
    )


def score_image_components(
    score_context: ScoreContext, moving_image
) -> tuple[float, float, float, float]:
    moving_data = extract_3d_data(moving_image)
    if moving_data.shape != score_context.fixed_data.shape:
        raise ValueError(
            f"Registered image shape {moving_data.shape} does not match fixed T2 shape {score_context.fixed_data.shape}."
        )

    valid = np.isfinite(score_context.fixed_data) & np.isfinite(moving_data)
    if score_context.score_mask is not None:
        valid &= score_context.score_mask
    elif score_context.fixed_mask is not None:
        valid &= score_context.fixed_mask
    else:
        valid &= (score_context.fixed_data != 0) | (moving_data != 0)

    if np.count_nonzero(valid) < 512:
        valid = np.isfinite(score_context.fixed_data) & np.isfinite(moving_data)

    if np.count_nonzero(valid) < 512:
        raise ValueError("Too few valid voxels available for registration scoring.")

    moving_scaled = robust_rescale(moving_data, valid)
    moving_gradient = gradient_magnitude(moving_scaled)

    fixed_values = np.asarray.ravel()
    moving_values = np.asarray.ravel()
    fixed_values, moving_values = downsample_pair(fixed_values, moving_values)

    fixed_gradient_values = np.asarray.ravel()
    moving_gradient_values = np.asarray.ravel()
    fixed_gradient_values, moving_gradient_values = downsample_pair(
        fixed_gradient_values,
        moving_gradient_values,
        max_voxels=500_000,
    )

    intensity_nmi = normalized_mutual_information(fixed_values, moving_values, bins=96)
    gradient_nmi = normalized_mutual_information(
        fixed_gradient_values, moving_gradient_values, bins=64
    )
    edge_score = edge_agreement_score(
        score_context.fixed_gradient, moving_gradient, valid
    )
    support_mask = (
        score_context.overlap_mask
        if score_context.overlap_mask is not None
        else score_context.score_mask
    )
    overlap_ratio = signal_overlap_ratio(moving_data, support_mask)
    return intensity_nmi, gradient_nmi, edge_score, overlap_ratio


def normalized_mutual_information(fixed_values, moving_values, bins: int = 64) -> float:
    joint_histogram, _, _ = np.histogram2d(fixed_values, moving_values, bins=bins)
    joint_total = float(joint_histogram.sum())
    if joint_total <= 0.0:
        raise ValueError("Joint histogram is empty.")

    joint_probability = joint_histogram / joint_total
    fixed_probability = joint_probability.sum(axis=1)
    moving_probability = joint_probability.sum(axis=0)

    joint_nonzero = joint_probability > 0
    fixed_nonzero = fixed_probability > 0
    moving_nonzero = moving_probability > 0

    joint_entropy = -float(
        np.sum(
            joint_probability[joint_nonzero] * np.log(joint_probability[joint_nonzero])
        )
    )
    if joint_entropy <= 0.0:
        raise ValueError("Joint entropy is not positive.")

    fixed_entropy = -float(
        np.sum(
            fixed_probability[fixed_nonzero] * np.log(fixed_probability[fixed_nonzero])
        )
    )
    moving_entropy = -float(
        np.sum(
            moving_probability[moving_nonzero]
            * np.log(moving_probability[moving_nonzero])
        )
    )
    return (fixed_entropy + moving_entropy) / joint_entropy


def score_registered_image(score_context: ScoreContext, moving_image) -> float:
    intensity_nmi, gradient_nmi, edge_score, overlap_ratio = score_image_components(
        score_context, moving_image
    )
    return (
        0.45 * intensity_nmi
        + 0.30 * gradient_nmi
        + 0.15 * edge_score
        + 0.10 * overlap_ratio
    )


def entry_b_value(entry: SequenceEntry) -> float | None:
    metadata = load_json(entry.json_path)
    return diffusion_b_value(entry.nifti_path, metadata)


def format_b_value(b_value: float | None) -> str:
    if b_value is None:
        return "unknown_b"
    rounded = round(float(b_value))
    if abs(float(b_value) - rounded) <= 1e-6:
        return f"b{rounded}"
    return f"b{b_value:g}"


@lru_cache(maxsize=None)
def entry_sequence_text(nifti_path: Path, json_path: Path | None) -> str:
    metadata = load_json(json_path)
    return sequence_text(nifti_path, metadata)


def has_sequence_token(text: str, token: str) -> bool:
    return (
        re.search(rf"(?<![a-z0-9]){re.escape(token.lower())}(?![a-z0-9])", text)
        is not None
    )


def is_early_entry(entry: SequenceEntry) -> bool:
    if entry.is_early_enhancement:
        return True
    return has_sequence_token(
        entry_sequence_text(entry.nifti_path, entry.json_path), "early"
    )


def is_peak_entry(entry: SequenceEntry) -> bool:
    if entry.is_peak_enhancement:
        return True
    return has_sequence_token(
        entry_sequence_text(entry.nifti_path, entry.json_path), "peak"
    )


def low_b_priority(b_value: float | None) -> tuple[int, float]:
    if b_value_matches(b_value, 0.0, tolerance=1e-6):
        return 0, 0.0
    if b_value_matches(b_value, 50.0):
        return 1, 50.0
    if b_value_matches(b_value, 100.0):
        return 2, 100.0
    if b_value is None:
        return 4, float("inf")
    return 3, abs(float(b_value))


def register_diffusion_candidate(
    fixed_path: Path,
    moving_path: Path,
    fixed_mask_path: Path | None,
):
    # Reuse the more forgiving diffusion initialization path from V2 for every DWI candidate.
    return register_with_itk_elastix(
        fixed_path=fixed_path,
        moving_path=moving_path,
        fixed_mask_path=fixed_mask_path,
        registration_label="rigid_itk_elastix_b100_to_t2_diffusion_candidate",
    )


def register_to_t2_for_scoring(
    fixed_path: Path,
    moving_path: Path,
    fixed_mask_path: Path | None,
    *,
    registration_label: str,
):
    require_nifti_deps()
    moving_image = nib.load(str(moving_path))
    if moving_image.ndim == 3:
        return register_with_itk_elastix(
            fixed_path=fixed_path,
            moving_path=moving_path,
            fixed_mask_path=fixed_mask_path,
            registration_label=registration_label,
        )

    if moving_image.ndim != 4:
        raise ValueError(
            f"Unsupported image dimensionality for registration scoring: {moving_path} ({moving_image.ndim}D)"
        )

    with tempfile.TemporaryDirectory(prefix="score_reg_first_volume_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        first_volume_path = extract_first_volume(moving_path, temp_dir)
        return register_with_itk_elastix(
            fixed_path=fixed_path,
            moving_path=first_volume_path,
            fixed_mask_path=fixed_mask_path,
            registration_label=registration_label,
        )


def resample_image_to_fixed_identity(fixed_path: Path, moving_path: Path):
    require_nifti_deps()
    try:
        from nibabel.processing import resample_from_to
    except Exception as exc:
        raise ImportError(
            "Identity diffusion evaluation requires nibabel.processing and its scipy dependency."
        ) from exc

    fixed_image = nib.load(str(fixed_path))
    moving_image = nib.load(str(moving_path))

    if moving_image.ndim == 3:
        resampled = resample_from_to(moving_image, fixed_image, order=1, cval=0.0)
        data = np.asarray(resampled.dataobj, dtype=np.float32)
        header = fixed_image.header.copy()
        header.set_data_shape(data.shape)
        return nib.Nifti1Image(data, fixed_image.affine, header)

    if moving_image.ndim == 4:
        volumes = []
        for volume_index in range(moving_image.shape[3]):
            volume_image = nib.Nifti1Image(
                np.asarray(moving_image.dataobj[..., volume_index]),
                moving_image.affine,
                moving_image.header,
            )
            resampled = resample_from_to(volume_image, fixed_image, order=1, cval=0.0)
            volumes.append(np.asarray(resampled.dataobj, dtype=np.float32))

        stacked = np.stack(volumes, axis=3)
        header = moving_image.header.copy()
        header.set_data_shape(stacked.shape)
        moving_zooms = list(moving_image.header.get_zooms())
        spatial_zooms = list(fixed_image.header.get_zooms()[:3])
        time_zoom = moving_zooms[3] if len(moving_zooms) > 3 else 1.0
        header.set_zooms(tuple(spatial_zooms + [time_zoom]))
        return nib.Nifti1Image(stacked, fixed_image.affine, header)

    raise ValueError(
        f"Unsupported image dimensionality for identity resampling: {moving_path} ({moving_image.ndim}D)"
    )


def resample_image_to_fixed_identity_for_scoring(fixed_path: Path, moving_path: Path):
    require_nifti_deps()
    moving_image = nib.load(str(moving_path))
    if moving_image.ndim == 3:
        return resample_image_to_fixed_identity(fixed_path, moving_path)

    if moving_image.ndim != 4:
        raise ValueError(
            f"Unsupported image dimensionality for identity scoring: {moving_path} ({moving_image.ndim}D)"
        )

    with tempfile.TemporaryDirectory(
        prefix="identity_score_first_volume_"
    ) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        first_volume_path = extract_first_volume(moving_path, temp_dir)
        return resample_image_to_fixed_identity(fixed_path, first_volume_path)


def save_registered_image(
    *,
    fixed_reference_name: str,
    entry: SequenceEntry,
    registered_image,
    input_root: Path,
    output_root: Path,
    suffix: str,
    registration_mode: str,
):
    destination_nifti = output_nifti_path(input_root, output_root, entry, suffix)
    destination_nifti.parent.mkdir(parents=True, exist_ok=True)
    nib.save(registered_image, str(destination_nifti))
    copy_json_sidecar(
        entry.json_path,
        output_json_path(destination_nifti),
        fixed_reference_name,
        "in_memory_only",
        registration_mode,
    )
    return destination_nifti


def apply_existing_transform_full(
    moving_path: Path,
    transform_parameter_object,
    reference_path: Path,
):
    require_nifti_deps()
    moving_image = nib.load(str(moving_path))
    if moving_image.ndim == 3:
        return apply_transform_to_path(
            moving_path, transform_parameter_object, reference_path
        )

    if moving_image.ndim != 4:
        raise ValueError(
            f"Unsupported image dimensionality for transform application: {moving_path} ({moving_image.ndim}D)"
        )

    with tempfile.TemporaryDirectory(
        prefix="apply_existing_transform_full_"
    ) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        registered_volumes = []
        transformed_header = None
        transformed_affine = None
        for volume_index in range(moving_image.shape[3]):
            volume_image = nib.Nifti1Image(
                np.asarray(moving_image.dataobj[..., volume_index]),
                moving_image.affine,
                moving_image.header,
            )
            volume_path = (
                temp_dir / f"{nifti_stem(moving_path)}_vol{volume_index:04d}.nii.gz"
            )
            save_volume(volume_image, volume_path)
            transformed = apply_transform_to_path(
                volume_path,
                transform_parameter_object,
                reference_path,
            )
            registered_volumes.append(np.asarray(transformed.dataobj))
            transformed_header = transformed.header
            transformed_affine = transformed.affine

        stacked = np.stack(registered_volumes, axis=3)
        header = moving_image.header.copy()
        header.set_data_shape(stacked.shape)
        moving_zooms = list(moving_image.header.get_zooms())
        reference_image = nib.load(str(reference_path))
        spatial_zooms = list(reference_image.header.get_zooms()[:3])
        time_zoom = moving_zooms[3] if len(moving_zooms) > 3 else 1.0
        header.set_zooms(tuple(spatial_zooms + [time_zoom]))
        return nib.Nifti1Image(
            stacked, transformed_affine, transformed_header or header
        )


def apply_existing_transform_for_scoring(
    moving_path: Path,
    transform_parameter_object,
    reference_path: Path,
):
    require_nifti_deps()
    moving_image = nib.load(str(moving_path))
    if moving_image.ndim == 3:
        return apply_transform_to_path(
            moving_path, transform_parameter_object, reference_path
        )

    if moving_image.ndim != 4:
        raise ValueError(
            f"Unsupported image dimensionality for transform scoring: {moving_path} ({moving_image.ndim}D)"
        )

    with tempfile.TemporaryDirectory(prefix="adc_transform_score_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        first_volume_path = extract_first_volume(moving_path, temp_dir)
        return apply_transform_to_path(
            first_volume_path, transform_parameter_object, reference_path
        )


def materialize_registered_image_for_output(
    *,
    moving_path: Path,
    reference_path: Path,
    registered_image,
    transform_parameter_object,
):
    require_nifti_deps()
    moving_image = nib.load(str(moving_path))
    if moving_image.ndim == 3 or registered_image.ndim == moving_image.ndim:
        return registered_image
    if transform_parameter_object is None:
        return resample_image_to_fixed_identity(reference_path, moving_path)
    return apply_existing_transform_full(
        moving_path, transform_parameter_object, reference_path
    )


def rank_diffusion_candidates(candidates: list[RegisteredCandidate]):
    return sorted(
        candidates,
        key=lambda item: (
            -item.score if math.isfinite(item.score) else float("inf"),
            low_b_priority(item.b_value),
            item.entry.nifti_path.name.lower(),
        ),
    )


def select_diffusion_source(
    candidates: list[RegisteredCandidate],
    *,
    diffusion_source_mode: str,
    diffusion_source_bvalue: float | None,
) -> RegisteredCandidate | None:
    if not candidates:
        return None

    ranked = rank_diffusion_candidates(candidates)
    print("  [DWI] ADC source candidates ranked by score:")
    for candidate in ranked:
        score_text = (
            f"{candidate.score:.4f}" if math.isfinite(candidate.score) else "unscored"
        )
        print(
            f"    {candidate.entry.nifti_path.name} | {format_b_value(candidate.b_value)} | "
            f"score={score_text} | {candidate.source_description}"
        )

    if diffusion_source_bvalue is not None:
        labeled_candidates = [
            candidate for candidate in candidates if candidate.b_value is not None
        ]
        if labeled_candidates:
            chosen = min(
                labeled_candidates,
                key=lambda item: (
                    abs(float(item.b_value) - diffusion_source_bvalue),
                    -item.score if math.isfinite(item.score) else float("inf"),
                    item.entry.nifti_path.name.lower(),
                ),
            )
            if not b_value_matches(chosen.b_value, diffusion_source_bvalue):
                print(
                    f"  [WARN] No exact DWI b-value match for requested b{diffusion_source_bvalue:g}; "
                    f"using {chosen.entry.nifti_path.name} ({format_b_value(chosen.b_value)})."
                )
            print(
                f"  [DWI] Selected ADC reuse source by requested b-value: "
                f"{chosen.entry.nifti_path.name} ({format_b_value(chosen.b_value)})"
            )
            return chosen

        print(
            f"  [WARN] No scored DWI candidate exposes a usable b-value; "
            f"falling back to --diffusion-source-mode={diffusion_source_mode}."
        )

    if diffusion_source_mode == "low_b_priority":
        chosen = sorted(
            candidates,
            key=lambda item: (
                low_b_priority(item.b_value),
                -item.score if math.isfinite(item.score) else float("inf"),
                item.entry.nifti_path.name.lower(),
            ),
        )[0]
        print(
            f"  [DWI] Selected ADC reuse source by low-b priority: "
            f"{chosen.entry.nifti_path.name} ({format_b_value(chosen.b_value)})"
        )
        return chosen

    chosen = ranked[0]
    print(
        f"  [DWI] Selected ADC reuse source by best score: "
        f"{chosen.entry.nifti_path.name} ({format_b_value(chosen.b_value)})"
    )
    return chosen


def choose_diffusion_candidate(
    *,
    entry: SequenceEntry,
    fixed_entry: SequenceEntry,
    fixed_mask_path: Path | None,
    score_context: ScoreContext,
    identity_score_margin: float,
    adc_source_candidate: RegisteredCandidate | None = None,
) -> RegisteredCandidate:
    b_value = entry_b_value(entry)
    identity_option = None
    direct_option = None
    adc_reuse_option = None

    try:
        identity_image = resample_image_to_fixed_identity_for_scoring(
            fixed_entry.nifti_path, entry.nifti_path
        )
        identity_score = score_registered_image(score_context, identity_image)
        print(
            f"  [DWI] {entry.nifti_path.name}: identity resample -> score={identity_score:.4f}"
        )
        identity_option = {
            "registered_image": identity_image,
            "transform_parameter_object": None,
            "registration_mode": "identity_resample_to_t2",
            "score": identity_score,
            "source_description": "identity resample",
        }
    except Exception as exc:
        print(
            f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
            f"identity DWI resample failed: {exc}"
        )

    if (
        adc_source_candidate is not None
        and adc_source_candidate.transform_parameter_object is not None
    ):
        try:
            reused_image = apply_existing_transform_for_scoring(
                entry.nifti_path,
                adc_source_candidate.transform_parameter_object,
                fixed_entry.nifti_path,
            )
            reuse_score = score_registered_image(score_context, reused_image)
            print(
                f"  [DWI] {entry.nifti_path.name}: reuse ADC transform from "
                f"{adc_source_candidate.entry.nifti_path.name} -> score={reuse_score:.4f} "
                f"(ADC direct score={adc_source_candidate.score:.4f})"
            )
            adc_reuse_option = {
                "registered_image": reused_image,
                "transform_parameter_object": adc_source_candidate.transform_parameter_object,
                "registration_mode": "rigid_itk_elastix_dwi_reuse_adc_transform",
                "score": reuse_score,
                "source_description": f"reuse ADC transform from {adc_source_candidate.entry.nifti_path.name}",
            }
        except Exception as exc:
            print(
                f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
                f"DWI reuse from ADC source {adc_source_candidate.entry.nifti_path.name} failed: {exc}"
            )

    try:
        direct_image, transform_parameter_object = register_to_t2_for_scoring(
            fixed_path=fixed_entry.nifti_path,
            moving_path=entry.nifti_path,
            fixed_mask_path=fixed_mask_path,
            registration_label="rigid_itk_elastix_b100_to_t2_diffusion_candidate",
        )
        direct_score = score_registered_image(score_context, direct_image)
        print(
            f"  [DWI] {entry.nifti_path.name}: direct DWI->T2 -> score={direct_score:.4f}"
        )
        direct_option = {
            "registered_image": direct_image,
            "transform_parameter_object": transform_parameter_object,
            "registration_mode": "rigid_itk_elastix_dwi_direct_to_t2",
            "score": direct_score,
            "source_description": "direct DWI registration",
        }
    except Exception as exc:
        print(
            f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
            f"direct DWI registration failed: {exc}"
        )

    if identity_option is None and direct_option is None:
        if adc_reuse_option is None:
            raise RuntimeError("No DWI registration option succeeded.")
        chosen = adc_reuse_option
    else:
        transformed_option = None
        if adc_reuse_option is not None and direct_option is not None:
            if adc_reuse_option["score"] >= direct_option["score"]:
                transformed_option = adc_reuse_option
            else:
                transformed_option = direct_option
        else:
            transformed_option = adc_reuse_option or direct_option

        if identity_option is not None and transformed_option is not None:
            if (
                identity_option["score"] + identity_score_margin
                >= transformed_option["score"]
            ):
                chosen = identity_option
            else:
                chosen = transformed_option
        elif identity_option is not None:
            chosen = identity_option
        else:
            chosen = transformed_option

    final_registered_image = materialize_registered_image_for_output(
        moving_path=entry.nifti_path,
        reference_path=fixed_entry.nifti_path,
        registered_image=chosen["registered_image"],
        transform_parameter_object=chosen["transform_parameter_object"],
    )

    print(
        f"  [DWI] Selected {chosen['source_description']} for {entry.nifti_path.name} "
        f"(score={chosen['score']:.4f})"
    )
    return RegisteredCandidate(
        entry=entry,
        registered_image=final_registered_image,
        transform_parameter_object=chosen["transform_parameter_object"],
        registration_mode=chosen["registration_mode"],
        score=chosen["score"],
        b_value=b_value,
        source_description=chosen["source_description"],
    )


def evaluate_direct_adc_source_candidates(
    *,
    adc_entries: list[SequenceEntry],
    fixed_entry: SequenceEntry,
    fixed_mask_path: Path | None,
    score_context: ScoreContext,
) -> list[RegisteredCandidate]:
    candidates: list[RegisteredCandidate] = []
    for entry in adc_entries:
        try:
            direct_image, transform_parameter_object = register_to_t2_for_scoring(
                fixed_path=fixed_entry.nifti_path,
                moving_path=entry.nifti_path,
                fixed_mask_path=fixed_mask_path,
                registration_label="rigid_itk_elastix_adc_to_t2",
            )
            direct_score = score_registered_image(score_context, direct_image)
            print(
                f"  [ADC] {entry.nifti_path.name}: direct ADC->T2 source candidate -> score={direct_score:.4f}"
            )
            candidates.append(
                RegisteredCandidate(
                    entry=entry,
                    registered_image=direct_image,
                    transform_parameter_object=transform_parameter_object,
                    registration_mode="rigid_itk_elastix_adc_direct_to_t2",
                    score=direct_score,
                    b_value=None,
                    source_description="direct ADC registration",
                )
            )
        except Exception as exc:
            print(
                f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
                f"direct ADC source evaluation failed: {exc}"
            )

    return candidates


def choose_best_adc_source_candidate(
    candidates: list[RegisteredCandidate],
) -> RegisteredCandidate | None:
    if not candidates:
        return None
    chosen = max(
        candidates, key=lambda item: (item.score, item.entry.nifti_path.name.lower())
    )
    print(
        f"  [ADC] Selected transform source candidate: {chosen.entry.nifti_path.name} "
        f"(direct score={chosen.score:.4f})"
    )
    return chosen


def choose_identity_or_direct_option(
    *,
    label: str,
    entry: SequenceEntry,
    fixed_entry: SequenceEntry,
    fixed_mask_path: Path | None,
    score_context: ScoreContext,
    identity_score_margin: float,
    direct_registration_mode: str,
    direct_source_description: str,
) -> ScoredOption:
    options: list[ScoredOption] = []

    try:
        identity_image = resample_image_to_fixed_identity_for_scoring(
            fixed_entry.nifti_path, entry.nifti_path
        )
        identity_score = score_registered_image(score_context, identity_image)
        print(
            f"  [{label}] {entry.nifti_path.name}: identity resample -> score={identity_score:.4f}"
        )
        options.append(
            ScoredOption(
                mode="identity_resample_to_t2",
                registered_image=identity_image,
                transform_parameter_object=None,
                score=identity_score,
                source_description="identity resample",
            )
        )
    except Exception as exc:
        print(
            f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
            f"identity {label} resample failed: {exc}"
        )

    try:
        direct_image, transform_parameter_object = register_to_t2_for_scoring(
            fixed_path=fixed_entry.nifti_path,
            moving_path=entry.nifti_path,
            fixed_mask_path=fixed_mask_path,
            registration_label=direct_registration_mode,
        )
        direct_score = score_registered_image(score_context, direct_image)
        print(
            f"  [{label}] {entry.nifti_path.name}: direct {label}->T2 -> score={direct_score:.4f}"
        )
        options.append(
            ScoredOption(
                mode=direct_registration_mode,
                registered_image=direct_image,
                transform_parameter_object=transform_parameter_object,
                score=direct_score,
                source_description=direct_source_description,
            )
        )
    except Exception as exc:
        print(
            f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
            f"direct {label} registration failed: {exc}"
        )

    if not options:
        raise RuntimeError(f"No {label} registration option succeeded.")

    identity_option = next(
        (option for option in options if option.mode == "identity_resample_to_t2"), None
    )
    direct_option = next(
        (option for option in options if option.mode == direct_registration_mode), None
    )

    if identity_option is not None and direct_option is not None:
        if identity_option.score + identity_score_margin >= direct_option.score:
            chosen = identity_option
        else:
            chosen = direct_option
    else:
        chosen = (
            identity_option
            or direct_option
            or max(options, key=lambda option: option.score)
        )

    final_registered_image = materialize_registered_image_for_output(
        moving_path=entry.nifti_path,
        reference_path=fixed_entry.nifti_path,
        registered_image=chosen.registered_image,
        transform_parameter_object=chosen.transform_parameter_object,
    )

    print(
        f"  [{label}] Selected {chosen.source_description} for {entry.nifti_path.name} "
        f"(score={chosen.score:.4f})"
    )
    return ScoredOption(
        mode=chosen.mode,
        registered_image=final_registered_image,
        transform_parameter_object=chosen.transform_parameter_object,
        score=chosen.score,
        source_description=chosen.source_description,
    )


def choose_adc_option(
    *,
    entry: SequenceEntry,
    fixed_entry: SequenceEntry,
    fixed_mask_path: Path | None,
    score_context: ScoreContext,
    source_candidate: RegisteredCandidate | None,
    direct_candidate: RegisteredCandidate | None,
    adc_reuse_score_margin: float,
    identity_score_margin: float,
) -> ADCOption:
    options: list[ADCOption] = []

    try:
        identity_image = resample_image_to_fixed_identity_for_scoring(
            fixed_entry.nifti_path, entry.nifti_path
        )
        identity_score = score_registered_image(score_context, identity_image)
        print(
            f"  [ADC] {entry.nifti_path.name}: identity resample -> score={identity_score:.4f}"
        )
        options.append(
            ADCOption(
                mode="identity_resample_to_t2",
                registered_image=identity_image,
                score=identity_score,
                source_description="identity resample",
            )
        )
    except Exception as exc:
        print(
            f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
            f"identity ADC resample failed: {exc}"
        )

    if (
        source_candidate is not None
        and source_candidate.transform_parameter_object is not None
    ):
        try:
            reused_image = apply_transform_to_path(
                entry.nifti_path,
                source_candidate.transform_parameter_object,
                fixed_entry.nifti_path,
            )
            reuse_score = score_registered_image(score_context, reused_image)
            reuse_mode = f"rigid_itk_elastix_adc_reuse_{format_b_value(source_candidate.b_value)}_transform"
            print(
                f"  [ADC] {entry.nifti_path.name}: reuse {source_candidate.entry.nifti_path.name} "
                f"({format_b_value(source_candidate.b_value)}) -> score={reuse_score:.4f}"
            )
            options.append(
                ADCOption(
                    mode=reuse_mode,
                    registered_image=reused_image,
                    score=reuse_score,
                    source_description=f"reuse {source_candidate.entry.nifti_path.name}",
                )
            )
        except Exception as exc:
            print(
                f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
                f"ADC reuse from {source_candidate.entry.nifti_path.name} failed: {exc}"
            )
    elif source_candidate is not None:
        print(
            f"  [ADC] {entry.nifti_path.name}: selected DWI source "
            f"{source_candidate.entry.nifti_path.name} kept identity, so ADC reuse reduces to identity."
        )

    try:
        if direct_candidate is not None:
            direct_image = direct_candidate.registered_image
            direct_score = direct_candidate.score
            print(
                f"  [ADC] {entry.nifti_path.name}: reuse cached direct ADC->T2 score={direct_score:.4f}"
            )
        else:
            direct_image, _ = register_to_t2_for_scoring(
                fixed_path=fixed_entry.nifti_path,
                moving_path=entry.nifti_path,
                fixed_mask_path=fixed_mask_path,
                registration_label="rigid_itk_elastix_adc_to_t2",
            )
            direct_score = score_registered_image(score_context, direct_image)
            print(
                f"  [ADC] {entry.nifti_path.name}: direct ADC->T2 -> score={direct_score:.4f}"
            )
        options.append(
            ADCOption(
                mode="rigid_itk_elastix_adc_direct_to_t2",
                registered_image=direct_image,
                score=direct_score,
                source_description="direct ADC registration",
            )
        )
    except Exception as exc:
        print(
            f"  [FAIL] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name}: "
            f"direct ADC registration failed: {exc}"
        )

    if not options:
        raise RuntimeError("No ADC registration option succeeded.")

    identity_option = next(
        (option for option in options if option.mode == "identity_resample_to_t2"), None
    )
    direct_option = next(
        (
            option
            for option in options
            if option.mode == "rigid_itk_elastix_adc_direct_to_t2"
        ),
        None,
    )
    reuse_option = next(
        (
            option
            for option in options
            if option.mode
            not in {"identity_resample_to_t2", "rigid_itk_elastix_adc_direct_to_t2"}
        ),
        None,
    )

    transformed_option = None
    if reuse_option is not None and direct_option is not None:
        if reuse_option.score + adc_reuse_score_margin >= direct_option.score:
            transformed_option = reuse_option
        else:
            transformed_option = direct_option
    elif reuse_option is not None:
        transformed_option = reuse_option
    elif direct_option is not None:
        transformed_option = direct_option

    if identity_option is not None and transformed_option is not None:
        if identity_option.score + identity_score_margin >= transformed_option.score:
            chosen = ADCOption(
                mode=identity_option.mode,
                registered_image=materialize_registered_image_for_output(
                    moving_path=entry.nifti_path,
                    reference_path=fixed_entry.nifti_path,
                    registered_image=identity_option.registered_image,
                    transform_parameter_object=None,
                ),
                score=identity_option.score,
                source_description=identity_option.source_description,
            )
        else:
            chosen_transform = None
            if (
                reuse_option is not None
                and transformed_option.mode == reuse_option.mode
                and source_candidate is not None
            ):
                chosen_transform = source_candidate.transform_parameter_object
            elif (
                direct_option is not None
                and transformed_option.mode == direct_option.mode
                and direct_candidate is not None
            ):
                chosen_transform = direct_candidate.transform_parameter_object
            chosen = ADCOption(
                mode=transformed_option.mode,
                registered_image=materialize_registered_image_for_output(
                    moving_path=entry.nifti_path,
                    reference_path=fixed_entry.nifti_path,
                    registered_image=transformed_option.registered_image,
                    transform_parameter_object=chosen_transform,
                ),
                score=transformed_option.score,
                source_description=transformed_option.source_description,
            )
    elif identity_option is not None:
        chosen = ADCOption(
            mode=identity_option.mode,
            registered_image=materialize_registered_image_for_output(
                moving_path=entry.nifti_path,
                reference_path=fixed_entry.nifti_path,
                registered_image=identity_option.registered_image,
                transform_parameter_object=None,
            ),
            score=identity_option.score,
            source_description=identity_option.source_description,
        )
    else:
        fallback = transformed_option or max(options, key=lambda option: option.score)
        fallback_transform = None
        if (
            reuse_option is not None
            and fallback.mode == reuse_option.mode
            and source_candidate is not None
        ):
            fallback_transform = source_candidate.transform_parameter_object
        elif (
            direct_option is not None
            and fallback.mode == direct_option.mode
            and direct_candidate is not None
        ):
            fallback_transform = direct_candidate.transform_parameter_object
        chosen = ADCOption(
            mode=fallback.mode,
            registered_image=materialize_registered_image_for_output(
                moving_path=entry.nifti_path,
                reference_path=fixed_entry.nifti_path,
                registered_image=fallback.registered_image,
                transform_parameter_object=fallback_transform,
            ),
            score=fallback.score,
            source_description=fallback.source_description,
        )

    print(
        f"  [ADC] Selected {chosen.source_description} for {entry.nifti_path.name} "
        f"(score={chosen.score:.4f})"
    )
    return chosen


def print_dry_run_plan(
    *,
    entries: list[SequenceEntry],
    fixed_entry: SequenceEntry,
    has_dwi_candidates: bool,
    has_adc_candidates: bool,
):
    early_entry_paths = {entry.nifti_path for entry in entries if is_early_entry(entry)}
    peak_entry_paths = {
        entry.nifti_path
        for entry in entries
        if entry.nifti_path not in early_entry_paths and is_peak_entry(entry)
    }
    for entry in entries:
        if entry.is_t2:
            action = "skip T2"
        elif entry.is_case_mask:
            action = "skip mask"
        elif entry.nifti_path in early_entry_paths:
            action = f"choose better of identity resample vs rigid_itk_elastix_early_direct_to_t2 -> {fixed_entry.nifti_path.name}"
        elif entry.nifti_path in peak_entry_paths:
            action = f"choose better of identity resample vs rigid_itk_elastix_peak_direct_to_t2 -> {fixed_entry.nifti_path.name}"
        elif entry.is_dwi:
            action = (
                "choose better of identity resample vs direct DWI->T2 vs reuse best direct ADC->T2 transform, "
                "then score as ADC source candidate"
                if has_adc_candidates
                else "choose better of identity resample vs rigid DWI->T2, then score as ADC source candidate"
            )
        elif entry.is_adc:
            action = (
                "choose better of identity resample vs direct ADC->T2 vs reuse selected DWI transform"
                if has_dwi_candidates
                else f"choose better of identity resample vs rigid_itk_elastix_adc_direct_to_t2 -> {fixed_entry.nifti_path.name}"
            )
        elif entry.is_t1:
            action = f"choose better of identity resample vs rigid_itk_elastix_t1_to_t2 -> {fixed_entry.nifti_path.name}"
        else:
            action = (
                f"{determine_registration_mode(entry)} -> {fixed_entry.nifti_path.name}"
            )
        print(f"  [PLAN] {entry.nifti_path.name}: {action}")


def process_case(
    *,
    case_key: Path,
    entries: list[SequenceEntry],
    input_root: Path,
    output_root: Path,
    suffix: str,
    dry_run: bool,
    diffusion_source_mode: str,
    diffusion_source_bvalue: float | None,
    adc_reuse_score_margin: float,
    identity_score_margin: float,
):
    t2_entries = [entry for entry in entries if entry.is_t2]
    if not t2_entries:
        print(f"[SKIP] No T2 reference found in {case_key}")
        return
    if len(t2_entries) > 1:
        names = ", ".join(entry.nifti_path.name for entry in t2_entries)
        print(f"[SKIP] Multiple T2 candidates in {case_key}: {names}")
        return

    fixed_entry = t2_entries[0]
    print(f"[CASE] {case_key} | T2 reference: {fixed_entry.nifti_path.name}")

    dwi_entries = [entry for entry in entries if entry.is_dwi and not entry.is_t2]
    adc_entries = [entry for entry in entries if entry.is_adc and not entry.is_t2]
    if dry_run:
        print_dry_run_plan(
            entries=entries,
            fixed_entry=fixed_entry,
            has_dwi_candidates=bool(dwi_entries),
            has_adc_candidates=bool(adc_entries),
        )
        return

    early_entries = [entry for entry in entries if is_early_entry(entry)]
    early_entry_paths = {entry.nifti_path for entry in early_entries}
    peak_entries = [
        entry
        for entry in entries
        if entry.nifti_path not in early_entry_paths and is_peak_entry(entry)
    ]
    dynamic_entry_paths = {entry.nifti_path for entry in early_entries + peak_entries}
    t1_entries = [
        entry
        for entry in entries
        if entry.is_t1
        and not entry.is_t2
        and entry.nifti_path not in dynamic_entry_paths
    ]
    other_entries = [
        entry
        for entry in entries
        if not entry.is_t2
        and not entry.is_case_mask
        and not entry.is_adc
        and not entry.is_dwi
        and not entry.is_t1
        and entry.nifti_path not in dynamic_entry_paths
    ]
    case_mask_entries = [entry for entry in entries if entry.is_case_mask]
    fixed_mask_entry = choose_fixed_mask_entry(case_mask_entries)
    fixed_mask_path = (
        fixed_mask_entry.nifti_path if fixed_mask_entry is not None else None
    )

    for entry in case_mask_entries:
        print(f"  [SKIP] Leaving mask unchanged: {entry.nifti_path.name}")
    print(f"  [SKIP] Leaving T2 unchanged: {fixed_entry.nifti_path.name}")

    score_context = load_score_context(fixed_entry.nifti_path, fixed_mask_path)
    adc_direct_candidates = evaluate_direct_adc_source_candidates(
        adc_entries=adc_entries,
        fixed_entry=fixed_entry,
        fixed_mask_path=fixed_mask_path,
        score_context=score_context,
    )
    adc_direct_candidates_by_path = {
        candidate.entry.nifti_path: candidate for candidate in adc_direct_candidates
    }
    adc_source_candidate = choose_best_adc_source_candidate(adc_direct_candidates)

    dwi_candidates: list[RegisteredCandidate] = []
    for entry in dwi_entries:
        try:
            print(
                f"  [REG] {entry.nifti_path.name} -> {fixed_entry.nifti_path.name} "
                f"(evaluate identity vs direct DWI->T2"
                f"{' vs reuse ADC transform' if adc_source_candidate is not None else ''})"
            )
            chosen_candidate = choose_diffusion_candidate(
                entry=entry,
                fixed_entry=fixed_entry,
                fixed_mask_path=fixed_mask_path,
                score_context=score_context,
                identity_score_margin=identity_score_margin,
                adc_source_candidate=adc_source_candidate,
            )
            save_registered_image(
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=entry,
                registered_image=chosen_candidate.registered_image,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                registration_mode=chosen_candidate.registration_mode,
            )
            dwi_candidates.append(chosen_candidate)
        except Exception as exc:
            log_registration_failure(entry, fixed_entry.nifti_path, exc)

    source_candidate = select_diffusion_source(
        dwi_candidates,
        diffusion_source_mode=diffusion_source_mode,
        diffusion_source_bvalue=diffusion_source_bvalue,
    )

    for entry in adc_entries:
        try:
            adc_option = choose_adc_option(
                entry=entry,
                fixed_entry=fixed_entry,
                fixed_mask_path=fixed_mask_path,
                score_context=score_context,
                source_candidate=source_candidate,
                direct_candidate=adc_direct_candidates_by_path.get(entry.nifti_path),
                adc_reuse_score_margin=adc_reuse_score_margin,
                identity_score_margin=identity_score_margin,
            )
            save_registered_image(
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=entry,
                registered_image=adc_option.registered_image,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                registration_mode=adc_option.mode,
            )
        except Exception as exc:
            log_registration_failure(entry, fixed_entry.nifti_path, exc)

    t1_entry = choose_preferred_entry(t1_entries, "T1")
    additional_t1_entries = [entry for entry in t1_entries if entry != t1_entry]
    if t1_entry is not None:
        try:
            t1_option = choose_identity_or_direct_option(
                label="T1",
                entry=t1_entry,
                fixed_entry=fixed_entry,
                fixed_mask_path=fixed_mask_path,
                score_context=score_context,
                identity_score_margin=identity_score_margin,
                direct_registration_mode="rigid_itk_elastix_t1_to_t2",
                direct_source_description="direct T1 registration",
            )
            save_registered_image(
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=t1_entry,
                registered_image=t1_option.registered_image,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                registration_mode=t1_option.mode,
            )
        except Exception as exc:
            log_registration_failure(t1_entry, fixed_entry.nifti_path, exc)

    for entry in early_entries:
        try:
            early_option = choose_identity_or_direct_option(
                label="EARLY",
                entry=entry,
                fixed_entry=fixed_entry,
                fixed_mask_path=fixed_mask_path,
                score_context=score_context,
                identity_score_margin=identity_score_margin,
                direct_registration_mode="rigid_itk_elastix_early_direct_to_t2",
                direct_source_description="direct Early registration",
            )
            save_registered_image(
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=entry,
                registered_image=early_option.registered_image,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                registration_mode=early_option.mode,
            )
        except Exception as exc:
            log_registration_failure(entry, fixed_entry.nifti_path, exc)

    for entry in peak_entries:
        try:
            peak_option = choose_identity_or_direct_option(
                label="PEAK",
                entry=entry,
                fixed_entry=fixed_entry,
                fixed_mask_path=fixed_mask_path,
                score_context=score_context,
                identity_score_margin=identity_score_margin,
                direct_registration_mode="rigid_itk_elastix_peak_direct_to_t2",
                direct_source_description="direct Peak registration",
            )
            save_registered_image(
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=entry,
                registered_image=peak_option.registered_image,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                registration_mode=peak_option.mode,
            )
        except Exception as exc:
            log_registration_failure(entry, fixed_entry.nifti_path, exc)

    for entry in additional_t1_entries:
        try:
            t1_option = choose_identity_or_direct_option(
                label="T1",
                entry=entry,
                fixed_entry=fixed_entry,
                fixed_mask_path=fixed_mask_path,
                score_context=score_context,
                identity_score_margin=identity_score_margin,
                direct_registration_mode="rigid_itk_elastix_t1_to_t2",
                direct_source_description="direct T1 registration",
            )
            save_registered_image(
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=entry,
                registered_image=t1_option.registered_image,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                registration_mode=t1_option.mode,
            )
        except Exception as exc:
            log_registration_failure(entry, fixed_entry.nifti_path, exc)

    for entry in other_entries:
        try:
            register_entry(
                fixed_path=fixed_entry.nifti_path,
                fixed_reference_name=fixed_entry.nifti_path.name,
                entry=entry,
                input_root=input_root,
                output_root=output_root,
                suffix=suffix,
                fixed_mask_path=fixed_mask_path,
            )
        except Exception as exc:
            log_registration_failure(entry, fixed_entry.nifti_path, exc)


def main():
    args = parse_args()
    input_root = args.input.resolve()
    output_root = (args.output or input_root).resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_root}")

    if not args.dry_run:
        require_nifti_deps()
        require_itk_elastix()

    groups = discover_sequences_skip_dce(input_root, args.suffix)
    if not groups:
        print(f"[INFO] No NIfTI files found under {input_root}")
        return

    print(
        f"[INFO] Found {sum(len(entries) for entries in groups.values())} NIfTI files in {len(groups)} folder(s)"
    )
    if output_root == input_root:
        print(
            f"[INFO] Same-folder mode: registered files will be written next to originals under {input_root}"
        )
    else:
        print(
            f"[INFO] Separate-output mode: registered files will be written under {output_root}"
        )
    print(f"[INFO] Diffusion source mode: {args.diffusion_source_mode}")
    if args.diffusion_source_bvalue is not None:
        print(
            f"[INFO] Requested ADC reuse source b-value: b{args.diffusion_source_bvalue:g}"
        )
    print(f"[INFO] Identity score margin: {args.identity_score_margin:g}")
    if not args.dry_run and output_root != input_root:
        output_root.mkdir(parents=True, exist_ok=True)

    for case_key, entries in sorted(groups.items(), key=lambda item: str(item[0])):
        process_case(
            case_key=case_key,
            entries=sorted(entries, key=lambda item: item.nifti_path.name.lower()),
            input_root=input_root,
            output_root=output_root,
            suffix=args.suffix,
            dry_run=args.dry_run,
            diffusion_source_mode=args.diffusion_source_mode,
            diffusion_source_bvalue=args.diffusion_source_bvalue,
            adc_reuse_score_margin=args.adc_reuse_score_margin,
            identity_score_margin=args.identity_score_margin,
        )

    if not args.dry_run:
        if output_root == input_root:
            print(
                f"[OK] Registered outputs were written next to originals under {input_root}"
            )
        else:
            print(f"[OK] Registered outputs written to {output_root}")


if __name__ == "__main__":
    main()
