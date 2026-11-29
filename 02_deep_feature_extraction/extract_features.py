"""Extract nnU-Net bottleneck features by whole-prostate 3D pooling."""

from __future__ import annotations


import argparse
import re
from collections import OrderedDict
from pathlib import Path
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
import hashlib
import json
import os
import time
import numpy as np

os.environ.setdefault("nnUNet_compile", "false")

_DEPENDENCY_ERROR = None
try:
    import torch
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from torch._dynamo import OptimizedModule

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.helpers import dummy_context, empty_cache
except ImportError as exc:
    _DEPENDENCY_ERROR = exc

def get_feature_modules(network: torch.nn.Module) -> OrderedDict[str, torch.nn.Module]:
    modules: "OrderedDict[str, torch.nn.Module]" = OrderedDict()
    for name, module in network.named_modules():
        if isinstance(module, torch.nn.Conv3d):
            modules[name] = module
    if not modules:
        raise RuntimeError(
            "No Conv3d layers found in the network. This script currently expects a 3D nnU-Net model."
        )
    return modules


def compute_input_divisibility(predictor: nnUNetPredictor) -> Tuple[int, ...]:
    divisibility = np.prod(
        np.vstack(predictor.configuration_manager.pool_op_kernel_sizes), axis=0
    )
    return tuple(int(x) for x in divisibility.tolist())


def get_network_output_tensor(output) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (list, tuple)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise RuntimeError(f"Unsupported network output type: {type(output)!r}")


def is_cuda_oom(error: RuntimeError) -> bool:
    message = str(error).lower()
    return "out of memory" in message or "cudnn" in message


def prepare_case_tensor(
    predictor: nnUNetPredictor,
    image_files: Sequence[str],
    mask_file: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if predictor.configuration_manager.previous_stage_name is not None:
        raise NotImplementedError(
            "Cascaded nnU-Net models are not supported by this script because they require previous-stage "
            "segmentations to be stacked into the input tensor."
        )

    preprocessor = predictor.configuration_manager.preprocessor_class(verbose=False)
    data, seg, _ = preprocessor.run_case(
        list(image_files),
        str(mask_file) if mask_file is not None else None,
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.dataset_json,
    )

    data_t = torch.from_numpy(data).float()
    divisibility = compute_input_divisibility(predictor)
    data_t, revert_slicer = pad_nd_image(
        data_t,
        new_shape=data_t.shape,
        return_slicer=True,
        shape_must_be_divisible_by=(1, *divisibility),
    )

    valid_mask = torch.zeros(data_t.shape[1:], dtype=torch.bool)
    valid_mask[revert_slicer[1:]] = True

    mask_t = None
    if mask_file is not None:
        if seg is None:
            raise RuntimeError(
                f"Mask preprocessing did not return a segmentation for {mask_file}."
            )
        seg_t = torch.from_numpy(seg).float()
        seg_divisibility = (1, *divisibility) if seg_t.ndim == 4 else divisibility
        seg_t, _ = pad_nd_image(
            seg_t,
            new_shape=seg_t.shape,
            return_slicer=True,
            shape_must_be_divisible_by=seg_divisibility,
        )
        if seg_t.ndim == 4:
            mask_t = seg_t[0] > 0
        elif seg_t.ndim == 3:
            mask_t = seg_t > 0
        else:
            raise RuntimeError(
                f"Expected preprocessed mask with 3 or 4 dimensions. Got {tuple(seg_t.shape)}."
            )
        mask_t = mask_t & valid_mask
        if not torch.any(mask_t):
            raise RuntimeError(f"Mask for {mask_file} is empty after preprocessing.")

    return data_t, valid_mask, mask_t


def run_forward_with_layer_capture(
    predictor: nnUNetPredictor,
    data_t: torch.Tensor,
    layer_names: Sequence[str],
    params: dict,
    run_device: torch.device,
    require_all_layers: bool = True,
) -> Tuple[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    if not layer_names:
        raise ValueError("At least one feature layer must be provided.")

    activations: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    feature_modules = get_feature_modules(predictor.network)
    missing_layers = [name for name in layer_names if name not in feature_modules]
    if missing_layers:
        available = ", ".join(feature_modules.keys())
        raise KeyError(
            f"Layer(s) not found: {', '.join(missing_layers)}. Available Conv3d layers: {available}"
        )

    def make_hook(layer_name: str):
        def hook_fn(_module, _inputs, output):
            tensor = get_network_output_tensor(output)
            activations[layer_name] = tensor.detach().float().cpu()

        return hook_fn

    if not isinstance(predictor.network, OptimizedModule):
        predictor.network.load_state_dict(params)
    else:
        predictor.network._orig_mod.load_state_dict(params)

    predictor.network = predictor.network.to(run_device)
    predictor.network.eval()

    hooks = [
        feature_modules[layer_name].register_forward_hook(make_hook(layer_name))
        for layer_name in layer_names
    ]
    try:
        input_batch = data_t.unsqueeze(0).to(
            run_device, memory_format=torch.contiguous_format
        )
        with (
            torch.autocast(run_device.type, enabled=run_device.type == "cuda")
            if run_device.type == "cuda"
            else dummy_context()
        ):
            output = predictor.network(input_batch)
    finally:
        for hook in hooks:
            hook.remove()

    logits = get_network_output_tensor(output).detach().float().cpu().squeeze(0)
    feature_maps: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for layer_name in layer_names:
        if layer_name not in activations:
            if require_all_layers:
                raise RuntimeError(
                    f"Layer '{layer_name}' did not produce a captured tensor."
                )
            continue

        features = activations[layer_name].squeeze(0)
        if features.ndim != 4:
            raise RuntimeError(
                f"Captured layer '{layer_name}' must produce a 4D tensor after removing batch dimension. "
                f"Got shape {tuple(features.shape)}."
            )
        feature_maps[layer_name] = features

    if not feature_maps:
        raise RuntimeError(
            "None of the requested layers produced captured tensors during the forward pass."
        )

    empty_cache(run_device)
    return logits, feature_maps


def forward_case(
    predictor: nnUNetPredictor,
    data_t: torch.Tensor,
    layer_names: Sequence[str],
    params: dict,
    require_all_layers: bool = True,
) -> Tuple[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    preferred_device = predictor.device
    try:
        return run_forward_with_layer_capture(
            predictor,
            data_t,
            layer_names,
            params,
            preferred_device,
            require_all_layers=require_all_layers,
        )
    except RuntimeError as error:
        if preferred_device.type != "cuda" or not is_cuda_oom(error):
            raise

        print("CUDA forward failed due to memory pressure. Retrying this case on CPU.")
        empty_cache(preferred_device)
        return run_forward_with_layer_capture(
            predictor,
            data_t,
            layer_names,
            params,
            torch.device("cpu"),
            require_all_layers=require_all_layers,
        )


def downsample_mask_to_feature_map(
    mask: torch.Tensor, feature_shape: Sequence[int]
) -> torch.Tensor:
    mask_rs = (
        torch.nn.functional.interpolate(
            mask.to(dtype=torch.float32)[None, None, ...],
            size=tuple(int(value) for value in feature_shape),
            mode="nearest",
        )
        .squeeze(0)
        .squeeze(0)
        > 0.5
    )
    return mask_rs


def build_feature_pool_mask(
    valid_mask: torch.Tensor,
    feature_shape: Sequence[int],
    logits: Optional[torch.Tensor],
    pool_in_mask: bool,
    mask_t: Optional[torch.Tensor],
) -> torch.Tensor:
    valid_rs = downsample_mask_to_feature_map(valid_mask, feature_shape)
    if mask_t is not None:
        mask_rs = downsample_mask_to_feature_map(mask_t & valid_mask, feature_shape)
        if not torch.any(mask_rs):
            raise RuntimeError(
                "The downsampled mask is empty for this feature-map resolution."
            )
        return mask_rs

    if logits is None:
        return valid_rs

    if logits.ndim != 4:
        raise RuntimeError(
            f"Expected logits with shape (C, Z, Y, X). Got {tuple(logits.shape)}"
        )
    if pool_in_mask:
        seg = logits.argmax(dim=0, keepdim=False)
        seg_rs = (
            torch.nn.functional.interpolate(
                seg[None, None, ...].float(),
                size=tuple(int(value) for value in feature_shape),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            > 0.5
        )
        pool_mask = seg_rs & valid_rs
        if not torch.any(pool_mask):
            pool_mask = valid_rs
    else:
        pool_mask = valid_rs
    return pool_mask


def pool_feature_map_statistics(
    feature_map: torch.Tensor,
    pool_mask: torch.Tensor,
) -> np.ndarray:
    if feature_map.ndim != 4:
        raise RuntimeError(
            f"Expected feature map with shape (C, z, y, x). Got {tuple(feature_map.shape)}"
        )

    flat_features = feature_map.reshape(feature_map.shape[0], -1)
    flat_mask = pool_mask.reshape(-1)
    if not torch.any(flat_mask):
        raise RuntimeError("The pooling mask is empty.")

    selected = flat_features[:, flat_mask]
    vector = torch.stack(
        [
            selected.mean(dim=1),
            selected.max(dim=1).values,
            selected.std(dim=1, unbiased=False),
        ],
        dim=1,
    ).reshape(-1)
    return vector.detach().float().cpu().numpy()


def extract_vectors_for_case(
    predictor: nnUNetPredictor,
    image_files: Sequence[str],
    mask_file: Optional[Path],
    layer_names: Sequence[str],
    pool_in_mask: bool,
    require_all_layers: bool,
) -> "OrderedDict[str, np.ndarray]":
    data_t, valid_mask, mask_t = prepare_case_tensor(
        predictor, image_files, mask_file=mask_file
    )

    fold_vectors_by_layer: "OrderedDict[str, List[np.ndarray]]" = OrderedDict(
        (layer_name, []) for layer_name in layer_names
    )
    for params in predictor.list_of_parameters:
        logits, feature_maps = forward_case(
            predictor,
            data_t,
            layer_names,
            params,
            require_all_layers=require_all_layers,
        )
        for layer_name, feature_map in feature_maps.items():
            pool_mask = build_feature_pool_mask(
                valid_mask=valid_mask,
                feature_shape=feature_map.shape[1:],
                logits=logits,
                pool_in_mask=pool_in_mask,
                mask_t=mask_t,
            )
            fold_vectors_by_layer[layer_name].append(
                pool_feature_map_statistics(feature_map, pool_mask)
            )
    averaged_vectors: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for layer_name, fold_vectors in fold_vectors_by_layer.items():
        if not fold_vectors:
            if require_all_layers:
                raise RuntimeError(
                    f"No pooled feature vectors were produced for layer '{layer_name}'."
                )
            continue
        averaged_vectors[layer_name] = np.mean(np.stack(fold_vectors, axis=0), axis=0)

    if not averaged_vectors:
        raise RuntimeError("No active feature layers were captured for this case.")

    return averaged_vectors


# Preserve inference mode when PyTorch is installed, while allowing dependency-free CLI help.
if _DEPENDENCY_ERROR is None:
    extract_vectors_for_case = torch.inference_mode()(extract_vectors_for_case)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def extract_record(
    record: dict,
    modality: str,
    output: Path,
    extractor_hash: str,
    layer: str,
    max_cases: int | None = None,
) -> dict:
    fold = int(record["fold"])
    out = output / modality / f"outer_{fold:03d}"
    out.mkdir(parents=True, exist_ok=True)
    model_fold = record.get("model_fold", "all")
    checkpoint = Path(record["model_folder"]) / f"fold_{model_fold}" / record["checkpoint"]
    signature = {
        "checkpoint_sha256": sha256(checkpoint),
        "plans_sha256": sha256(Path(record["model_folder"]) / "plans.json"),
        "dataset_sha256": sha256(Path(record["model_folder"]) / "dataset.json"),
        "extractor_sha256": extractor_hash,
        "layer": layer,
        "pooling": "supplied whole-prostate ROI; nearest mask downsampling; channel mean,max,population_std",
        "checkpoint": str(checkpoint),
        "model_folder": record["model_folder"],
        "training_ids": sorted(record["train_ids"]),
        "evaluation_ids": sorted(record["test_ids"]),
    }
    signature_json = json.dumps(signature, sort_keys=True)
    manifest_path = out / "extraction_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["signature"] != signature:
            raise ValueError(
                f"Extraction cache provenance changed: {modality} fold {fold}"
            )
    images = {**record["train_image_paths"], **record["test_image_paths"]}
    masks = {**record["train_mask_paths"], **record["test_mask_paths"]}
    training_ids = set(map(str, record["train_ids"]))
    if set(record["train_ids"]) & set(record["test_ids"]):
        raise ValueError("Encoder training and evaluation IDs overlap")
    for split in ("train", "test"):
        ids = record[f"{split}_ids"]
        if len(ids) != len(set(ids)) or any(
            not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pid)
            for pid in ids
        ):
            raise ValueError("Case identifiers must be unique safe filename stems")
        if set(ids) != set(record[f"{split}_image_paths"]) or set(ids) != set(record[f"{split}_mask_paths"]):
            raise ValueError("Image and mask mappings must match the declared train/test IDs")
    if not images or set(images) != set(masks):
        raise ValueError("Expected matching nonempty image and mask mappings")
    channel_count = {"T2": 1, "T2_DWI-ADC": 3, "T2_DWI-ADC_DCE": 5}[modality]
    if any(len(paths) != channel_count for paths in images.values()):
        raise ValueError(f"{modality} requires {channel_count} input channels per case")
    state = {
        "signature": signature,
        "n_expected": len(images),
        "n_completed": 0,
        "n_training": len(record["train_ids"]),
        "n_evaluation": len(record["test_ids"]),
        "status": "running",
        "elapsed_seconds": 0.0,
        "wrapper_sha256": sha256(Path(__file__)),
    }
    predictor = None
    start = time.perf_counter()
    newly_extracted = 0
    for patient_id in sorted(images):
        paths = [Path(p) for p in images[patient_id]]
        mask = Path(masks[patient_id])
        input_signature = hashlib.sha256(
            (
                signature_json
                + json.dumps(
                    [(str(p), sha256(p)) for p in [*paths, mask]], sort_keys=True
                )
            ).encode()
        ).hexdigest()
        cache = out / f"{patient_id}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if str(saved["input_signature"].item()) != input_signature:
                    raise ValueError("Per-case extraction cache input changed")
                vector = saved["features"]
                if vector.shape != (960,) or not np.isfinite(vector).all():
                    raise ValueError("Invalid cached feature vector")
                if bool(saved["encoder_training_patient"].item()) != (patient_id in training_ids):
                    raise ValueError("Cached encoder assignment differs; use a new output folder")
            state["n_completed"] += 1
            continue
        if max_cases is not None and newly_extracted >= max_cases:
            break
        if predictor is None:
            torch.set_num_threads(2)
            predictor = nnUNetPredictor(
                tile_step_size=0.5,
                use_gaussian=True,
                use_mirroring=False,
                perform_everything_on_device=True,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                verbose=False,
            )
            predictor.initialize_from_trained_model_folder(
                record["model_folder"],
                use_folds=(model_fold,),
                checkpoint_name=record["checkpoint"],
            )
            if layer not in get_feature_modules(predictor.network):
                raise ValueError("Declared bottleneck layer is absent from encoder")
        case_start = time.perf_counter()
        vectors = extract_vectors_for_case(
            predictor,
            [str(p) for p in paths],
            mask,
            [layer],
            True,
            True,
        )
        vector = np.asarray(vectors[layer])
        if vector.shape != (960,) or not np.isfinite(vector).all():
            raise ValueError("Expected 320 finite bottleneck channels x 3 statistics")
        temporary = cache.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                features=vector,
                patient_id=patient_id,
                input_signature=input_signature,
                encoder_training_patient=patient_id in training_ids,
            )
        temporary.replace(cache)
        newly_extracted += 1
        state["n_completed"] += 1
        state["elapsed_seconds"] = time.perf_counter() - start
        atomic_json(manifest_path, state)
        print(
            f"{modality} fold={fold} completed={state['n_completed']}/{len(images)} "
            f"case_seconds={time.perf_counter() - case_start:.2f}",
            flush=True,
        )
    state["status"] = "complete" if state["n_completed"] == len(images) else "partial"
    state["elapsed_seconds"] = time.perf_counter() - start
    state["newly_extracted"] = newly_extracted
    atomic_json(manifest_path, state)
    if predictor is not None:
        del predictor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modality")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    if _DEPENDENCY_ERROR is not None:
        parser.error(f"Feature extraction requires PyTorch and nnunetv2: {_DEPENDENCY_ERROR}")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    manifest = json.loads(args.manifest.read_text())
    if set(manifest["modalities"]) - {"T2", "T2_DWI-ADC", "T2_DWI-ADC_DCE"}:
        parser.error("Unknown modality in manifest")
    if args.modality and args.modality not in manifest["modalities"]:
        parser.error("Requested modality is absent from manifest")
    extractor_hash = sha256(Path(__file__))
    for modality, records in manifest["modalities"].items():
        if args.modality and modality != args.modality:
            continue
        for record in records:
            if args.fold is not None and record["fold"] != args.fold:
                continue
            result = extract_record(
                record,
                modality,
                args.output,
                extractor_hash,
                manifest["source_feature_layer"],
                args.max_cases,
            )
            print(
                json.dumps(
                    {
                        "modality": modality,
                        "fold": record["fold"],
                        "status": result["status"],
                        "newly_extracted": result["newly_extracted"],
                        "elapsed_seconds": result["elapsed_seconds"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
