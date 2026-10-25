# Image preprocessing

Select and convert sequences, obtain a reviewed prostate mask, create DCE images, register images to T2, then calculate volume and crop the channels.

Run commands from the repository root. `case001` is a placeholder; keep case identifiers consistent. Install the [imaging dependencies](../README.md#installation) first.

Follow this order for each case; the commands are grouped by subject below:

1. [Select and convert](#select-and-convert).
2. [Obtain a reviewed prostate mask](#prostate-segmentation).
3. [Extract DCE and create early/peak images](#dce-handling).
4. [Register images to T2](#register-to-t2).
5. [Calculate prostate volume](#prostate-volume).
6. [Crop registered images](#crop-registered-images).

## Sequence selection, conversion and registration

**Input:** one case's DICOM folder. **Output:** NIfTI sequences in `work/case001/nifti`, followed by registered images in the same folder. `dcm2niix` must be on `PATH`.

### Select and convert

```bash
python -m image_preprocessing.sequence_selection_conversion_registration.convert_sequences sequences \
  --input private/dicom/case001 \
  --output work/case001/selected_dicom \
  --nifti work/case001/nifti

python -m image_preprocessing.sequence_selection_conversion_registration.convert_sequences diffusion \
  --input private/dicom/case001 \
  --output work/case001/diffusion_dicom \
  --nifti work/case001/nifti
```

The combined selector identifies sequences using the original DICOM description/protocol rules and names transverse T2 images `T2_AXIAL...`. The diffusion extractor retains all selected b-value variants, including b0, which the combined selector omits. Check these selection rules against the acquisition protocol and inspect the converted images.

Next, obtain the [prostate mask](#prostate-segmentation-volume-calculation-and-cropping) and create [DCE early/peak images](#dce-handling).

### Register to T2

Place the reviewed prostate mask at `work/case001/nifti/case001.nii.gz` and the early/peak DCE images alongside the MRI sequences, then run:

```bash
python -m image_preprocessing.sequence_selection_conversion_registration.register_images \
  --input work/case001/nifti
```

Registered images receive `_reg` in their names. The retained workflow compares identity and rigid-registration scores, and reuses the selected diffusion transform for ADC when appropriate. Its default allows identity resampling when the score is within 0.01 of the best transformed candidate. Raw DCE phase subfolders are excluded.

Inspect alignment and the registration log before cropping.

## DCE handling

**Input:** original DCE DICOM series and a reviewed prostate mask. **Output:** `Early_Enhancement.nii.gz`, `Peak_Enhancement.nii.gz`, a resampled mask and `dce_summary.txt`.

### Extract and convert

```bash
python -m image_preprocessing.dce_handling.process_dce extract \
  --input private/dicom/case001 \
  --output work/case001/dce_dicom \
  --convert-to-nifti --nifti-output work/case001/dce_nifti
```

The selector matches `dyn` and excludes `dixon` and `sub` in the series information.

### Create early and peak images

Prepare `work/case001/dce_phases` with **one 3D NIfTI volume per phase**, matching geometry, and filenames in chronological order, such as `phase_00.nii.gz`. Confirm the order from acquisition metadata. A converted 4D series must first be split into verified 3D phases; the supplied code does not perform that split.

```bash
python -m image_preprocessing.dce_handling.process_dce maps \
  --dce-dir work/case001/dce_phases \
  --mask work/case001/nifti/case001.nii.gz \
  --out work/case001/nifti
```

The default detects contrast arrival and peak from the smoothed prostate signal curve. Early images average arrival+1 through arrival+3; peak images average peak−1 through peak+1, clipped to the available phases. The first three phases define baseline. The exported study inputs are **raw mean signal**, not baseline-subtracted enhancement.

Check the detected windows and phase order in `dce_summary.txt`, then run [registration](#register-to-t2).

## Prostate segmentation, volume calculation and cropping

**Input:** converted T2 and other MRI sequences, plus the original segmentation model or reviewed mask. **Output:** a whole-prostate mask, volume in mL, and cropped image channels/mask.

### Prostate segmentation

For exact study reproduction, use the original reviewed masks. To generate an initial mask with a supplied T2 segmentation model, first stage the T2 image:

```bash
python -m image_preprocessing.prostate_segmentation_volume_cropping.process_prostate prepare \
  --source work/case001/nifti --dest work/segmentation/imagesTs
```

The staged filename is `case001_0000.nii.gz`. Run the installed nnU-Net prediction command, setting the model folder, fold and checkpoint to those supplied with the segmentation model:

```bash
nnUNetv2_predict_from_modelfolder \
  -i work/segmentation/imagesTs \
  -o work/segmentation/masks \
  -m models/prostate_segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres \
  -f 0 -chk checkpoint_final.pth -device cuda
```

Here `0` and `checkpoint_final.pth` illustrate a model stored under `fold_0`; change them to match the supplied model. Use `-device cpu` if needed. The model directory must include its checkpoint, `dataset.json`, `plans.json` and any required trainer implementation.

Review the segmentation in T2 geometry and place the final mask beside the case images:

```bash
cp work/segmentation/masks/case001.nii.gz work/case001/nifti/case001.nii.gz
```

The mask must use nonzero voxels for the whole gland. The original manual corrections are not regenerated by this command. Use this mask for DCE handling and registration before cropping.

### Prostate volume

```bash
python -m image_preprocessing.prostate_segmentation_volume_cropping.process_prostate volume \
  --mask work/case001/nifti/case001.nii.gz
```

Volume is the number of nonzero mask voxels multiplied by physical voxel volume, reported in mL.

### Crop registered images

After DCE handling and registration:

```bash
python -m image_preprocessing.prostate_segmentation_volume_cropping.process_prostate crop \
  --input work/case001/nifti \
  --output work/case001/cropped \
  --margin-mm 10 --high-b-values 2000,1400,1000
```

The margin is applied in physical millimetres. The high-b list gives the order of preference when several DWI images are available.

| Channel suffix | Image |
| --- | --- |
| `_0000.nii.gz` | T2 |
| `_0001.nii.gz` | Selected high-b DWI |
| `_0002.nii.gz` | ADC |
| `_0003.nii.gz` | Early DCE raw mean signal |
| `_0004.nii.gz` | Peak DCE raw mean signal |

The cropped mask retains the case filename. Check that every channel required by an encoder is present; missing modalities are reported and skipped. Supply the appropriate channels and mask to [deep feature extraction](../deep_feature_extraction/README.md).
