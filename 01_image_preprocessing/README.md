# Image preprocessing

**Input:** case DICOMs and reviewed prostate masks or a segmentation model. **Output:** cropped MRI channels, masks and prostate volume.

Run from the repository root after [installation](../README.md#installation). Replace `case001` with your case ID. Order: **convert → reviewed mask → DCE → register → volume/crop**.

## 1. Sequence selection, conversion and registration

`convert_sequences.py` selects and converts sequences; `diffusion` also retains b0 images.

```bash
python 01_image_preprocessing/sequence_selection_conversion_registration/convert_sequences.py sequences \
  --input private/dicom/case001 --output work/case001/selected_dicom --nifti work/case001/nifti

python 01_image_preprocessing/sequence_selection_conversion_registration/convert_sequences.py diffusion \
  --input private/dicom/case001 --output work/case001/diffusion_dicom --nifti work/case001/nifti
```

Inspect sequence selection against the acquisition protocol. After preparing the mask and DCE images below, align images to T2:

```bash
python 01_image_preprocessing/sequence_selection_conversion_registration/register_images.py \
  --input work/case001/nifti
```

Inspect the `_reg` images before cropping. Resolve conversion errors before continuing.

## 2. DCE handling

`process_dce.py` extracts DCE, splits 4D images and creates early/peak signal images.

```bash
python 01_image_preprocessing/dce_handling/process_dce.py extract \
  --input private/dicom/case001 --output work/case001/dce_dicom \
  --convert-to-nifti --nifti-output work/case001/dce_nifti

python 01_image_preprocessing/dce_handling/process_dce.py split \
  --input work/case001/dce_nifti/DCE_001/your_dynamic_series.nii.gz \
  --output work/case001/dce_phases

python 01_image_preprocessing/dce_handling/process_dce.py maps \
  --dce-dir work/case001/dce_phases --mask work/case001/nifti/case001.nii.gz \
  --out work/case001/nifti
```

Replace the dynamic-series filename. Confirm chronological time-axis order before splitting; use a new output folder. If phases are already 3D, skip `split` and supply matching-geometry files named in time order, e.g. `phase_0000.nii.gz`.

Outputs are `Early_Enhancement.nii.gz`, `Peak_Enhancement.nii.gz` and `dce_summary.txt`. They contain raw mean signal. Check phase windows in the summary, then register.

## 3. Prostate segmentation, volume and cropping

`process_prostate.py` prepares segmentation inputs, measures volume and crops images. Exact reproduction requires the original reviewed masks. To generate an initial mask:

```bash
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py prepare \
  --source work/case001/nifti --dest work/segmentation/imagesTs

nnUNetv2_predict_from_modelfolder \
  -i work/segmentation/imagesTs -o work/segmentation/masks \
  -m models/prostate_segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres \
  -f 0 -chk checkpoint_final.pth -device cuda
```

The command uses the [supplied segmentation model](../models/README.md); use `-device cpu` if needed. Review the mask in T2 geometry and place it at `work/case001/nifti/case001.nii.gz`. Nonzero voxels must represent the whole prostate. Complete DCE handling and registration before cropping:

```bash
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py volume \
  --mask work/case001/nifti/case001.nii.gz

python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py crop \
  --input work/case001/nifti --output work/case001/cropped \
  --margin-mm 10 --high-b-values 2000,1400,1000
```

Volume is reported in mL. Cropped suffixes `0000`–`0004` correspond to **T2, high-b DWI, ADC, early DCE, peak DCE**; the mask keeps its case filename. Confirm all required channels are present, then continue to [feature extraction](../02_deep_feature_extraction/README.md).
