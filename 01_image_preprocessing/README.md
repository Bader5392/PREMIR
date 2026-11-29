# MRI preprocessing

These helpers convert, register and crop MRI and calculate whole-gland volume. Run commands from the repository root after installing its dependencies and `dcm2niix`. Input paths and output paths are supplied explicitly; original images, clinical records and reviewed masks are not included.

## Local mpMRI

Order: conversion → initial segmentation and mask review → DCE handling → registration → cropping. Series-name rules are acquisition-specific. Check sequence selection, temporal ordering, masks and alignment before feature extraction.

```bash
python 01_image_preprocessing/sequence_selection_conversion_registration/convert_sequences.py sequences --input private/dicom/case001 --output work/case001/selected_dicom --nifti work/case001/nifti
python 01_image_preprocessing/sequence_selection_conversion_registration/convert_sequences.py diffusion --input private/dicom/case001 --output work/case001/diffusion_dicom --nifti work/case001/nifti
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py prepare --source work/case001/nifti --dest work/segmentation/imagesTs
```

Initial local whole-gland masks were produced using a separate PROMISE12-trained nnU-Net model, then reviewed and corrected when needed. This segmentation model is distinct from the fixed encoders used for deep-feature extraction. An equivalent command requires the separately supplied model folder, including its plans, dataset description and checkpoint:

```bash
nnUNetv2_predict_from_modelfolder -i work/segmentation/imagesTs -o work/segmentation/masks -m private/models/prostate_segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres -f 0 -chk checkpoint_final.pth -device cuda
```

Save the reviewed mask in T2w geometry as `work/case001/nifti/case001.nii.gz`; all nonzero voxels represent prostate. The selected checkpoint and fold must match the supplied segmentation model.

For dynamic DCE series:

```bash
python 01_image_preprocessing/dce_handling/process_dce.py extract --input private/dicom/case001 --output work/case001/dce_dicom --convert-to-nifti --nifti-output work/case001/dce_nifti
python 01_image_preprocessing/dce_handling/process_dce.py split --input work/case001/dce_nifti/DCE_001/your_dynamic_series.nii.gz --output work/case001/dce_phases
python 01_image_preprocessing/dce_handling/process_dce.py maps --dce-dir work/case001/dce_phases --mask work/case001/nifti/case001.nii.gz --out work/case001/nifti
```

Replace the dynamic filename with the selected series. Existing, chronologically ordered 3D phases can enter `maps` directly. The outputs `Early_Enhancement.nii.gz` and `Peak_Enhancement.nii.gz` are mean signal images, not percentage-enhancement or pharmacokinetic maps. Separately reconstructed early/peak series do not require dynamic splitting.

```bash
python 01_image_preprocessing/sequence_selection_conversion_registration/register_images.py --input work/case001/nifti
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py volume --mask work/case001/nifti/case001.nii.gz
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py crop --input work/case001/nifti --output work/case001/cropped --margin-mm 10 --high-b-values 2000,1400,1000
```

Registration compares diffusion alignment candidates, can share the DWI transform with ADC, and produces `_reg` outputs. Cropping uses the prostate bounding box with a 10-mm margin. Channels `0000`–`0004` are T2w, high-b DWI, ADC, early DCE and peak DCE. Confirm that all required channels share spatial geometry and that the mask is nonempty. The scripts also offer step-specific `--help` and crop `--dry-run`.

Volume in mL is the number of nonzero anatomical mask voxels multiplied by voxel volume in mm³ and divided by 1,000. PSA density is PSA divided by this volume; BMI is observed weight in kg divided by squared height in metres. No missing clinical values are imputed.

## PI-CAI

PI-CAI begins with released NIfTI T2w, DWI and ADC images and supplied anatomical whole-gland masks; these are not lesion contours. Retain an explicit private mapping when adapting file names for these helpers. Skip local DICOM conversion, initial-mask generation and DCE processing. Registration, coverage checks and cropping must preserve usable gland coverage and matching image geometry. The released public masks were not manually corrected. No DCE channel or BMI value is manufactured for this cohort.

The available nnU-Net weights and private study-specific selection/QC records are not included here, so this code alone is not a complete reconstruction of the original cohort.
