# MRI preprocessing

Run from the repository root. Order: convert → segment/review mask → DCE → register → crop.

## Convert

```bash
python 01_image_preprocessing/sequence_selection_conversion_registration/convert_sequences.py sequences --input private/dicom/case001 --output work/case001/selected_dicom --nifti work/case001/nifti
python 01_image_preprocessing/sequence_selection_conversion_registration/convert_sequences.py diffusion --input private/dicom/case001 --output work/case001/diffusion_dicom --nifti work/case001/nifti
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py prepare --source work/case001/nifti --dest work/segmentation/imagesTs
```

## Anatomical mask

Supply the separate gland-mask model. Review the result and save it in T2w geometry as `work/case001/nifti/case001.nii.gz`.

```bash
nnUNetv2_predict_from_modelfolder -i work/segmentation/imagesTs -o work/segmentation/masks -m private/models/prostate_segmentation/nnUNetTrainer__nnUNetPlans__3d_fullres -f 0 -chk checkpoint_final.pth -device cuda
```

## Dynamic DCE

Replace the example dynamic-series filename. Skip splitting for existing ordered 3D phases or reconstructed early/peak series.

```bash
python 01_image_preprocessing/dce_handling/process_dce.py extract --input private/dicom/case001 --output work/case001/dce_dicom --convert-to-nifti --nifti-output work/case001/dce_nifti
python 01_image_preprocessing/dce_handling/process_dce.py split --input work/case001/dce_nifti/DCE_001/your_dynamic_series.nii.gz --output work/case001/dce_phases
python 01_image_preprocessing/dce_handling/process_dce.py maps --dce-dir work/case001/dce_phases --mask work/case001/nifti/case001.nii.gz --out work/case001/nifti
```

## Register, measure and crop

```bash
python 01_image_preprocessing/sequence_selection_conversion_registration/register_images.py --input work/case001/nifti
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py volume --mask work/case001/nifti/case001.nii.gz
python 01_image_preprocessing/prostate_segmentation_volume_cropping/process_prostate.py crop --input work/case001/nifti --output work/case001/cropped --margin-mm 10 --high-b-values 2000,1400,1000
```

Channels 0000–0004: T2w, high-b DWI, ADC, early DCE, peak DCE. Check selection, masks and alignment. Existing NIfTI inputs can skip conversion; supplied anatomical masks can skip initial segmentation. Omit DCE when unavailable.

Volume (mL) = nonzero mask voxels × voxel volume (mm³) / 1000. PSA density = PSA/volume; BMI = weight (kg)/height (m)². Use `--help` for options.
