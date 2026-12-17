# Deep features

Fixed nnU-Net v2 inference at `encoder.stages.4.0.convs.1.conv`: 320 channel means, maxima and population SDs within the anatomical gland ROI (960 features). Direct forward pass; no mirroring. Nearest-neighbour ROI mapping excludes padding.

## Extract

Supply a private manifest. One record has this structure:

```json
{
  "source_feature_layer": "encoder.stages.4.0.convs.1.conv",
  "modalities": {"T2": [{
    "fold": 0, "model_folder": "private/models/T2_encoder0",
    "model_fold": "all", "checkpoint": "checkpoint_final.pth",
    "train_ids": [], "test_ids": ["example001"],
    "train_image_paths": {}, "train_mask_paths": {},
    "test_image_paths": {"example001": ["private/images/example001_0000.nii.gz"]},
    "test_mask_paths": {"example001": "private/masks/example001.nii.gz"}
  }]}
}
```

Expand to five encoders per profile. `T2`, `T2_DWI-ADC`, `T2_DWI-ADC_DCE` require 1, 3, 5 ordered image channels. Model folders need `plans.json`, `dataset.json` and the selected checkpoint. Train/test IDs describe actual encoder membership, not classifier splits; unknown membership must not be labelled held out.

```bash
python 02_deep_feature_extraction/extract_features.py --manifest private/extraction_manifest.json --output work/cache
```

## Assemble

Clinical CSV: `patient_id,y,Age,PSA_Total,Prostate_Volume,PSA_Density`; add `BMI` locally. Values must be complete, positive and finite; `y=1` means ISUP ≥2. Output column order is all means, all maxima, all population SDs.

Local encoder-specific tables:

```bash
python 02_deep_feature_extraction/assemble_feature_tables.py --clinical private/local_clinical.csv --cache-root work/local/cache --output work/local/features --clinical-features Age PSA_Total Prostate_Volume PSA_Density BMI --modalities T2 T2_DWI-ADC T2_DWI-ADC_DCE --encoder-folds 0 1 2 3 4 --outer-splits private/local/outer_splits.json
```

`outer_splits.json`: 25 ordered records with `outer_split`, `repeat`, `fold`, `encoder_context`, `train_ids`, `test_ids` (zero-based). Each patient is held out once per repetition; preserve encoder-compatible assignments. Output includes `original_clinical.csv`, encoder-specific tables and `outer_feature_manifest.json`.

PI-CAI five-encoder mean:

```bash
python 02_deep_feature_extraction/assemble_feature_tables.py --clinical private/picai_clinical.csv --cache-root work/picai/cache --output work/picai/features --clinical-features Age PSA_Total Prostate_Volume PSA_Density --modalities T2 T2_DWI-ADC --encoder-folds 0 1 2 3 4 --public-encoder-mean
```

All patients need all five encoder caches per profile and must be outside those encoders’ training sets. Output: `original_clinical.csv`, `T2.csv`, `T2_DWI-ADC.csv`. Averaging occurs after pooling, before classifier CV. Keep local encoder coordinates separate. Use new output directories.
