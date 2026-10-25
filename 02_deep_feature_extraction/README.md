# Deep feature extraction from nnU-Net

**Input:** cropped MRI, reviewed masks, original encoder checkpoints and assignments. **Output:** seven aligned feature tables.

Run from the repository root after [installation](../README.md#installation).

## 1. Extract features

`extract_features.py` pools mean, maximum and population standard deviation from 320 encoder channels: 960 features per MRI representation.

Prepare `private/folds_manifest.json` using the original encoder assignments. This abbreviated schema shows only two cases; each encoder needs all 100 cases, and all three modality groups are required:

```json
{
  "source_feature_layer": "encoder.stages.4.0.convs.1.conv",
  "modalities": {
    "T2": [{
      "fold": 0,
      "model_folder": "models/encoders/T2/outer_000",
      "checkpoint": "checkpoint_final.pth",
      "train_ids": ["case001"], "test_ids": ["case002"],
      "train_image_paths": {"case001": ["work/case001/cropped/case001_0000.nii.gz"]},
      "test_image_paths": {"case002": ["work/case002/cropped/case002_0000.nii.gz"]},
      "train_mask_paths": {"case001": "work/case001/cropped/case001.nii.gz"},
      "test_mask_paths": {"case002": "work/case002/cropped/case002.nii.gz"}
    }]
  }
}
```

Use modality keys `T2`, `T2_DWI-ADC`, `T2_DWI-ADC_DCE`, with channels ordered **T2, DWI, ADC, early DCE, peak DCE** as applicable. Train/test IDs must be disjoint. The [supplied models](../models/README.md) contain `dataset.json`, `plans.json` and `fold_all/checkpoint_final.pth` for encoder folds `outer_000`–`outer_004`; they use the standard `nnUNetTrainer`. Paths are repository-relative or absolute.

```bash
python 02_deep_feature_extraction/extract_features.py \
  --manifest private/folds_manifest.json --output private/feature_cache
```

## 2. Build feature tables

`prepare_feature_tables.py` joins held-out encoder features with clinical data. Supply:

- `private/original_clinical.csv`: `patient_id`, binary `y`, `Age`, `PSA_Total`, `Prostate_Volume`, `PSA_Density`, `Weight_(Kg)`, `Height_(cm)`.
- `private/original_encoder_assignments.csv`: `patient_id,source_id,encoder_fold`. Each row identifies the encoder that held out that case; `source_id` matches the manifest/cache ID and `encoder_fold` matches its `fold`.

Keep the original seven missing PSA/PSA-density pairs. Define `y` as Gleason sum ≥7, not the different outcome-related variable used for imputation.

```bash
python 02_deep_feature_extraction/prepare_feature_tables.py \
  --clinical private/original_clinical.csv --assignments private/original_encoder_assignments.csv \
  --cache-root private/feature_cache --output private/pre_imputation --allow-missing-clinical
```

Continue to [prediction modeling](../03_prediction_model_development/README.md).
