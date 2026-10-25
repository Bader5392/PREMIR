# Deep feature extraction from nnU-Net

**Input:** prepared MRI channels, reviewed prostate masks, original trained encoders and their case assignments. **Output:** seven aligned CSV tables for model development.

| Script | Role |
| --- | --- |
| `extract_features.py` | Load the original nnU-Net encoders, pool whole-prostate activations and save per-case caches |
| `prepare_feature_tables.py` | Select each case's held-out encoder features, validate patient joins and write the seven model-input tables |

## 1. Extract features

Install the [imaging dependencies](../README.md#installation). Prepare a private JSON manifest with:

- `source_feature_layer`: `encoder.stages.4.0.convs.1.conv` for the original architecture.
- `modalities`: keys `T2`, `T2_DWI-ADC`, and `T2_DWI-ADC_DCE`, each containing a list of encoder records.
- Each record: `fold`, `model_folder`, `checkpoint`, disjoint `train_ids`/`test_ids`, and the mappings `train_image_paths`, `test_image_paths`, `train_mask_paths`, `test_mask_paths`.

The following is a **schema example only**, showing two cases for one encoder; it will not run as supplied. Replace the paths and IDs, include all 100 cases for each encoder, and supply the original records for all three MRI representations:

```json
{
  "source_feature_layer": "encoder.stages.4.0.convs.1.conv",
  "modalities": {
    "T2": [
      {
        "fold": 0,
        "model_folder": "models/encoders/T2/outer_000",
        "checkpoint": "checkpoint_final.pth",
        "train_ids": ["case001"],
        "test_ids": ["case002"],
        "train_image_paths": {
          "case001": ["work/case001/cropped/case001_0000.nii.gz"]
        },
        "test_image_paths": {
          "case002": ["work/case002/cropped/case002_0000.nii.gz"]
        },
        "train_mask_paths": {"case001": "work/case001/cropped/case001.nii.gz"},
        "test_mask_paths": {"case002": "work/case002/cropped/case002.nii.gz"}
      }
    ]
  }
}
```

Paths are resolved from the directory where you run the command; use repository-relative or absolute paths. Fold numbers must match `encoder_fold` in the assignments CSV. For `T2_DWI-ADC`, supply channels T2, DWI, ADC in that order; for `T2_DWI-ADC_DCE`, append early and peak DCE. The training and test lists must describe the original encoder assignments, not newly generated splits.

Image mappings associate each source ID with its ordered channel-file list; mask mappings associate it with its prostate mask. The original extraction covers 100 cases per encoder. Each model folder contains `dataset.json`, `plans.json`, and `fold_all/checkpoint_final.pth`. Each separate encoder was trained on its original outer-training partition; `fold_all` is its storage name.

```bash
python -m deep_feature_extraction.extract_features \
  --manifest private/folds_manifest.json \
  --output private/feature_cache
```

Use the original encoder checkpoints, input channel order and assignments. `--modality`, `--fold`, and `--max-cases` can restrict extraction for checking. Caches record input/checkpoint hashes and whether a case was used for encoder training.

Pooling produces mean, maximum and **population standard deviation** from 320 bottleneck channels: 960 features per MRI representation.

## 2. Assemble model inputs

Supply:

- `private/original_clinical.csv`: `patient_id`, binary current outcome `y`, and `Age`, `PSA_Total`, `Prostate_Volume`, `PSA_Density`, `Weight_(Kg)`, `Height_(cm)`.
- `private/original_encoder_assignments.csv`: exactly `patient_id,source_id,encoder_fold`, one row per case. `source_id` matches the cache filename and identifier.

The assignments file has this structure (illustrative rows only):

```csv
patient_id,source_id,encoder_fold
case001,case001,0
case002,case002,1
```

`patient_id` matches the clinical table; `source_id` matches the manifest/cache ID; `encoder_fold` identifies the encoder for which that case was held out. Supply the actual original assignments for every patient.

Keep the original seven missing PSA/PSA-density pairs at this stage. The outcome `y` is Gleason sum ≥7 and must not be replaced by the different outcome-related variable used for original imputation.

```bash
python -m deep_feature_extraction.prepare_feature_tables \
  --clinical private/original_clinical.csv \
  --assignments private/original_encoder_assignments.csv \
  --cache-root private/feature_cache \
  --output private/pre_imputation \
  --allow-missing-clinical
```

The builder checks held-out encoder flags, finite features and patient alignment. It preserves clinical row order and writes `Clinical_Only.csv`, three MRI-only tables and their three `_Clinical.csv` counterparts. Feature columns are ordered as mean, maximum and standard-deviation channel blocks.

Continue with [prediction model development](../prediction_model_development/README.md).
