# Whole-gland deep-feature extraction

`extract_features.py` applies existing nnU-Net v2 encoders with fixed weights. These scripts perform inference without neural-network training or fine-tuning. For the current study, supply five fold-specific feature models per supported MRI profile, trained on the 80-examination subsets described in the manuscript. This inference script neither trains those models nor establishes their training history; record the actual current memberships in the manifest. Initial gland-mask generation is a separate step described in [preprocessing](../01_image_preprocessing/README.md).

The captured layer is `encoder.stages.4.0.convs.1.conv`. For each of its 320 channels, the mean, maximum and population standard deviation are pooled within the supplied whole-gland ROI, yielding 960 features per input configuration. The ROI is mapped to the feature grid by nearest-neighbour interpolation; padding is excluded. Features describe whole-gland activations, not lesion-specific contours.

## Inputs and extraction manifest

The supported configurations are `T2` (one channel), `T2_DWI-ADC` (T2w, high-b DWI, ADC) and `T2_DWI-ADC_DCE` (those three plus early and peak DCE). Select configurations matching the available images and model checkpoints.

Provide a private JSON manifest with this structure; expand the image/mask mappings to all patients and use the checkpoint's actual fold and membership records:

```json
{
  "source_feature_layer": "encoder.stages.4.0.convs.1.conv",
  "modalities": {
    "T2": [{
      "fold": 0,
      "model_folder": "private/models/T2_encoder0",
      "model_fold": "all",
      "checkpoint": "checkpoint_final.pth",
      "train_ids": [],
      "test_ids": ["example001"],
      "train_image_paths": {},
      "test_image_paths": {"example001": ["private/images/example001_0000.nii.gz"]},
      "train_mask_paths": {},
      "test_mask_paths": {"example001": "private/masks/example001.nii.gz"}
    }]
  }
}
```

`train_ids`/`test_ids` record encoder-training membership for the supplied cases, not classifier cross-validation partitions. Do not relabel unknown membership as held out. Use an empty `train_ids` list only for cases known not to have been used to train that encoder. Model folders require `plans.json`, `dataset.json` and `fold_<model_fold>/checkpoint_final.pth`. The example uses `fold_all`; change it only to the fold actually supplied. Each image list must contain the exact channel count and order for its configuration. The manifest shown is a schema illustration, not patient data or an executable example without the private inputs.

```bash
python 02_deep_feature_extraction/extract_features.py --manifest private/extraction_manifest.json --output work/cache
```

Optional `--modality`, `--fold` and `--max-cases` arguments restrict a run. Compatible extraction caches can be resumed; changed images, masks, checkpoints or code are rejected. The output is one `.npz` per patient under `work/cache/<modality>/outer_<fold>/`, plus a provenance manifest. These locally generated files contain patient-linked information and are not repository contents.

## Assemble complete-case feature tables

`assemble_feature_tables.py` exports each encoder's features for all supplied cases. It validates identifiers, complete positive clinical values, binary outcomes and all 960 finite cached features. It preserves the numerical feature order used for modelling: all 320 means, then maxima, then population SDs. Column names retain modality, pooling statistic and zero-based channel. No imputation is performed.

The clinical CSV requires `patient_id,y,Age,PSA_Total,Prostate_Volume,PSA_Density`. The fold-specific assembly mode additionally requires `BMI`; public positional-mean mode uses exactly the four other clinical predictors. Derive volume from the anatomical whole-gland mask, PSA density from PSA/volume and BMI from observed weight/height before assembly. `y=1` denotes ISUP grade group ≥2. Extra input columns are not used as predictors.

Fold-specific encoder export:

```bash
python 02_deep_feature_extraction/assemble_feature_tables.py --clinical private/local_clinical.csv --cache-root work/local/cache --output work/local/features --clinical-features Age PSA_Total Prostate_Volume PSA_Density BMI --modalities T2 T2_DWI-ADC T2_DWI-ADC_DCE --encoder-folds 0 1 2 3 4 --outer-splits private/local/outer_splits.json
```

The private outer-splits JSON must contain 25 ordered records, with `outer_split` 0–24, `repeat` 0–4, `fold` 0–4, explicit `encoder_context` 0–4, and `train_ids`/`test_ids`. Each record partitions all supplied patients; each patient is held out once per repetition. Preserve the actual encoder-compatible partitions and their context assignments. Encoder identity is never inferred from the split index.

The result includes `original_clinical.csv`, fifteen all-patient tables in `tables/outer_000/`–`outer_004/`, and a 25-record `outer_feature_manifest.json`. Each manifest record routes its `outer_split` through the supplied `encoder_context` to those existing tables, using paths relative to the manifest. No additional feature extraction or averaging is needed for repetitions. Use the matching encoder-specific table for both classifier training and testing within each outer partition. A patient vector from one encoder must not be combined with other patients' vectors from independently trained encoders into one common feature space. Equal channel numbers across different encoders do not identify the same learned signal.

PI-CAI five-encoder positional-mean export:

```bash
python 02_deep_feature_extraction/assemble_feature_tables.py --clinical private/picai_clinical.csv --cache-root work/picai/cache --output work/picai/features --clinical-features Age PSA_Total Prostate_Volume PSA_Density --modalities T2 T2_DWI-ADC --encoder-folds 0 1 2 3 4 --public-encoder-mean
```

The extraction manifest must include all five encoder records (folds 0–4) for each public configuration, with every public patient extracted by every encoder. The one-record JSON above illustrates one record only. Public cases must be known not to belong to any encoder's training set.

This produces `original_clinical.csv`, `T2.csv` and `T2_DWI-ADC.csv`, requiring exactly four clinical predictors and no DCE or BMI. Each encoder first supplies its own 960 pooled positions. The assembler converts these to float64 and takes their equal arithmetic mean over the five encoders, producing 960 positions per patient and configuration before classifier CV. This is a mean of separately pooled vectors, not weight averaging, feature-map averaging or prediction averaging. Matching indices across independent encoders remain unaligned learned signals; the positional mean is not an aligned biomarker. Fewer than five encoder caches are rejected. The assembly manifest records every contributing cache hash and the aggregation method.

Public positional-mean assembly does not accept `--outer-splits`; the classifier handles ordinary patient-stratified partitions using the resulting fixed mean tables. In both modes, use a new output folder; existing assemblies are never overwritten. Reproducing an existing run requires its images, masks, fixed weights and compatible partition records.
