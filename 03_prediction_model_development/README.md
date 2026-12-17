# Classifier development

The two standalone engines fit logistic regression and XGBoost using five repetitions of stratified nested five-fold cross-validation: 25 outer partitions, each with five inner folds. Path A uses all candidate inputs; Path B selects the feature count inside inner cross-validation (MRI-containing inputs: k = 1–15; clinical-only inputs: k = 1–5 or k = 1–4, matching the number of predictors). Both paths use the same 12-setting logistic and 16-setting XGBoost grids. Standardization for logistic regression, ranking, feature selection and tuning use training partitions only. XGBoost uses unscaled inputs. There is no imputation, PCA or correlation filtering. Both classifiers are unweighted: logistic regression uses `class_weight=None` and the nominal grid C without weight rescaling; XGBoost uses `scale_pos_weight=1`. No sample weights or class resampling are used.

The local engine defaults to the five clinical predictors below and requires supplied split/encoder-feature manifests, including when invoked directly. Generic protocol metadata describes those supplied inputs; it contains no hard-coded retained/new cohort history.

## Private inputs

Construct these inputs from the eligible PI-RADS ≥3 cohorts described in the manuscript; for PI-CAI retain the earliest examination per patient. These engines validate the supplied tables but do not perform clinical cohort screening.

The feature directory contains `original_clinical.csv`, starting with `patient_id,y`, followed by its required clinical predictors. Clinical values must be complete, positive and finite. The five-predictor profile uses `Age,PSA_Total,Prostate_Volume,PSA_Density,BMI`; the four-predictor profile omits BMI. Calculate BMI upstream from observed weight and height. Prostate volume is mask-derived in mL, and PSA density is PSA divided by volume. Outcome `y` is binary, with 1 indicating ISUP grade group ≥2.

Imaging tables are named `T2.csv`, `T2_DWI-ADC.csv` and, where supported, `T2_DWI-ADC_DCE.csv`. Each starts with `patient_id,y`, followed by distinct, finite deep-feature columns. IDs and outcomes must match the clinical table. Every table extracted with a particular encoder must use that encoder's same feature coordinates for classifier training and testing.

For fold-specific encoders, use matching encoder-compatible partitions and feature tables. Keep independently learned encoder coordinates in separate tables. Supply the current study manifests:

- `outer_splits.json`: 25 ordered records containing `outer_split`, `repeat`, `fold`, `encoder_context`, `train_ids` and `test_ids`. Indices are zero-based. Each patient is held out once per repetition; test folds must respect the supplied encoder's training membership.
- `outer_feature_manifest.json`: a schema-version-1 object with a `folds` list of 25 records. Each record contains `outer_split` and a `features` mapping from each imaging configuration to its feature CSV. Paths resolve relative to the manifest. For example, one record's mapping can be `{"T2":"features/encoder_0/T2.csv","T2_DWI-ADC":"features/encoder_0/T2_DWI-ADC.csv","T2_DWI-ADC_DCE":"features/encoder_0/T2_DWI-ADC_DCE.csv"}`. Each referenced table contains all patients in the same order as `original_clinical.csv`; the matching outer training and test subsets are taken from that table.

Optional `--provenance-manifest` preserves source/cohort/encoder records unchanged in the prepared run. The root wrapper forwards the same option. Neural-network training history is not inferred from feature or split filenames.

The clinical-only and combined configurations are assembled automatically. Reproducing an existing run requires its private inputs, masks, encoder weights and compatible partitions. Preserve the saved assignments for fold-specific encoders.

## Fold-specific encoders: five clinical predictors

Run from the repository root after installing the dependencies. Both manifests below are private prerequisites, not files supplied by this repository.

```bash
python 03_prediction_model_development/local_repeated_prediction_model.py prepare \
  --inputs private/local/features --run runs/local \
  --clinical-features Age PSA_Total Prostate_Volume PSA_Density BMI \
  --imaging-modalities T2 T2_DWI-ADC T2_DWI-ADC_DCE \
  --split-file private/local/outer_splits.json \
  --outer-feature-manifest private/local/outer_feature_manifest.json

python runs/local/code/prediction_model.py train --run runs/local --workers 5
python runs/local/code/prediction_model.py verify --run runs/local
```

## Five-encoder positional mean: four clinical predictors

Use T2w and T2w/DWI/ADC feature tables formed by the equal arithmetic mean of five separately pooled encoder vectors per configuration, with four clinical predictors. Perform this fixed, outcome-independent aggregation before classifier CV using `assemble_feature_tables.py --public-encoder-mean`. Each resulting table has 960 positions; channel indices across independently trained encoders are not aligned learned biomarkers. Without `--split-file`, this engine generates five repetitions of patient-stratified five-fold outer cross-validation using seed 42. Reproducing an existing run also requires its original patient ordering and saved partitions. This profile omits DCE and BMI.

```bash
python 03_prediction_model_development/public_repeated_prediction_model.py prepare \
  --inputs private/pi_cai/features --run runs/pi_cai \
  --clinical-features Age PSA_Total Prostate_Volume PSA_Density \
  --imaging-modalities T2 T2_DWI-ADC

python runs/pi_cai/code/prediction_model.py train --run runs/pi_cai --workers 5
python runs/pi_cai/code/prediction_model.py verify --run runs/pi_cai
```

## Outputs and resumption

Preparation freezes the inputs, protocol and an executable engine copy in the run directory. Use that frozen copy for training, verification and resumption. Hash guards reject incompatible checkpoints; archive an existing run before preparing a replacement. Verification checks saved predictions without refitting classifiers. Training produces cross-validation checkpoints, held-out probabilities and fit diagnostics under `runs/`; keep these patient-level outputs private. Use fewer workers if memory is limited.

The nnU-Net weights are fixed throughout classifier development. Evaluation is conditional on the supplied imaging features and masks. The 25 classifier partitions do not by themselves establish independence of upstream encoder training. See [the current study account and release scope](../REPRODUCIBILITY.md). Saved bundles contain cross-validation models, not a separately fitted final deployment model. Model weights and patient records are not included in this repository. Raw engine diagnostics can include additional metrics used for verification; the manuscript reports AUC, Brier, descriptive calibration and decision curves as specified in the study-design reference. Post-training statistical analysis and publication reports are outside its scope.
