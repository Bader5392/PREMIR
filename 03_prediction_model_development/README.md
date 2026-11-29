# Classifier development

The two standalone engines fit logistic regression and XGBoost using five repetitions of stratified nested five-fold cross-validation: 25 outer partitions, each with five inner folds. Path A uses all candidate inputs; Path B selects the feature count inside inner cross-validation (MRI-containing inputs: k = 1–15; clinical-only inputs: k = 1–5 locally and k = 1–4 in PI-CAI). Both paths use the same 12-setting logistic and 16-setting XGBoost grids. Standardization for logistic regression, ranking, feature selection and tuning use training partitions only. XGBoost uses unscaled inputs. There is no imputation, PCA or correlation filtering.

## Private inputs

Each cohort's feature directory contains `original_clinical.csv`, starting with `patient_id,y`, followed by its required clinical predictors. Clinical values must be complete, positive and finite. Local predictors are `Age,PSA_Total,Prostate_Volume,PSA_Density,BMI`; PI-CAI uses the four shared predictors without BMI. Calculate BMI upstream from observed weight and height. Prostate volume is mask-derived in mL, and PSA density is PSA divided by volume. Outcome `y` is binary, with 1 indicating ISUP grade group ≥2.

Fixed-encoder imaging tables are named `T2.csv`, `T2_DWI-ADC.csv` and, locally, `T2_DWI-ADC_DCE.csv`. Each starts with `patient_id,y`, followed by distinct, finite deep-feature columns. IDs and outcomes must match the clinical table. Every table extracted with a particular encoder must use that encoder's same feature coordinates for classifier training and testing.

The local analysis requires private encoder-compatible partitions and fold-specific feature tables. Do not combine independently learned encoder coordinates into one cohort-wide table. Supply:

- `outer_splits.json`: 25 ordered records containing `outer_split`, `repeat`, `fold`, `train_ids` and `test_ids`. Indices are zero-based. Each patient is held out once per repetition; test folds must respect the supplied encoder's training membership.
- `outer_feature_manifest.json`: a schema-version-1 object with a `folds` list of 25 records. Each record contains `outer_split` and a `features` mapping from each imaging configuration to its feature CSV. Paths resolve relative to the manifest. For example, one record's mapping can be `{"T2":"features/encoder_0/T2.csv","T2_DWI-ADC":"features/encoder_0/T2_DWI-ADC.csv","T2_DWI-ADC_DCE":"features/encoder_0/T2_DWI-ADC_DCE.csv"}`. Each referenced table contains all patients in the same order as `original_clinical.csv`; the matching outer training and test subsets are taken from that table.

The clinical-only and combined configurations are assembled automatically. Exact study replication requires the original private inputs, reviewed masks, encoder weights and compatible partitions; these are not included. A newly generated partition file is not a substitute for the study's local encoder-compatible assignments.

## Local cohort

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

## PI-CAI replication

PI-CAI uses fixed T2w and T2w/DWI/ADC feature tables. Classifiers are fitted independently within this cohort; the local classifiers are not transferred. Without `--split-file`, the public engine generates five repeated patient-stratified outer folds using seed 42. Reproducing the exact study also requires its original patient ordering and inputs. DCE and BMI are not used in PI-CAI.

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

The nnU-Net weights are fixed throughout classifier development. Evaluation is conditional on the supplied imaging features and masks. Saved bundles contain cross-validation models, not a separately fitted final deployment model. Model weights and patient records are not included in this repository. Post-training statistical analysis and publication reports are outside its scope.
