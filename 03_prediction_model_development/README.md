# Classifier development

LR and XGBoost; five repetitions of nested five-fold CV. Path A: all inputs. Path B: inner-selected k (1–15 for MRI; 1–clinical predictor count otherwise). Common grids: 12 LR / 16 XGBoost settings. LR scaling, ranking, selection and tuning use training partitions only. No imputation, weighting, resampling, PCA or correlation filtering.

## Inputs

- Prepare the manuscript’s eligible PI-RADS ≥3 cohorts; retain the earliest examination per PI-CAI patient.
- `original_clinical.csv`: `patient_id,y,Age,PSA_Total,Prostate_Volume,PSA_Density`, plus local `BMI`. Complete positive finite values required; `y=1` means ISUP ≥2.
- MRI CSVs: `patient_id,y` plus 960 feature columns; matching IDs, outcomes and order.
- Local `outer_splits.json`: 25 ordered records with `outer_split`, `repeat`, `fold`, `encoder_context`, `train_ids`, `test_ids`.
- Local `outer_feature_manifest.json`: `{"schema_version":1,"folds":[{"outer_split":0,"features":{"T2":"relative/path/T2.csv"}}]}`. Expand to all 25 splits and all MRI profiles; each table contains every patient. Use the same encoder coordinates for training and testing within each split.

## Local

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

## PI-CAI

Use the five-encoder mean tables from [feature assembly](../02_deep_feature_extraction/README.md), with four clinical predictors and no DCE.

```bash
python 03_prediction_model_development/public_repeated_prediction_model.py prepare \
  --inputs private/pi_cai/features --run runs/pi_cai \
  --clinical-features Age PSA_Total Prostate_Volume PSA_Density \
  --imaging-modalities T2 T2_DWI-ADC

python runs/pi_cai/code/prediction_model.py train --run runs/pi_cai --workers 5
python runs/pi_cai/code/prediction_model.py verify --run runs/pi_cai
```

Optional `--provenance-manifest` copies private source records unchanged. PI-CAI can accept `--split-file`; otherwise it generates repeated stratified folds with seed 42.

`prepare` freezes inputs, protocol and code. Use that frozen script for training, verification and resumption. Keep fitted models/predictions private; do not overwrite runs. Saved CV models are not a separately fitted deployment model. Root wrapper: `python run_model_development.py --help`.
