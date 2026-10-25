# Prediction model development

`prediction_model.py` prepares inputs, handles MICE imputation, selects features and fits logistic regression/XGBoost with cross-validation.

To load the saved fits from the latest analysis, see [models](../models/README.md). They contain the six selected procedures across 25 outer splits; training below regenerates the full candidate analysis.

## Inputs

Place these seven CSV tables in `private/pre_imputation/`:

```text
Clinical_Only.csv
T2.csv
T2_Clinical.csv
T2_DWI-ADC.csv
T2_DWI-ADC_Clinical.csv
T2_DWI-ADC_DCE.csv
T2_DWI-ADC_DCE_Clinical.csv
```

All tables need identical ordered `patient_id` and binary `y` columns, followed by numeric predictors. Clinical columns: `Age`, `PSA_Total`, `Prostate_Volume`, `PSA_Density`, `Weight_(Kg)`, `Height_(cm)`.

The [protocol](config/protocol.json) requires 100 records, 15 Gleason ≥7 outcomes and seven original missing PSA/PSA-density pairs in negative cases; other values must be finite.

Also supply:

- `private/completions/clinical_imputation_1.csv` through `clinical_imputation_5.csv`: all patient IDs with completed PSA/PSA density; observed values must remain unchanged.
- `private/original.xlsx`: a `Folds` sheet with `Study_ID`, `PI-RADS`, `Gleason_Score_Primary`, `Gleason_Score_Secondary` and the original `csPCa` imputation variable. Integer `Study_ID` maps to `case` plus three digits.

## Prepare and train

Run from the repository root. The output directory must be new.

```bash
python 03_prediction_model_development/prediction_model.py prepare \
  --input-dir private/pre_imputation --completions-dir private/completions \
  --original-workbook private/original.xlsx --output-dir runs/reproduction

python runs/reproduction/code/prediction_model.py train \
  --revision runs/reproduction --workers 4
```

Preparation saves the inputs, settings and scripts. Training produces `results/` and `all_feature_controls/` inside the run. Rerun `train` to resume matching checkpoints; use a new run after changing inputs or code. Reduce workers to 1 if memory is limited.

## Optional: regenerate MICE completions

Requires R with `readxl`, `mice` and `openxlsx`; the study used `mice` 3.19.0.

```bash
python 03_prediction_model_development/prediction_model.py impute \
  --input-workbook private/original.xlsx --output-workbook private/mice_completions.xlsx
```

To prepare from this five-sheet workbook, replace `--completions-dir ...` with `--completions-workbook private/mice_completions.xlsx`. Exact imputation reproduction requires the original rows and R/package environment.

Continue to [statistical analysis](../04_statistical_analysis/README.md). Interpretation limits are in the [main README](../README.md#required-data-and-study-scope).
