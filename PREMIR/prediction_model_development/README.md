# Prediction model development

**Input:** seven aligned feature tables and the original clinical MICE completions. **Output:** fixed-k and all-feature model checkpoints with held-out predictions.

`prediction_model.py` contains input preparation, feature selection, preprocessing, cross-validation, logistic regression, XGBoost, checkpoint handling and the original MICE calculation.

## Required inputs

The input directory must contain these comma-separated CSV files:

```text
Clinical_Only.csv
T2.csv
T2_Clinical.csv
T2_DWI-ADC.csv
T2_DWI-ADC_Clinical.csv
T2_DWI-ADC_DCE.csv
T2_DWI-ADC_DCE_Clinical.csv
```

Every table needs identical ordered `patient_id` and binary `y` columns, followed only by intended numeric predictors. Clinical columns are `Age`, `PSA_Total`, `Prostate_Volume`, `PSA_Density`, `Weight_(Kg)`, and `Height_(cm)`.

The supplied [protocol](config/protocol.json) reproduces the original 100-record, 15-event study. Its pre-imputation inputs have seven paired missing PSA/PSA-density values, all in negative-outcome records; other predictors are finite. Preserve the original row order and corrected feature values. See [feature assembly](../deep_feature_extraction/README.md) if these tables are not yet available.

Supply the five original completions using either:

- `clinical_imputation_1.csv` through `clinical_imputation_5.csv`, identified by `patient_id`;
- `Dataset_imputed_1.xlsx` through `Dataset_imputed_5.xlsx`, with `Folds` sheets and integer `Study_ID`; or
- one workbook containing `Imputation_1` through `Imputation_5` sheets.

Completions must cover all cases and contain completed `PSA_Total` and `PSA_Density`. Integer `Study_ID` maps to `case` plus three digits. Supplied observed values must agree with the original clinical table.

For statistical reporting, also supply the original workbook with a `Folds` sheet containing `Study_ID`, `PI-RADS`, `Gleason_Score_Primary`, `Gleason_Score_Secondary`, and the original `csPCa` imputation variable. The current `y` is checked against Gleason sum ≥7; it is not inferred from that imputation variable.

## 1. Prepare the run

```bash
python -m prediction_model_development.prediction_model prepare \
  --input-dir private/pre_imputation \
  --completions-dir private/completions \
  --original-workbook private/original.xlsx \
  --output-dir runs/reproduction
```

For a single five-sheet workbook, replace `--completions-dir` with `--completions-workbook private/mice_completions.xlsx`. To check the original saved partitions, add `--splits-file private/expected_outer_splits.json`.

Use a new output directory. Preparation fills only the missing PSA/PSA-density cells, verifies supplied values, and saves the protocol, completed inputs, splits and source hashes. It also snapshots the required model and statistics scripts into `runs/reproduction/code/`; the following commands use that snapshot to keep fitting and verification consistent.

## 2. Fit models

```bash
RUN="runs/reproduction"
python "$RUN/code/prediction_model.py" train --revision "$RUN" --workers 4
```

The fixed-k pipeline evaluates logistic regression and XGBoost with training-only filtering, scaling and ranking. The protocol specifies five outer folds repeated five times, and five inner folds repeated five times for fixed-k ranking. All-feature controls use their specified five-fold, single-repeat inner design. Checkpoints resume only when inputs and settings match.

The script runs both model sets in sequence and uses bounded parallel workers. Use `prepare --help`, `train --help` or `impute --help` for command options.

Predictions and checkpoints are saved under `runs/reproduction/results/` and `runs/reproduction/all_feature_controls/`. Continue with [statistical analysis](../statistical_analysis/README.md).

## Original imputation calculation

To reproduce the original imputation itself, use the same Python script:

```bash
python -m prediction_model_development.prediction_model impute \
  --input-workbook private/original.xlsx \
  --output-workbook private/mice_completions.xlsx
```

This command runs the embedded original R calculation through `Rscript`. Install R and the `readxl`, `mice`, and `openxlsx` packages; the output contains five completion sheets. Exact completion reproduction also requires the original input rows and R/package environment; the recorded `mice` version was 3.19.0. Original outcome-informed imputation occurred before CV. The modeling pipeline uses the supplied completed values without fitting another imputer; see [study scope](../README.md#required-data-and-study-scope).
