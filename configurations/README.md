# Classifier configurations

`local.json` and `pi_cai.json` are read by `../run_model_development.py` to choose the classifier engine, clinical predictors and MRI configurations during preparation. Each uses five repetitions of five outer folds and five inner folds, with no imputation, class weighting, sample weighting or resampling. Logistic C remains the nominal grid value and XGBoost scale_pos_weight is 1. PI-CAI tables must contain five-encoder positional means; local tables remain encoder-specific.

`hyperparameter_grid.json` records the common 12-setting logistic regression and 16-setting XGBoost grids and fixed estimator settings. It documents the settings implemented in each engine; editing this reference file does not change an engine. The generated run `protocol.json` is the authoritative frozen configuration for that run.

Patient-linked partitions, feature tables and encoder paths must be supplied privately. The local profile requires matching encoder-compatible partitions and feature tables for all 25 outer splits. See the classifier README for the schemas.

`study_design.json` is a reference for the current manuscript, including cohort counts, the author-confirmed feature-training account and statistical reporting. It is not a training-membership record or a runner override. A preparation uses the actual supplied private manifests; study reference counts must not be applied to a different dataset.
