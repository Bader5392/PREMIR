# Reproducibility

- Local: five clinical predictors; matching encoder-specific tables and 25 supplied outer splits.
- PI-CAI: four clinical predictors; equal positional mean of five separately pooled encoder vectors before classifier CV. Matching channel indices are not aligned biomarkers.
- Both: five repetitions of nested five-fold CV, unweighted LR/XGBoost, training-only transformations, no imputation.
- Encoders remain fixed during classifier development. Training memberships must come from the supplied model records; classifier CV alone does not establish encoder independence.
- Use each prepared run’s frozen script to resume it. Changed code or inputs require a new run directory.
- Exact reproduction requires the corresponding private data, masks, weights and partitions. Latest private run artifacts are not bundled or independently verified here.
- Dependency pins describe the release runtime; the original training nnU-Net point release was not retained.
- Post-training statistical analysis and publication rendering are outside this source release.
