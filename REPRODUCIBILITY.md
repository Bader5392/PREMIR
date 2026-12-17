# Methods and reproducibility scope

This source release follows the current manuscript study design, summarized in [study_design.json](configurations/study_design.json). It does not contain participant records, model weights, training-membership records, fitted classifier outputs or numerical study results.

## Study workflow

| Component | Current manuscript configuration | Released implementation |
| --- | --- | --- |
| Cohorts | Local 100 patients / 27 csPCa; separate PI-CAI 849 / 403 | Counts are study reference metadata, not hard-coded input sizes. |
| Clinical predictors | Age, PSA, mask-derived volume, PSA density; BMI locally | Local defaults include BMI; public defaults use the four shared predictors. Complete finite values required. |
| Feature models | Five fixed nnU-Net v2 models per local one-, three- and five-channel profile; 80 training examinations per model within the final local cohort | Model training is performed separately. Supply the actual weights, plans, dataset descriptions and memberships through private extraction manifests. |
| Anatomical masks | Separate PROMISE12-trained model with local review/correction; supplied PI-CAI AI masks | Preprocessing helpers accept the appropriate anatomical masks; these are distinct from cancer labels and feature networks. |
| Features | 320 channel means, maxima and population SDs, giving 960 positions | Direct fixed-weight forward at `encoder.stages.4.0.convs.1.conv`; nearest-neighbour gland ROI mapping and exclusion of padding. |
| Local classifier inputs | Matching encoder-specific feature tables for both training and testing in each outer split | Explicit 25-record split and outer-feature manifests required. No cohort revision or retained/new-patient grouping is inferred. |
| PI-CAI classifier inputs | Equal positional mean of five separately pooled vectors per MRI profile, before CV | `assemble_feature_tables.py --public-encoder-mean`; all five encoder caches required. Positions across independent encoders are not aligned biomarkers. |
| Classifier development | LR / XGBoost; Path A all inputs; Path B inner-selected k; unweighted; no imputation, PCA or correlation filtering | Same 12-setting LR / 16-setting XGBoost grids; training-only scaling/ranking/selection and tuning. |
| Validation | Five repetitions of five outer folds and five stratified inner folds | Local assignments come from supplied encoder-compatible manifests; public assignments are supplied or generated with repeated stratification. The supplied assignments are preserved. |
| Statistical reporting | Mean outer-fold AUC/Brier; paired fold ΔAUC and approximate dependence-adjusted uncertainty; descriptive calibration/DCA | Engines export outer metrics and probabilities. Post-training statistics and publication rendering remain outside this release; their formulas and scope are recorded in the study-design reference. |
| Segmentation reporting | Dice agreement with existing gland masks, with the limitations described in the manuscript | Feature extraction is not an independent expert-reference segmentation-validation program; manuscript Dice results are not recomputed by these scripts. |

## Release versus completed runs

Earlier source snapshots embedded run-specific cohort history in generic protocol text. The release now derives partition metadata from the supplied inputs and does not infer a training cohort from a classifier split. The author confirmed a newer completed run with the current manuscript training account. Its private artifacts were not supplied for this repository audit; this release therefore does not certify their provenance or numerical reproduction.

The classifier engines have a new source/version identity. Do not copy them into an existing run or use them to resume an older checkpoint. Use the original executable retained with that run, or prepare a new run directory. Prior commits and private archived snapshots preserve earlier code and provenance. This source update does not refit a study model or change a submitted estimate.

Current release engine SHA-256 values:

- `local_repeated_prediction_model.py`: `5e6b601517d3b2bcd32a6b27decd80fe202cfbcba54559c6956e5e0248c6aac0`
- `public_repeated_prediction_model.py`: `31b9e69a1e03965421d72cdfc5a3a1047d116f88cb3f77105bc9872cd689c485`

The dependency pins specify the supported release runtime. In particular, the pinned nnU-Net point release must not be interpreted as the original feature-network training version: the manuscript reports nnU-Net v2 but does not retain its exact training point release. The recorded training runtime was PyTorch 2.10.0+cu128 on an NVIDIA GeForce RTX 4070 Ti.

Exact result reproduction additionally requires the corresponding private images/masks, weights, feature tables, patient order, outer/inner splits and fitted-run records. The public source alone cannot establish encoder-level independence or verify a training-membership claim.
