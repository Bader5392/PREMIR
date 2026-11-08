# PREMIER: prostate MRI prediction

Research code for predicting clinically significant prostate cancer from nnU-Net deep MRI features and clinical variables.

| Step | Contents |
| --- | --- |
| [1. Image preprocessing](01_image_preprocessing/) | Sequence selection and conversion; prostate segmentation and volume; DCE handling; registration and cropping. |
| [2. Deep feature extraction](02_deep_feature_extraction/) | Masked 3D pooling of 320 bottleneck channels into 960 features per MRI configuration; preparation of feature tables. |
| [3. Prediction modeling](03_prediction_model_development/) | Logistic regression and XGBoost using all features (Path A) or selected features (Path B). |
| [4. Statistical analysis](04_statistical_analysis/) | Performance, comparisons, calibration, decision curves, feature importance and sensitivity analyses; TIFF figures and DOCX tables. |

## Install

Use Python 3.10. Run commands from this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. MRI processing also needs **dcm2niix** on your executable search path. Feature extraction needs nnU-Net checkpoints and a [PyTorch build suitable for your hardware](https://pytorch.org/get-started/locally/); install that build before the requirements. The numbered folders explain the inputs, commands and outputs for each step.

## Run from feature tables

Start at step 3 if MRI features are already available. Put inputs in `private/` and use a new output directory:

```bash
python 03_prediction_model_development/prediction_model.py prepare --inputs private/inputs --run runs/primary
python 03_prediction_model_development/prediction_model.py train --run runs/primary --workers 6
python 03_prediction_model_development/prediction_model.py verify --run runs/primary
python 04_statistical_analysis/analyze_results.py --run runs/primary --stage all
```

Both paths use identical stratified five-fold outer cross-validation repeated five times, with five inner folds. Imputation, scaling, ranking and tuning use training data only; Path B also selects feature count within inner cross-validation. There is no PCA or variance/correlation filtering. Primary imputation uses the training PSA median; the modeling instructions also cover five predictive mean matching runs and complete-case sensitivity analysis.

Performance is summarized across outer test folds, with approximate corrected-resampled confidence intervals and paired comparisons. Validation is conditional on the supplied feature tables; it does not establish independent validation of the complete imaging pipeline. Preserve a run's saved code and protocol, and archive previous outputs before regeneration.

## Data and models

The original patient dataset cannot be published because of data protection. Exact reproduction of the numerical results requires the original feature tables and split assignments. Starting from MRI also requires the images, reviewed masks and nnU-Net checkpoints. Model weights are excluded because of their size; external download links will be added when available. Saved classifier fits are cross-validation models; a final model fitted to the full cohort is not included.

## License

[PolyForm Noncommercial 1.0.0](LICENSE) permits free non-commercial use, modification and redistribution under its terms. Commercial use requires separate permission from the rights holders. This is a source-available license with a non-commercial restriction. Third-party software retains its own licenses.
