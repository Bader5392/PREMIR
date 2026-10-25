# Prostate MRI Prediction

Code for reproducing the study workflow: MRI preprocessing, deep feature extraction from nnU-Net, prediction model development, and statistical analysis.

## Repository structure

| Folder | Contents |
| --- | --- |
| `image_preprocessing/` | Sequence selection, DICOM conversion, registration, DCE handling, prostate segmentation preparation, volume calculation and cropping |
| `deep_feature_extraction/` | nnU-Net feature extraction and preparation of imaging/clinical feature tables |
| `prediction_model_development/` | Input preparation, MICE imputation, feature selection and cross-validated logistic regression/XGBoost models |
| `statistical_analysis/` | Performance comparisons, calibration, decision curves, sensitivity analyses, tables and figures |

## Scripts

| Script | Purpose |
| --- | --- |
| `convert_sequences.py` | Select MRI sequences and convert DICOM to NIfTI. |
| `register_images.py` | Register diffusion, ADC and DCE images to T2. |
| `process_dce.py` | Extract DCE series and generate early/peak signal images. |
| `process_prostate.py` | Prepare segmentation inputs, calculate prostate volume and crop images. |
| `extract_features.py` | Extract whole-prostate features from trained nnU-Net encoders. |
| `prepare_feature_tables.py` | Combine held-out encoder features with clinical data. |
| `prediction_model.py` | Prepare data, handle imputation, select features and train models. |
| `analyze_results.py` | Run statistical analyses and export tables, figures and reports. |

## Installation

Use Python 3.10. Run these commands from the repository root in Linux or WSL:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For image preprocessing and feature extraction, also install a PyTorch build suitable for your CPU/CUDA environment, then:

```bash
python -m pip install -r requirements-imaging.txt
```

DICOM conversion requires `dcm2niix` on `PATH`. Regenerating MICE completions requires R with `readxl`, `mice` and `openxlsx`.

## How to use

Follow the guides in order. Each explains the required inputs, commands and outputs:

1. [Image preprocessing](image_preprocessing/README.md)
2. [Deep feature extraction](deep_feature_extraction/README.md)
3. [Prediction model development](prediction_model_development/README.md)
4. [Statistical analysis](statistical_analysis/README.md)

If the seven corrected feature tables and original MICE completions are already available, start at step 3. Use `--help` to see a command's options, for example:

```bash
python -m prediction_model_development.prediction_model prepare --help
```

## Required data and study scope

Patient data, reviewed prostate masks, trained nnU-Net weights and original MICE completions are supplied separately. The default workflow reproduces the original study of 100 cases; use with another cohort requires adapting the study-specific assumptions and settings.

The original analysis used outcome-informed imputation before cross-validation and selected model representatives using outer evaluation results. Reported intervals and comparisons are conditional and exploratory.
