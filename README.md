# PREMIR: prostate MRI prediction

Code accompanying **Do deep MRI features from whole-gland segmentation improve prebiopsy prediction of clinically significant prostate cancer?**

MRI preprocessing, whole-gland nnU-Net deep-feature extraction, and prediction modelling with logistic regression and XGBoost. The [study-design reference](configurations/study_design.json) records the current manuscript methods; private model and split manifests determine the actual inputs to each run.

| Step | Contents |
| --- | --- |
| [1. Image preprocessing](01_image_preprocessing/README.md) | Sequence conversion, prostate segmentation, volume calculation, DCE handling, registration and cropping. |
| [2. Deep-feature extraction](02_deep_feature_extraction/README.md) | Fixed nnU-Net inference, whole-gland pooling and feature-table preparation. |
| [3. Prediction modelling](03_prediction_model_development/README.md) | Repeated nested cross-validation, feature selection, classifier training and saved-model verification. |

The current classifier engines use **no class or sample weighting**: logistic regression uses `class_weight=None` and nominal grid C; XGBoost uses `scale_pos_weight=1`. PI-CAI uses the equal positional mean of five fixed encoder vectors per MRI configuration. See [methods and reproducibility scope](REPRODUCIBILITY.md).

## Reproducibility scope

This repository contains the executable code, configuration templates and dependency specifications needed to reproduce the computational workflow when compatible private inputs and model weights are supplied. It intentionally excludes cohort records, patient-level metadata, images, masks, feature tables, trained weights, fitted models, predictions, numerical results and post-training statistical-analysis or publication-generation code.

## Installation

Use Python 3.10 on Linux/WSL. Run commands from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-modeling.txt
```

For MRI processing, install a PyTorch 2.10.0 build suitable for your CPU/CUDA environment, then install `requirements.txt`. DICOM conversion also requires `dcm2niix` on `PATH`.

## Usage

Follow the numbered instructions above. If deep features are already available, start at step 3. The [configuration files](configurations/README.md) specify the supported input profiles and hyperparameter grids.

```bash
python run_model_development.py --help
```

Keep input data under `private/` and generated outputs under `work/` or `runs/`. Use a new output directory when inputs or settings change. Required clinical values must be complete; no imputation is performed.

## Code and models

Code, configurations and execution instructions are provided here. MRI images, clinical records, feature tables and patient-linked partitions are not included. nnU-Net inference additionally requires compatible model weights, plans and dataset metadata supplied separately. The nnU-Net weights and fitted classifier models are not currently distributed through this repository.

## License

[PolyForm Noncommercial 1.0.0](LICENSE) permits non-commercial use, modification and redistribution under its terms. Commercial use requires separate permission from the rights holders. Third-party software, datasets and separately supplied weights retain their own terms.
