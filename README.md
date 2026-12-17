# PREMIR

MRI preprocessing, whole-gland nnU-Net features, and prostate cancer prediction with logistic regression and XGBoost.

## Setup

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-modeling.txt
```

For MRI processing, install `requirements.txt` and `dcm2niix`; choose a hardware-compatible PyTorch build.

## Workflow

1. [Preprocess MRI](01_image_preprocessing/README.md)
2. [Extract and assemble features](02_deep_feature_extraction/README.md)
3. [Train and verify classifiers](03_prediction_model_development/README.md)

[Configurations](configurations/README.md) · [Reproducibility](REPRODUCIBILITY.md) · [License](LICENSE)

Supply images, masks, clinical tables, weights and split manifests privately. Store inputs in `private/` and outputs in `work/` or `runs/`.
