# PREMIR: Prostate MRI Prediction

Reproduction code for MRI preprocessing, nnU-Net feature extraction and prediction modeling.

## Installation

Use Python 3.10 on Linux/WSL. Run commands from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Install PyTorch for your CPU/CUDA environment, then:

```bash
python -m pip install -r requirements.txt
```

DICOM conversion also needs `dcm2niix`.

## Workflow

| Step | Guide | Purpose |
| --- | --- | --- |
| 1 | [Image preprocessing](01_image_preprocessing/README.md) | Select, convert, register and crop MRI; prepare prostate masks and DCE images |
| 2 | [Deep feature extraction](02_deep_feature_extraction/README.md) | Extract nnU-Net features and combine them with clinical data |
| 3 | [Prediction modeling](03_prediction_model_development/README.md) | Prepare inputs, select features and train logistic regression/XGBoost |


## Required data and study scope

Due to their size, the trained models are not hosted in this GitHub repository. External download links will be provided here in the future. See the [model guide](models/README.md) for their contents and loading instructions.

The original dataset cannot be publicly shared due to data protection requirements. Exact reproduction requires access to the original data, reviewed masks, fold assignments and imputed clinical values. Defaults reproduce the original 100-record study and require adaptation for another cohort.


## License

[MIT](LICENSE) for this code. Dependencies, patient data and externally supplied weights retain their own terms.
