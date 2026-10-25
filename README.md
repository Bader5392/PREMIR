# PREMIR: Prostate MRI Prediction

Reproduction code for MRI preprocessing, nnU-Net feature extraction, prediction modeling and statistical analysis.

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

DICOM conversion also needs `dcm2niix`. Optional MICE regeneration needs R with `readxl`, `mice` and `openxlsx`.

## Workflow

| Step | Guide | Purpose |
| --- | --- | --- |
| 1 | [Image preprocessing](01_image_preprocessing/README.md) | Select, convert, register and crop MRI; prepare prostate masks and DCE images |
| 2 | [Deep feature extraction](02_deep_feature_extraction/README.md) | Extract nnU-Net features and combine them with clinical data |
| 3 | [Prediction modeling](03_prediction_model_development/README.md) | Prepare inputs, select features and train logistic regression/XGBoost |
| 4 | [Statistical analysis](04_statistical_analysis/README.md) | Generate comparisons, sensitivity analyses, tables and figures |

Start at step 3 if the feature tables and MICE completions are ready. Each script accepts `--help`; for subcommands, use e.g. `prepare --help`.

## Required data and study scope

Due to their size, the trained models are not hosted in this GitHub repository. External download links will be provided here in the future. See the [model guide](models/README.md) for their contents and loading instructions.

The original dataset cannot be publicly shared due to data protection requirements. Exact reproduction requires access to the original data, reviewed masks, fold assignments and imputed clinical values. Defaults reproduce the original 100-record study and require adaptation for another cohort.

Results are exploratory: imputation precedes cross-validation, model selection uses outer results, and source metadata records unresolved shared MRI content and incomplete mask provenance.

## License

[MIT](LICENSE) for this code. Dependencies, patient data and externally supplied weights retain their own terms.
