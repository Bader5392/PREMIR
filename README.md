# PREMIR: prostate MRI prediction

Research code for preprocessing prostate MRI, extracting whole-gland nnU-Net deep features, and developing logistic regression and XGBoost classifiers for clinically significant prostate cancer (csPCa; ISUP grade group >=2).

The current study includes local development in 100 patients (27 csPCa) and separate external replication of the classifier-development approach in 849 eligible PI-CAI patients (403 csPCa). Both cohorts include patients with PI-RADS >=3. PI-CAI classifiers are refitted independently using fixed feature extractors; this is not external testing of a frozen local classifier.

| Step | Contents |
| --- | --- |
| [1. Image preprocessing](01_image_preprocessing/README.md) | Sequence conversion, whole-gland masks, prostate volume, DCE preparation, registration and cropping. |
| [2. Deep-feature extraction](02_deep_feature_extraction/README.md) | Fixed nnU-Net inference and whole-gland mean, maximum and population-SD pooling of 320 channels into 960 features per MRI configuration. |
| [3. Classifier development](03_prediction_model_development/README.md) | Repeated stratified nested cross-validation for logistic regression and XGBoost, using all features (Path A) or inner-selected features (Path B). |

## Installation

Use Python 3.10 on Linux/WSL. Run commands from the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-modeling.txt
```

For MRI processing, first install a PyTorch 2.10.0 build suitable for your CPU/CUDA environment, then install `requirements.txt`. DICOM conversion also requires `dcm2niix` on `PATH`. Feature extraction requires compatible nnU-Net checkpoints, plans and dataset metadata supplied separately.

## Current cohort profiles

| Setting | Local development | PI-CAI replication |
| --- | --- | --- |
| Clinical predictors | Age, PSA, whole-gland volume, PSA density, BMI | Age, PSA, whole-gland volume, PSA density |
| MRI configurations | T2w; T2w+DWI+ADC; T2w+DWI+ADC+early/peak DCE | T2w; T2w+DWI+ADC |
| Clinical records | Complete; no imputation | Complete age/PSA; mask-derived volume and PSA density; no imputation |
| Feature coordinates | A matching fixed encoder supplies all patients' features within each outer split | Fixed feature tables from the corresponding encoders |
| Classifier CV | Five repetitions of five outer folds, with five inner folds | Five repetitions of five outer folds, with five inner folds |

Local outer partitions must respect the fixed encoders' recorded training memberships. Do not generate unrelated random splits for local fold-specific encoders, or stitch different encoders' coordinates into one patient table. Repeated classifier CV remains conditional on the supplied features and masks; it does not independently validate the complete imaging pipeline.

## Run from feature tables

If features are already available, start at step 3. Clinical CSVs use `patient_id,y,Age,PSA_Total,Prostate_Volume,PSA_Density` and local `BMI`. Imaging CSVs use `patient_id,y` followed by deep-feature columns. Required predictors must be observed, positive and finite. Derive prostate volume as nonzero whole-gland mask voxels multiplied by voxel volume, divided by 1000 to obtain mL; derive PSA density as PSA/volume. Derive local BMI from observed weight and height.

The [cohort configurations](configurations/) select the matching engine and predictors. The wrapper below passes those settings to the maintained engine; it does not modify their tuning grids.

```bash
# Local: supply the 25 matching outer partitions and 25 feature-manifest records.
python run_model_development.py prepare --cohort local \
  --inputs private/local/inputs --run runs/local \
  --split-file private/local/outer_splits.json \
  --outer-feature-manifest private/local/outer_feature_manifest.json
python run_model_development.py train --run runs/local --workers 5
python run_model_development.py verify --run runs/local

# PI-CAI: T2w and biparametric features only; four clinical predictors.
python run_model_development.py prepare --cohort pi-cai \
  --inputs private/pi_cai/inputs --run runs/pi_cai \
  --split-file private/pi_cai/outer_splits.json
python run_model_development.py train --run runs/pi_cai --workers 5
python run_model_development.py verify --run runs/pi_cai
```

For a new PI-CAI development run, omitting `--split-file` generates patient-stratified outer partitions with seed 42. Exact reproduction requires the original patient order and saved partitions. See the [classifier instructions](03_prediction_model_development/README.md) for the full input and manifest schemas.

Each preparation freezes its code, inputs and protocol. Later commands use the frozen run script. Use a new run directory when any input or setting changes. Scaling, ranking, feature-count selection and tuning use the corresponding training partitions only; standardisation is applied to logistic regression. Path B selects imaging feature count from 1-15, local clinical count from 1-5 and PI-CAI clinical count from 1-4. Both algorithms use the reviewed 12-setting logistic and 16-setting XGBoost grids. There is no imputation, PCA or cohort-wide scaling.

Training creates held-out predictions, raw fold diagnostics and fitted cross-validation models locally. Keep these outputs in `runs/`; they are not patient data supplied with this repository. No full-cohort deployment model is included.

## Data and model availability

Patient images, clinical records, feature tables, patient-linked partitions and fitted model files are not included. Exact numerical reproduction requires access to those inputs, the reviewed masks and the original fixed nnU-Net checkpoints. Public PI-CAI data remain subject to the source dataset's access and reuse conditions.

The nnU-Net weights and fitted classifier models are not currently distributed through this repository. A working download location will be documented if they are released; code availability does not imply that weights are already available.

## License

[PolyForm Noncommercial 1.0.0](LICENSE) permits non-commercial use, modification and redistribution under its terms. Commercial use requires separate permission from the rights holders. Third-party software, datasets and separately supplied weights retain their own terms.
