# PREMIR: Multimodal AI for prebiopsy risk-stratification of clinically prostate cancer using mpMRI and clincal Data, reproducible pipeline

1. **Image preprocessing:** sequence selection, conversion, registration, DCE handling, prostate segmentation, volume calculation and cropping.
2. **Deep feature extraction:** extract nnU-Net features and combine them with clinical data.
3. **Prediction modeling:** select features and train logistic regression and XGBoost models.
4. **Statistical analysis:** evaluate performance and generate sensitivity analyses, tables and figures.

See each folder’s README for instructions. Data and trained weights are supplied separately. Code is released under the MIT license.
