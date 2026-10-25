A pipeline for reproducing : **Multimodal AI model for prebiopsy risk-stratification to detect clinically significant prostate cancer using mpMRI and clincial data.**

1. **Image preprocessing:** sequence selection, conversion, registration, DCE handling, prostate segmentation, volume calculation and cropping.
2. **Deep feature extraction:** extract nnU-Net features and combine them with clinical data.
3. **Prediction modeling:** select features and train logistic regression and XGBoost models.
4. **Statistical analysis:** evaluate performance and generate sensitivity analyses, tables and figures.

**Trained models included:** a prostate segmentation model, 15 encoder checkpoints and six prediction model files containing cross-validation fits.

See each folder’s README for instructions. Data and trained weights are supplied separately. Code is released under the MIT license.
