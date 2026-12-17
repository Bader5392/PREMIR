# Current analysis code provenance

This update supersedes the older weighted classifier scripts and single-encoder public export instructions. Existing weighted runs cannot be resumed with these engines; prepare a new run for a new analysis. The update itself does not refit models or change the submitted estimates.

## Classifier engines

The two engine files are byte-for-byte copies of the executable snapshots retained with the completed unweighted local and PI-CAI runs. Both require an unweighted protocol: logistic regression uses `class_weight=None`, with nominal grid C and no weight rescaling; XGBoost uses `scale_pos_weight=1.0`. Estimator fitting receives no sample weights. There is no class resampling. The 12/16 candidate grids, training-only transformations, inner feature selection and five repetitions of nested 5-by-5 classifier CV are retained.

| Engine | SHA-256 of retained executable snapshot |
| --- | --- |
| `local_repeated_prediction_model.py` | `ef9e5411bdbd2e35bd38650bd5beef699825189941a14896b701dd2931a2b32d` |
| `public_repeated_prediction_model.py` | `eaf5d667b18f47c071de27f20681efc95e1a84eac6278dd6eff8f88eb062c1fb` |

## PI-CAI feature construction

For each of T2w and T2w/DWI/ADC, five fixed encoder instances each produce a 960-position vector (320 means, maxima and population SDs within the anatomical gland ROI). Each vector is converted to float64, then the five vectors are averaged equally by pooling/channel position before classifier CV. Classifiers are developed separately in PI-CAI; this is not external testing of a frozen local classifier. Independently learned channel positions are unaligned signals, so the mean is not an aligned biomarker. Local classifier partitions instead use separate matching encoder tables, without this averaging.

The published assembler now exposes this operation as `--public-encoder-mean`, requires five distinct encoder folds, and records the contributing cache hashes. This portable export implements the aggregation used to construct the retained PI-CAI inputs. It does not imply the original runs used this newly added CLI option.

Feature-network weights remain fixed during classifier development. The feature networks comprise five nnU-Net v2 instances per one-, three- and five-channel profile, trained on 80-patient subsets within the local 100-patient cohort. The separate PROMISE12-trained anatomical mask model has a different role. Known historical image overlap and encoder-compatibility constraints limit independent end-to-end local validation. Classifier CV repetitions do not remove these upstream limitations.

Patient-linked inputs, partitions, fitted bundles, prediction files and model weights are excluded. Post-training statistical analysis and publication-generation code remain outside this repository's release scope. Exact historical replication also requires the retained input ordering, masks, encoders, splits and software environment; the supplied defaults alone do not establish numerical reproduction.
