# Statistical analysis

**Input:** a completed model run, including the original clinical workbook supplied during input preparation. **Output:** performance comparisons, sensitivity results, figures, tables and reports.

All statistical calculations, sensitivity refits, figures, report exports and result checks are contained in `analyze_results.py`. Sensitivity refitting uses the model definitions in the prediction-model stage.

## Run

From the repository root:

```bash
RUN="runs/reproduction"
python "$RUN/code/analyze_results.py" --revision "$RUN" --run-all --workers 4
```

This command runs the latest study workflow in order:

1. Verify model outputs and record the assessment plans.
2. Refit the fixed sensitivity procedures on MICE completions 2–5 and complete cases.
3. Calculate performance, paired comparisons, calibration, decision curves and PI-RADS comparisons.
4. Generate and verify the main tables, figures and reports.
5. Generate feature-ranking and supplementary imputation figures.

The default uses 5,000 bootstrap draws and the recorded seed. Existing matching sensitivity checkpoints can resume. A failed check stops the workflow.

| Output folder inside the run | Contents |
| --- | --- |
| `publication/tables/` | Performance, comparisons, calibration and sensitivity tables; Excel workbook |
| `publication/figures/` | Main result figures |
| `publication/reports/` | Text, Word and PDF reports |
| `publication/imputation_sensitivity_figures/` | Supplementary imputation figures and captions |
| `feature_rankings/` | Feature-ranking figures and tables |
| `audit/` | Assessment plans and verification records |

## Individual operations

After fitting and verification are complete, omit `--run-all` to regenerate the main statistical report. To regenerate only the supplementary figures:

```bash
python "$RUN/code/analyze_results.py" --step imputation --revision "$RUN"
```

The script is organized into sections for shared statistical methods, clinical utility, model performance, PI-RADS, sensitivity analyses, feature rankings, figure generation, document export and result verification.

The main analysis uses each patient's mean held-out probability across repeats. Model and feature-count representatives were selected using outer results, so bootstrap intervals and DeLong comparisons are conditional and exploratory. Separate MICE completions are not pooled as independent observations. Supplementary figures retain the original study's model identities and fit counts. See [study scope](../README.md#required-data-and-study-scope).
