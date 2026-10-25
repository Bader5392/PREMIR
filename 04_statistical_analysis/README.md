# Statistical analysis

`analyze_results.py` calculates performance, calibration, decision curves, PI-RADS comparisons, imputation/complete-case sensitivity and feature summaries.

## Run

After model training completes, run from the repository root:

```bash
python runs/reproduction/code/analyze_results.py \
  --revision runs/reproduction --run-all --workers 4
```

The run must include the original clinical workbook supplied during preparation. The workflow checks results, refits sensitivity models, and exports tables, figures and reports using 5,000 bootstrap draws. Use 1–4 workers.

## Outputs

Paths are inside `runs/reproduction/`:

| Folder | Contents |
| --- | --- |
| `publication/tables/` | Statistical tables and Excel workbook |
| `publication/figures/` | Main figures |
| `publication/reports/` | Text, Word and PDF reports |
| `publication/imputation_sensitivity_figures/` | Supplementary figures and captions |
| `feature_rankings/` | Feature-ranking tables and figures |
| `audit/` | Analysis plans and result checks |

To regenerate supplementary figures from completed results:

```bash
python runs/reproduction/code/analyze_results.py \
  --revision runs/reproduction --step imputation
```

Use a fresh prepared run after changing code or settings. Results are conditional and exploratory; see the [study scope](../README.md#required-data-and-study-scope).
