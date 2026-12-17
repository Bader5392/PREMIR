# Configurations

- `local.json`: five clinical predictors, three MRI profiles, supplied encoder-specific splits/tables.
- `pi_cai.json`: four clinical predictors, two MRI profiles, fixed five-encoder mean tables.
- `hyperparameter_grid.json`: reference 12/16 grids implemented by the engines; editing it does not override them.

The root wrapper reads cohort profiles for preparation. The prepared run’s `protocol.json` freezes its actual settings.
