# Models

This folder documents the final trained models. The **full trained booster is
intentionally not committed** — it is a binary artifact derived from proprietary
data and is of little use without the original datasets.

What *is* included:

- **`best_xgb_model_meta.json`** — the configuration of the final XGBoost model:
  the complete ordered list of `feature_columns`, the categorical `rm_id`
  encoding, the quantile level (`α = 0.2`), the Optuna-selected `best_params`,
  the `best_iteration`, and the best validation score. This is the genuinely
  reusable, inspectable part of the artifact and fully documents how the model
  was built.

To regenerate the full model, run `notebooks/02_xgboost_forecasting.ipynb`
against the original data (see [`../data/README.md`](../data/README.md)).

> If you do want to version the full `.json` booster, prefer
> [Git LFS](https://git-lfs.com/) rather than committing the raw ~9 MB file.
