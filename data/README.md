# Data

The datasets used in this project are **not included** in this repository.

They contain real, proprietary supply-chain records provided by the industrial
partner solely for an academic competition. Redistributing them publicly would
exceed the terms under which they were shared, so only their **schema** and the
**analysis built on top of them** are published here.

## Expected structure

To run the notebooks, place the original files in this folder using the
following layout (the notebooks expect these relative paths):

```
data/
├── kernel/
│   ├── receivals.csv          # primary dataset — historical material deliveries (target)
│   └── purchase_orders.csv    # planned procurement: ordered quantities + expected dates
├── extended/
│   ├── materials.csv          # optional metadata: material categories / classifications
│   └── transportation.csv     # optional logistics data (not used in the final models)
└── prediction_mapping.csv     # (rm_id, forecast_start_date, forecast_end_date) tuples to predict
```

## Schema summary

**`receivals.csv`** — one row per material receival
`rm_id`, `product_id`, `purchase_order_id`, `purchase_order_item_no`,
`receival_item_no`, `batch_id`, `date_arrival` (UTC timestamp), `receival_status`,
`net_weight` (kg — basis for the target variable), `supplier_id`.

**`purchase_orders.csv`** — one row per ordered item
`purchase_order_id`, `purchase_order_item_no`, `quantity`, `delivery_date`,
`product_id`, `product_version`, `created_date_time`, `modified_date_time`,
`unit_id`, `unit`, `status_id`, `status`.

**`materials.csv`** (optional) — `rm_id`, `product_id`, `product_version`,
`raw_material_alloy`, `raw_material_format_type`, `stock_location`.

**`transportation.csv`** (optional) — anonymised transporter / vehicle data with
gross / tare / net weights. Not used in the final models.

**`prediction_mapping.csv`** — `ID`, `rm_id`, `forecast_start_date`,
`forecast_end_date`. Defines exactly which forecast windows must be predicted.

## Target & metric

For each `rm_id` and each forecast window, predict the **cumulative net weight
(kg)** delivered from 1 Jan 2025 up to the window end date. Predictions are
scored with the **quantile (pinball) loss at α = 0.2**, which penalises
over-prediction more heavily than under-prediction — a deliberately conservative
objective aligned with the business cost of over-committing raw materials.
