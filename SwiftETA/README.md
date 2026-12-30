# SwiftETA

![SwiftETA](assets/banner.png)

![Python](https://img.shields.io/badge/Python-3.13-indigo) ![scikit-learn](https://img.shields.io/badge/scikit--learn-regression-cyan) ![Jupyter](https://img.shields.io/badge/Jupyter-notebook-amber)

Predict fictional food delivery duration and evaluate whether temporal and distance-traffic features improve regression. Source: Workora Data Science Task 3, internship practice.

## Dataset and workflow

2,000 orders, 9 columns, 53 missing weather values, 40 missing traffic values, no duplicate records. The source kit is fictional and educational. Copy the original CSV into data/raw/ before execution.

| Field | Meaning |
|---|---|
| delivery_id | Identifier, excluded |
| order_time | Timestamp, used to derive features |
| zone, weather, vehicle | Categorical context |
| distance_km, traffic_level, items | Numeric context |
| delivery_minutes | Regression target |

![Architecture](assets/pipeline_architecture.png)

| Engineered feature | Definition | Purpose |
|---|---|---|
| hour | timestamp hour | Time-of-day effects |
| rush_hour | hour in 12, 13, 19, 20, 21 | Meal peaks |
| weekend | day of week >= 5 | Weekend conditions |
| dist_x_traffic | distance × traffic | Interaction; missing traffic propagates |

The official split uses 80/20 with seed 42 (1,600 training, 400 test). Five unshuffled training folds are shared across models. Median imputation and constant unknown categorical imputation followed by one-hot encoding are fitted within each pipeline and fold. Target and ID are excluded. Traffic and weather are assumed known at order time.

The baseline predicts the training mean; linear regression fits an additive model including interaction effects; the forest uses 200 trees with seed 42. Selection is frozen using training CV before final test evaluation.

## Results

| Model | CV MAE | CV SD | Test MAE | RMSE | R² | Baseline improvement |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 8.254 | 0.574 | 8.556 | 11.791 | -0.001 | 0% |
| Linear engineered | 4.732 | 0.101 | 4.802 | 6.519 | 0.694 | 43.88% |
| Forest engineered | 5.182 | 0.177 | 5.171 | 7.135 | 0.634 | 39.57% |

| Model family | Original CV MAE | Engineered CV MAE | Reduction |
|---|---:|---:|---:|
| Linear | 4.905 | 4.732 | 3.52% |
| Forest | 5.311 | 5.182 | 2.42% |

Linear regression is preferred for lower training CV MAE and simple interpretation. Held-out mean absolute error is approximately 4.80 minutes. See [fold scores](reports/results/cross_validation_results.csv), [business insights](reports/business_insights.md) and [validation](reports/validation.md).

![Exploration](reports/figures/eda_overview.png)
![Models](reports/figures/model_comparison.png)
![Diagnostics](reports/figures/diagnostics.png)

## Reproduce

From the project root with Python 3.13:

~~~sh
python -m pip install -r requirements.txt
python -m src.train
python -m pytest -q
python build_notebook.py
~~~

The notebook can also be opened in Jupyter and executed in order. For Colab, upload the complete project folder as a ZIP, extract it under /content, change working directory to SwiftETA, install the requirements (adjust Python-version-specific pins if necessary), and open notebooks/SwiftETA.ipynb. Add the original CSV at data/raw/ds_delivery_times_v1.csv.

~~~python
from src.predict import predict
predict({"order_time":"2026-07-06 19:00","distance_km":3.5,"traffic_level":2,
         "items":2,"zone":"Riverside","weather":"Clear","vehicle":"Motorbike"})
~~~

The output is an estimated number of minutes. Load Joblib models only from trusted sources.

## Project layout

- data/raw/ original (local-only) dataset
- notebooks/ executed analysis
- src/ shared training, feature engineering, evaluation, inference and reporting
- models/ generated local model and metadata
- reports/ aggregate tables, charts, and validation
- assets/ visual identity
- tests/ regression and data integrity checks
- references/ source attribution

## Limitations and distribution

Fictional data does not establish real-world or future performance. Random splitting evaluates held-out records from the same dataset. Coefficients have conditional interpretation and cannot establish causality. Weather and traffic availability at inference is an assumption. The PDF guide could not be extracted; the starter notebook and START-HERE were consulted.

Keep the original dataset, source kit, Joblib weights, row-level prediction exports and largest-error records local until redistribution rights are clarified. The completed notebook displays only aggregate or derived results. Regenerate artifacts using the local data. No dataset or software license is asserted.
