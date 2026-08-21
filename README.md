# Istanbul Real Estate Anomaly Detection

Unsupervised anomaly detection on Istanbul apartment listings (2026), built to flag mispriced, mislabeled, or otherwise unusual real estate listings using an ensemble of Isolation Forest, Local Outlier Factor (LOF), and DBSCAN.

## Overview

Real estate listing platforms often contain data entry errors, outdated prices, or genuinely unusual properties that don't fit typical market patterns. This project builds an unsupervised pipeline that:

1. Cleans and validates a raw listings dataset
2. Engineers price-ratio and area-ratio features relative to district/neighborhood medians
3. Runs three complementary anomaly detection algorithms
4. Combines their outputs with a majority-vote ensemble
5. Tags each anomaly with a human-readable reason
6. Visualizes results with PCA and exports a labeled dataset

## Results

On a cleaned dataset of **24,732** listings, the ensemble flagged **684** listings (**~2.77%**) as anomalies. Anomalies were mainly associated with:

- Extremely high/low price per square meter
- Unusual price ratio relative to the district median
- Unusually large property size
- Room-to-area mismatches

A 2D PCA projection of the feature space showed the first two components explaining ~65% of total variance.

## Methodology

| Step | Description |
|---|---|
| Data cleaning | Remove records with non-positive price/area, net area greater than gross area, and domain-based cutoffs on rooms, floors, bathroom count, and building age |
| Feature engineering | `district_price_ratio`, `neighborhood_price_ratio`, `net_gross_ratio`, `sqm_per_room`, `bathroom_per_room`, `maintenance_per_sqm` |
| Preprocessing | Median/most-frequent imputation, log-transform of skewed features, standard scaling, one-hot encoding via a scikit-learn `ColumnTransformer` |
| Models | `IsolationForest`, `LocalOutlierFactor`, `DBSCAN` (contamination ≈ 5% each, tuned independently) |
| Ensemble | A listing is a final anomaly if at least 2 of the 3 models flag it (majority vote) |
| Explainability | Rule-based tagging of *why* each listing was flagged (price/sqm extremes, size, room/area ratio, district ratio) |
| Dimensionality reduction | PCA (7 components) for 2D visualization only — not used in detection |

## Repository Structure

```
.
├── istanbul_real_estate_anomaly_detection.ipynb   # Main analysis notebook
├── data/
│   └── istanbul_apartment_prices_2026.csv         # Input dataset (not included, see below)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Dataset

This project uses the **Istanbul Apartment Prices 2026** dataset, which contains real estate listing information for apartments in Istanbul, with columns including:

`listing_id`, `price`, `price_per_sqm`, `district`, `neighborhood`, `gross_sqm`, `net_sqm`, `rooms`, `halls`, `total_rooms`, `floor`, `total_floors`, `building_age`, `bathroom_count`, `is_in_complex`, `maintenance_fee`, `building_condition`, `heating_type`, `furnished`, `usage_status`, `credit_eligible`, `deed_status`, `exchange`.

> The dataset is not included in this repository. Download the CSV file from Kaggle and place it in the project directory before running the notebook.
The original dataset is available on Kaggle:

**Dataset source:** [Istanbul Apartment Prices 2026 – Kaggle](https://www.kaggle.com/datasets/brahimenesulusoy/istanbul-apartment-prices-2026)

## Getting Started

```bash
git clone https://github.com/evinozcelik/istanbul-real-estate-anomaly-detection.git
cd istanbul-real-estate-anomaly-detection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook istanbul_real_estate_anomaly_detection.ipynb
```

## Output

Running the full notebook produces `real_estate_anomaly_results.csv`, containing every listing with its anomaly labels from each model (`isolation_forest`, `lof`, `dbscan`), combined `anomaly_votes` (0-3), final `final_anomaly` label, and a plain-text `anomaly_reasons` explanation.

## Tech Stack

- Python 3.12
- pandas, numpy
- scikit-learn (IsolationForest, LocalOutlierFactor, DBSCAN, PCA, preprocessing pipelines)
- matplotlib, seaborn

