# Week 13 Deployment — Simple Linear Regression (Kelompok 7)

Streamlit app for the retail crime-rate screening project. The app evaluates and deploys the **Simple Linear Regression (SLR)** model for predicting a city's next-year `Selected_Crime_Rate` from its current-year rate.

## Source alignment and important note

The uploaded revised notebook `11_Final_Retail_Data_Analysis_Kelompok_7_Revised.ipynb` contains the final master-data construction, K-Means, classification, and time-series sections. It does **not** contain SLR implementation cells. The SLR method, temporal evaluation design, and reported metrics are described in the team's PDF report (Chapter IV, Section F, pages 34–35; Chapter III, Section H, page 14). This project implements that documented SLR method; it does not claim to copy SLR code from the notebook.

## Model design

- Feature: `Current_Selected_Crime_Rate` (year t)
- Target: `Next_Year_Selected_Crime_Rate` (year t+1)
- Training: 2022 → 2023
- Validation: 2023 → 2024
- Testing: 2024 → 2025
- Algorithm: `sklearn.linear_model.LinearRegression`
- Prediction floor: negative predicted rates are clipped to zero, consistent with the report.
- Final 2026 illustration: refit on all available adjacent-year pairs, then predict from 2025 rates. This is an exploratory projection, not a validated forecast against actual 2026 data.

## Report benchmark (for reference only)

| Model | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Simple Linear Regression | 429.223 | 472.558 | 5,847.717 | 0.745 |
| Multiple Linear Regression | 449.617 | 514.615 | 6,071.360 | 0.725 |
| Persistence | 455.067 | 519.169 | 6,847.819 | 0.650 |
| Polynomial Regression degree 2 | 497.886 | 574.352 | 7,809.275 | 0.545 |

The app displays those report results separately from metrics recalculated using the CSV you upload. Recalculated metrics may differ if the CSV version, cleaning, or included rows differ.

## Files

```text
Week13_SLR_Deployment_Kelompok7/
├── streamlit_app.py
├── regression_core.py
├── requirements.txt
├── README.md
└── data/
    └── README.md
```

`Master_Dataset.csv` is intentionally not bundled. Add the group's actual 89-column final dataset to `data/`, or upload it through the app's sidebar. Keep the CSV private if it is not authorized for public distribution.

## Required CSV columns

- `Place_FIPS`
- `Year`
- `State`
- `City`
- `Selected_Crime_Rate`

Use the group's final master file (report: 27,911 rows and 89 columns). The `Place_FIPS` key is treated as text to preserve leading zeroes.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository, for example `week13-slr-kelompok7`.
2. Upload the contents of this folder to the repository root (not the ZIP itself).
3. Add `data/Master_Dataset.csv` only if the dataset is approved for public hosting and is within GitHub's file-size limits. Otherwise, use the in-app uploader or an approved private/remote data source.
4. Open https://share.streamlit.io/ and connect GitHub.
5. Create an app using branch `main` and main file path `streamlit_app.py`.
6. Deploy and test the app URL.

## Interpretation cautions

- MAE/RMSE are in crime-rate units per 100,000 FBI population, not incident counts or store-loss amounts.
- R² is not classification accuracy.
- A high RMSE relative to MAE can indicate extreme residuals.
- SLR uses one predictor and is a screening model, not a causal model.
- The 2026 projection is not validated against actual 2026 data.
- FBI records are reported crime data; reporting coverage/geographic boundaries may be incomplete or unmatched.
- This city-level output is not a store-level safety assessment or investment decision.
