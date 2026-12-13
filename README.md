# HOMESCAPE | House Price Prediction

An end-to-end machine-learning project that estimates residential property sale prices from housing features. HOMESCAPE combines a documented Jupyter workflow with a polished, interactive Streamlit experience.

<p align="center">
  <a href="https://house-price-prediction-linear-regression-xhjnbmyjcgsfh6r2gwdzf.streamlit.app/"><strong>↗ Open the live HOMESCAPE app</strong></a>
</p>

## Project overview

Explore a property's characteristics, generate a model-based price estimate, and review model performance through an interactive dashboard.

### Highlights

- Interactive house-price estimator with dataset-aware input ranges.
- Area input capped at 5,000, matching the project's configured limit.
- Linear Regression model with reusable preprocessing artifacts.
- One-Hot Encoding for categorical features.
- Model evaluation using MAE, MSE, RMSE, and R².
- Insights page with actual-versus-predicted and property feature charts.
- Streamlit interface styled with an evergreen, ivory, and brass visual identity.

## Dataset

Source file: `House_Price_Dataset_2500_Rows (1).xlsx`

- **Records:** 2,500
- **Target:** `SalePrice`
- **Features:** `Area`, `Bedrooms`, `Bathrooms`, `Floors`, `Garage`, `Age`, `Location_Score`, `Distance_to_City`, `School_Rating`, `Crime_Rate`, and `Furnished`.

## Repository structure

```text
House-Price-Prediction-Linear-Regression/
├── House_Price_Prediction.ipynb
├── app.py
├── House_Price_Dataset_2500_Rows (1).xlsx
├── house_price_model.pkl
├── house_price_encoder.pkl
├── numeric_features.pkl
├── categorical_features.pkl
├── model_features.pkl
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml
```

## Run locally

1. Clone this repository:

   ```bash
   git clone https://github.com/MdJahid10080/House-Price-Prediction-Linear-Regression.git
   cd House-Price-Prediction-Linear-Regression
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Launch the application:

   ```bash
   streamlit run app.py
   ```

## Model workflow

1. Load and inspect the housing dataset.
2. Clean duplicate records and rows with missing target values.
3. Encode categorical inputs using the saved OneHotEncoder.
4. Train and evaluate the Linear Regression model using an 80/20 split.
5. Save the trained model and preprocessing artifacts for app inference.

## Deployment

The application is configured for Streamlit Community Cloud. Select this repository, use the `main` branch, and set `app.py` as the main file. Dependencies are listed in `requirements.txt`.

## Notes

- Predictions use the same price units as the dataset; the app does not assume a currency.
- Outputs are machine-learning estimates, not guaranteed sale prices or professional valuations.
- Only load pickle artifacts from trusted sources.
- If retraining the model, regenerate and commit the model and all preprocessing artifacts together.

## Author

**Md Jahid**

[GitHub profile](https://github.com/MdJahid10080) · [Live project](https://house-price-prediction-linear-regression-xhjnbmyjcgsfh6r2gwdzf.streamlit.app/)
