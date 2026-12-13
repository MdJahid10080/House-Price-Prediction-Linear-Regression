# House Price Prediction — Linear Regression

An end-to-end machine-learning project that estimates house sale prices from property characteristics. It includes a documented Jupyter notebook and an interactive Streamlit web application.

## Live application

🚀 **Try the app:** [House Price Prediction — Streamlit](https://house-price-prediction-linear-regression-xhjnbmyjcgsfh6r2gwdzf.streamlit.app/)

## Project highlights

- Exploratory data analysis and data cleaning
- Numerical feature handling and One-Hot Encoding for categorical features
- Linear Regression model training
- Evaluation using MAE, MSE, RMSE, and R²
- Saved model and preprocessing artifacts for repeatable predictions
- Interactive property estimator and model-insights dashboard

## Dataset

The project uses `House_Price_Dataset_2500_Rows (1).xlsx` (2,500 rows; 12 columns).

Input features:
- Area
- Bedrooms
- Bathrooms
- Floors
- Garage
- Age
- Location_Score
- Distance_to_City
- School_Rating
- Crime_Rate
- Furnished

Target: `SalePrice`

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

1. Clone the repository.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with the GitHub account that can access this repository.
3. Select **Create app**.
4. Choose repository: `MdJahid10080/House-Price-Prediction-Linear-Regression`.
5. Select branch: `main`.
6. Set the main file path to `app.py`.
7. Select **Deploy**.

Streamlit Cloud installs the packages from `requirements.txt` and uses the dataset and model artifacts committed in the repository.

## Important notes

- The model output is displayed in the same price units as the dataset; no currency is assumed.
- Predictions are estimates, not guaranteed sale prices or professional property valuations.
- Only load pickle files from trusted sources. Pickle files can execute code when loaded.
- If the model is retrained, regenerate and commit all five `.pkl` artifacts together so the app uses a matching model and encoder.

## Author

Md Jahid
