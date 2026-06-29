[ForecastingExperiment_Advance.py](https://github.com/user-attachments/files/29140155/ForecastingExperiment_Advance.py)
[Sales.xlsx](https://github.com/user-attachments/files/29140139/Sales.xlsx)
[Uploading ForecastingExperiment_Advance.py…]()

# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 20:07:50 2026

@author: Camila Saavedra
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


#Load Data
data_excel = pd.read_excel("D:/MASTERS/SEMESTER 2/DISSERTATION/Code/Experiment/sales.xlsx")
products = data_excel["Product"].unique()
results = []

#Build lag features for ML
def build_lag_features(series, n_lags=4):
    X, y = [], []
    for i in range(n_lags, len(series)):
        X.append(series[i - n_lags:i])
        y.append(series[i])
    return np.array(X), np.array(y)

#Main Loop
for product in products:
    print(f"\n{'='*50}")
    print(f"Processing Product: {product}")

    product_data = data_excel[data_excel["Product"] == product]
    data = pd.to_numeric(product_data["Sales"], errors="coerce").dropna().values

    print(f"Total data points: {len(data)}")

    # Train-test split (75% / 25%)
    split = int(len(data) * 0.75)
    train, test = data[:split], data[split:]
    print(f"Train: {len(train)} | Test: {len(test)}")

    if len(train) < 5:
        print("Skipped — insufficient training data.")
        continue

    # TRADITIONAL FORECAST
    es_model = ExponentialSmoothing(train, trend="add", initialization_method="estimated")
    es_fit = es_model.fit(optimized=True)
    forecast_trad = np.round(es_fit.forecast(len(test))).astype(int)
    print(f"Traditional Forecast: {forecast_trad}")

    # MACHINE LEARNING
    N_LAGS = 4
    X_train, y_train = build_lag_features(train, n_lags=N_LAGS)

    if len(X_train) < 5:
        print("Skipped ML — not enough training rows after lagging.")
        mae_ml, rmse_ml = None, None
    else: 
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)

        # Forecast
        history = list(train[-N_LAGS:])  # seed with last known values
        forecast_ml = []
        for _ in range(len(test)):
            pred = rf_model.predict([history[-N_LAGS:]])[0]
            value = round(pred)
            forecast_ml.append(value)
            history.append(value)
        print(f"ML Forecast:          {forecast_ml}")
       
    # ACCURACY
        mae_trad  = round(mean_absolute_error(test, forecast_trad), 2)
        mae_ml    = round(mean_absolute_error(test, forecast_ml), 2)
        rmse_trad = round(root_mean_squared_error(test, forecast_trad), 2)
        rmse_ml   = round(root_mean_squared_error(test, forecast_ml), 2)
        
        def mape(actual, forecast):
            actual, forecast = np.array(actual), np.array(forecast)
            return round(np.mean(np.abs((actual - forecast) / actual)) * 100, 2)

        mape_trad = mape(test, forecast_trad)
        mape_ml   = mape(test, forecast_ml)
        
    print(f"\nMAE  — Traditional: {mae_trad}  |  ML: {mae_ml}")
    print(f"RMSE — Traditional: {rmse_trad}  |  ML: {rmse_ml}")
    print(f"MAPE — Traditional: {mape_trad}%  |  ML: {mape_ml}%")

    results.append({
        "Product":          product,
        "MAE_Traditional":  mae_trad,
        "MAE_ML":           mae_ml,
        "RMSE_Traditional": rmse_trad,
        "RMSE_ML":          rmse_ml,
        "MAPE_Traditional": mape_trad,
        "MAPE_ML":          mape_ml,
    })
    
#Summary
results_df = pd.DataFrame(results)

print("\n=== PER PRODUCT RESULTS ===")
print(results_df.to_string(index=False))

print("\n=== OVERALL AVERAGES ===")
for col in ["MAE_Traditional", "MAE_ML", "RMSE_Traditional", "RMSE_ML"]:
    print(f"Avg {col}: {round(results_df[col].mean(), 2)}")
