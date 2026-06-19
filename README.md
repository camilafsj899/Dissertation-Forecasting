[ForecastingExperiment_Advance.py](https://github.com/user-attachments/files/29138783/ForecastingExperiment_Advance.py)
[Sales.xlsx](https://github.com/user-attachments/files/29138778/Sales.xlsx)
# Dissertation-Forecasting# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 20:07:50 2026

@author: Camila Saavedra
"""

import pandas as pd
import numpy as np


#Load Excel file
data_excel = pd.read_excel("D:/MASTERS/SEMESTER 2/DISSERTATION/Code/Experiment/sales.xlsx")

# Select products
products = data_excel["Product"]. unique()
results = []

#Loop over products

for product in products:

    print(f"\nProcessing Product: {product}")

    product_data = data_excel[data_excel["Product"] == product]
    data = pd.to_numeric(product_data["Sales"], errors='coerce')
    data = data.dropna().values

    print("Total data points:", len(data))

    # Extract sales column
    data = product_data["Sales"].values

    # Train-test split (75% / 25%)
    split = int(len(data)*0.75)
    train = data[:split]
    test = data[split:]

    #print("Split index:", split)
    #print("Total data points:", len(data))
    #print("Train size:", len(train))
    #print("Test size:", len(test))
    #print(product_data)
    #print("Number of rows:", len(product_data))
    #print(data_excel["Product"].unique())

    #Check Data size
    if len(train) < 5:
        print(f"Product {product} skipped - insufficient data") 
        continue

    # TRADITIONAL FORECAST
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(train, trend="add")
    fit = model.fit()
    forecast_trad = np.round(fit.forecast(len(test)))

    print(f"Product {product} - Traditional Forecast:", forecast_trad)

    # MACHINE LEARNING
    from sklearn.ensemble import RandomForestRegressor

    X = []
    y = []

    for i in range(len(train)-2):
        X.append([train[i], train[i+1]])
        y.append(train[i+2])

    X = np.array(X)
    y = np.array(y)

    model_ml = RandomForestRegressor(n_estimators=100, random_state=42)
    model_ml.fit(X, y)

    # Forecast
    last_values = [train[-2], train[-1]]
    forecast_ml = []

    for _ in range(len(test)):
        pred = model_ml.predict([last_values])
        value = float(pred[0])
        forecast_ml.append(round(value))
        last_values = [last_values[1], value]

    print(f"Product {product} - ML Forecast:", forecast_ml)

    # ACCURACY
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mae_trad = round(mean_absolute_error(test, forecast_trad), 2)
    mae_ml = round(mean_absolute_error(test, forecast_ml), 2)

    rmse_trad = round(np.sqrt(mean_squared_error(test, forecast_trad)), 2)
    rmse_ml = round(np.sqrt(mean_squared_error(test, forecast_ml)), 2)

    print("MAE Traditional:", mae_trad)
    print("MAE ML:", mae_ml)

    print("RMSE Traditional:", rmse_trad)
    print("RMSE ML:", rmse_ml)
    
    #Store results
    results.append({
        "Product": product,
        "MAE_Traditional": mae_trad,
        "MAE_ML": mae_ml,
        "RMSE_Traditional": rmse_trad,
        "RMSE_ML": rmse_ml
    })

#Final results

results_df = pd.DataFrame(results)

print("\n=== PER PRODUCT RESULTS ===")
print(results_df)

print("\n=== OVERALL RESULTS ===")

print("Average MAE Traditional:", round(results_df["MAE_Traditional"].mean(), 2))
print("Average MAE ML:", round(results_df["MAE_ML"].mean(), 2))

print("Average RMSE Traditional:", round(results_df["RMSE_Traditional"].mean(), 2))
print("Average RMSE ML:", round(results_df["RMSE_ML"].mean(), 2))
