

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------
# PROJECT PATHS
# -----------------------------------

base_dir = os.path.dirname(os.path.dirname(__file__))

data_path = os.path.join(
    base_dir, "data", "synthetic_campaigns.csv"
)

model_dir = os.path.join(base_dir, "models")
report_dir = os.path.join(base_dir, "reports")

os.makedirs(model_dir, exist_ok=True)
os.makedirs(report_dir, exist_ok=True)

model_path = os.path.join(
    model_dir, "conversion_prediction_model.pkl"
)

# -----------------------------------
# LOAD DATASET
# -----------------------------------

df = pd.read_csv(data_path)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

print("\nDataset Loaded Successfully!")
print("Total Records:", len(df))

# -----------------------------------
# FEATURES AND TARGET
# -----------------------------------

features = [
    "impressions",
    "clicks",
    "spend",
    "ctr",
    "cpc",
    "cpm"
]

X = df[features].fillna(0)
y = df["conversions"].fillna(0)

# -----------------------------------
# CHRONOLOGICAL TRAIN TEST SPLIT
# -----------------------------------

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\n===== DATA SPLIT =====")

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("Training Date Range:",
      df["date"].iloc[0].date(),
      "to",
      df["date"].iloc[split_index - 1].date())

print("Testing Date Range:",
      df["date"].iloc[split_index].date(),
      "to",
      df["date"].iloc[-1].date())

# -----------------------------------
# CREATE RANDOM FOREST MODEL
# -----------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# -----------------------------------
# TRAIN MODEL
# -----------------------------------

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# -----------------------------------
# PREDICTION
# -----------------------------------

predictions = model.predict(X_test)

predictions = np.maximum(predictions, 0)

# -----------------------------------
# MODEL EVALUATION
# -----------------------------------

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("\n===== MODEL PERFORMANCE =====")

print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# -----------------------------------
# SAVE EVALUATION REPORT
# -----------------------------------

evaluation = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Value": [mae, mse, rmse, r2]
})

evaluation_path = os.path.join(
    report_dir, "model_evaluation.csv"
)

evaluation.to_csv(evaluation_path, index=False)

# -----------------------------------
# ACTUAL VS PREDICTED COMPARISON
# -----------------------------------

comparison = df.iloc[split_index:][
    ["date", "campaign_id", "campaign_name"]
].copy()

comparison["Actual Conversions"] = y_test.values

comparison["Predicted Conversions"] = predictions.round(2)

comparison["Prediction Error"] = (
    comparison["Actual Conversions"]
    - comparison["Predicted Conversions"]
)

comparison["Absolute Error"] = (
    comparison["Prediction Error"].abs()
)

comparison_path = os.path.join(
    report_dir, "prediction_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

print("\n===== ACTUAL VS PREDICTED =====")

print(comparison.head(10).to_string(index=False))

# -----------------------------------
# FEATURE IMPORTANCE
# -----------------------------------

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

importance_path = os.path.join(
    report_dir, "feature_importance.csv"
)

feature_importance.to_csv(
    importance_path,
    index=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(feature_importance.to_string(index=False))

# -----------------------------------
# SAVE TRAINED MODEL
# -----------------------------------

joblib.dump(model, model_path)

print("\nModel trained and saved successfully!")

print("Model Path:", model_path)
print("Evaluation Report:", evaluation_path)
print("Prediction Report:", comparison_path)
print("Feature Importance:", importance_path)
