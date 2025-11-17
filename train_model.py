"""
Script to train the battery RUL prediction model
Run this script to generate best_model.pkl and scaler.pkl
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

print("Loading dataset...")
df = pd.read_csv('Battery_dataset.csv')
print(f"Dataset shape: {df.shape}")

# Prepare data
print("\nPreparing data...")
data = df.copy()

# Encode battery_id
le = LabelEncoder()
data['battery_id'] = le.fit_transform(data['battery_id'])

# Split features and target
X = data.drop(columns=['RUL'])
y = data['RUL']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define model and hyperparameter grid
print("\nTraining Random Forest model with GridSearchCV...")
rf = RandomForestRegressor(random_state=42)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

grid_rf = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1,
    verbose=2
)

# Train model
grid_rf.fit(X_train_scaled, y_train)

print(f"\nBest parameters: {grid_rf.best_params_}")

# Evaluate
best_rf = grid_rf.best_estimator_
y_pred = best_rf.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\nModel Performance:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Save model and scaler
print("\nSaving model and scaler...")
joblib.dump(best_rf, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model and scaler saved successfully!")
print("You can now run the Streamlit app with: streamlit run app.py")
