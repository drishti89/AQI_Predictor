import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

# Load data
df = pd.read_csv('data/city_day.csv')

# Preprocessing: Selection of major pollutants
cols = ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3', 'AQI']
df = df[cols]

# Remove missing targets and impute features
df = df.dropna(subset=['AQI'])
df = df.fillna(df.median())

X = df.drop('AQI', axis=1)
y = df['AQI']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
print("Training model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model
if not os.path.exists('models'):
    os.makedirs('models')
joblib.dump(model, 'models/aqi_model.pkl')
print("Model saved to models/aqi_model.pkl")