import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import load_model
import joblib
from data_loader import load_tabular_data, load_image_data

# Load models
fusion_model = load_model("models/fusion_model.h5")
scaler = joblib.load("models/scaler.pkl")

# Test data
tabular, df = load_tabular_data("data/housing_test.csv", scaler)
images, _ = load_image_data("data/images_test/")

# Predict
y_true = df["Price"]
y_pred = fusion_model.predict([images, tabular])

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}")
