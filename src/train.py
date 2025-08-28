import joblib
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from cnn_model import build_cnn_model
from fusion_model import build_fusion_model
from data_loader import load_tabular_data, load_image_data

# Load data (replace with actual paths)
tabular, df = load_tabular_data("data/housing.csv")
images, _ = load_image_data("data/images/")

# Scale tabular data
scaler = StandardScaler()
tabular_scaled = scaler.fit_transform(tabular)
joblib.dump(scaler, "models/scaler.pkl")

# Build models
cnn_model = build_cnn_model()
fusion_model = build_fusion_model(cnn_model, tabular.shape[1])

# Train
es = EarlyStopping(patience=5, restore_best_weights=True)
fusion_model.fit([images, tabular_scaled], df["Price"], 
                 validation_split=0.2, epochs=20, batch_size=32, callbacks=[es])

fusion_model.save("models/fusion_model.h5")
