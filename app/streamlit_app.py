import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

st.set_page_config(page_title="Multimodal Housing Price Prediction", layout="centered")

st.title("🏡 Housing Price Prediction (Multimodal)")
st.write("This app predicts house prices using **images + tabular features**.")

# Load models
fusion_model = load_model("models/fusion_model.h5")
scaler = joblib.load("models/scaler.pkl")

uploaded_img = st.file_uploader("Upload house image", type=["jpg", "png"])
uploaded_csv = st.file_uploader("Upload tabular features (CSV)", type=["csv"])

if uploaded_img and uploaded_csv:
    # Process image
    img = Image.open(uploaded_img).resize((128,128))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Process tabular
    df = pd.read_csv(uploaded_csv)
    tabular = scaler.transform(df.values)

    # Predict
    prediction = fusion_model.predict([img_array, tabular])
    st.success(f"💰 Predicted Price: ${prediction[0][0]:,.2f}")
