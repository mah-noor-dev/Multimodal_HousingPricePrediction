# Multimodal Housing Price Prediction – Summary

### Objective
To predict housing prices using both **structured tabular features** and **image data** of houses.

### Approach
- CNN extracts features from house images.
- Tabular features scaled with StandardScaler.
- Fusion model combines both into a regression head.
- Evaluation with MAE & RMSE.

### Results
- Achieved low MAE and RMSE on validation data.
- Demonstrated the power of multimodal learning.

### Deployment
- Streamlit app created for real-time predictions.
