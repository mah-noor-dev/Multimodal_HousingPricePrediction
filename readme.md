 🏠 House Price Prediction with Multi-Modal Fusion (Task 3)

This project demonstrates a **multi-modal machine learning pipeline** for predicting house prices by combining:

- **Tabular features** (numerical/categorical data)
- **Visual features** extracted from house images (using CNN)

The project is structured into Jupyter notebooks, each handling a different stage of the pipeline.

---

## 📂 Project Structure

Task3/
│── data/ # Dataset & extracted features
│ ├── housing.csv
│ ├── image_features.pkl
│
│── models/ # Saved models & scalers
│ ├── fusion_model.pkl
│ ├── scaler.pkl
│
│── notebooks/ # Core Jupyter notebooks
│ ├── preprocessing.ipynb
│ ├── cnn_features.ipynb
│ ├── fusion_model.ipynb
│ ├── evaluation.ipynb
│
│── reports/ # (Optional) Generated plots / results
│── README.md # Project documentation

yaml
Copy code

---

## ⚙️ Requirements

Install dependencies:

```bash
pip install -r requirements.txt
Or manually:

bash
Copy code
pip install pandas numpy scikit-learn torch torchvision joblib matplotlib
🚀 Workflow
Preprocessing (preprocessing.ipynb)

Load raw tabular dataset (housing.csv)

Handle missing values

Scale numerical features

Encode categorical features

CNN Feature Extraction (cnn_features.ipynb)

Use ResNet18 pretrained model

Extract embeddings for house images

Save features (image_features.pkl)

Fusion Model Training (fusion_model.ipynb)

Combine tabular + CNN features

Train a regression model (MLP / Random Forest / etc.)

Save trained model (fusion_model.pkl) and scaler

Evaluation (evaluation.ipynb)

Load trained model and test set

Evaluate predictions using MAE & RMSE