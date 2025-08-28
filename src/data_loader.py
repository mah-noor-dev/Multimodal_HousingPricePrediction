import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def load_tabular_data(csv_path, scaler=None):
    df = pd.read_csv(csv_path)
    if scaler:
        return scaler.transform(df.values), df
    return df.values, df

def load_image_data(img_dir, target_size=(128,128)):
    images, filenames = [], []
    for fname in os.listdir(img_dir):
        if fname.endswith((".jpg",".png")):
            img = load_img(os.path.join(img_dir,fname), target_size=target_size)
            img_array = img_to_array(img)/255.0
            images.append(img_array)
            filenames.append(fname)
    return np.array(images), filenames
