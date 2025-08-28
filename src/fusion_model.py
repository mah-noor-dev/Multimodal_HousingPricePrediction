from tensorflow.keras import layers, Model, Input

def build_fusion_model(cnn_model, tabular_dim):
    image_input = cnn_model.input
    image_features = cnn_model.output

    tabular_input = Input(shape=(tabular_dim,))
    tabular_features = layers.Dense(64, activation="relu")(tabular_input)

    merged = layers.concatenate([image_features, tabular_features])
    x = layers.Dense(128, activation="relu")(merged)
    output = layers.Dense(1, activation="linear")(x)

    model = Model(inputs=[image_input, tabular_input], outputs=output)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model
