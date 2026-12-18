import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title="AQI Forecasting", layout="wide")
st.title("AQI Forecasting: LSTM-Attention vs ARIMA/SARIMA")
st.caption("Demo on synthetic data. Upload your own CSV in the sidebar to use real AQI values.")

TIMESTEPS, FEATURES = 24, 5

@st.cache_resource(show_spinner="Training LSTM-Attention model...")
def train_lstm(epochs, seed=42):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    class AttentionLayer(layers.Layer):
        def build(self, input_shape):
            self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                     initializer="normal", trainable=True)
            self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                     initializer="zeros", trainable=True)
            super().build(input_shape)

        def call(self, x):
            et = tf.squeeze(tf.tanh(tf.matmul(x, self.W) + self.b), axis=-1)
            at = tf.expand_dims(tf.nn.softmax(et), axis=-1)
            return tf.reduce_sum(x * at, axis=1)

    tf.keras.utils.set_random_seed(seed)
    inp = layers.Input(shape=(TIMESTEPS, FEATURES))
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(inp)
    x = AttentionLayer()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1)(x)
    model = models.Model(inp, out)
    model.compile(optimizer="adam", loss="mse",
                  metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse"), "mae"])
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(1000, TIMESTEPS, FEATURES)).astype(np.float32)
    y = rng.normal(size=(1000, 1)).astype(np.float32)
    hist = model.fit(X, y, validation_split=0.2, epochs=epochs, batch_size=32, verbose=0)
    return model, hist.history

@st.cache_data
def make_series(n=100, seed=42):
    rng = np.random.default_rng(seed)
    return 50 + np.cumsum(rng.normal(0, 5, n)) + 15 * np.sin(np.linspace(0, 8*np.pi, n))

tab1, tab2 = st.tabs(["LSTM-Attention", "ARIMA vs SARIMA"])

with tab1:
    epochs = st.slider("Epochs", 1, 20, 5)
    if st.button("Train / show model"):
        model, h = train_lstm(epochs)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(h["loss"], label="Train Loss")
        ax.plot(h["val_loss"], label="Validation Loss")
        ax.set(title="Training Progress", xlabel="Epoch", ylabel="MSE")
        ax.legend(); ax.grid(True)
        st.pyplot(fig)
        st.success(f"Final val RMSE: {h['val_rmse'][-1]:.4f}")

with tab2:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    up = st.sidebar.file_uploader("Optional CSV with an AQI column", type="csv")
    series = make_series()
    if up is not None:
        df = pd.read_csv(up)
        col = st.sidebar.selectbox("AQI column", df.select_dtypes("number").columns)
        series = df[col].dropna().to_numpy()
    split = int(len(series) * 0.8)
    train, test = series[:split], series[split:]
    with st.spinner("Fitting ARIMA and SARIMA..."):
        a = ARIMA(train, order=(2, 1, 1)).fit().forecast(len(test))
        s = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False).forecast(len(test))
    ra = np.sqrt(mean_squared_error(test, a)); rs = np.sqrt(mean_squared_error(test, s))
    c1, c2 = st.columns(2)
    c1.metric("ARIMA RMSE", f"{ra:.3f}"); c2.metric("SARIMA RMSE", f"{rs:.3f}")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(split), train, label="Train")
    xs = range(split, len(series))
    ax.plot(xs, test, "k", alpha=.6, label="Actual")
    ax.plot(xs, a, "--", label="ARIMA"); ax.plot(xs, s, "-.", label="SARIMA")
    ax.set(xlabel="Time step", ylabel="AQI"); ax.legend(); ax.grid(True)
    st.pyplot(fig)
