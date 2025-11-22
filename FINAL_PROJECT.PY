# full_time_series_attention_forecasting.py
# Single-file implementation: Synthetic data -> Baseline LSTM -> Attention-LSTM -> eval & stats

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
import time
import random
import warnings
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)


### -----------------------------
### 1) Synthetic multivariate timeseries
### -----------------------------
def generate_synthetic_ts(n=5000, seed=SEED):
    np.random.seed(seed)
    t = np.arange(n).astype(float)

    # Trend
    trend = 0.0006 * t

    # daily (24), weekly (168) seasonality
    daily = 0.6 * np.sin(2*np.pi*t/24)
    weekly = 1.0 * np.sin(2*np.pi*t/168)

    # non-linear interaction + regime change + heteroskedastic noise
    interaction = 0.4 * np.sin(2*np.pi*t/24) * np.cos(2*np.pi*t/168)
    regime = 0.5 * (np.tanh((t - n/2)/ (n/10)))
    noise = (0.3 + 0.2 * np.sin(2*np.pi*t/168)) * np.random.randn(n)

    main = 10.0 + trend + daily + weekly + interaction + regime + noise

    # Covariates (correlated + lagged versions)
    aux1 = 0.25 * main + 0.1 * np.random.randn(n)
    aux2 = 0.1 * np.roll(main, 3) + 0.1 * np.random.randn(n)

    df = pd.DataFrame({"main": main, "aux1": aux1, "aux2": aux2})
    return df

df = generate_synthetic_ts(n=5000)
print("Generated data shape:", df.shape)
print(df.head())


### -----------------------------
### 2) Preprocessing: scaling + windowing
### -----------------------------
def create_windows(data_array, window=48, horizon=1):
    # data_array: (T, features)
    X, y = [], []
    T = len(data_array)
    for i in range(T - window - horizon + 1):
        X.append(data_array[i:i+window])
        y.append(data_array[i+window:i+window+horizon, 0])  # predict main series
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if y.shape[-1] == 1:
        y = y.reshape((y.shape[0], 1))
    return X, y

# scaling
scaler = StandardScaler()
scaled = scaler.fit_transform(df.values)  # shape (T, 3)

# hyperparams for window/horizon
WINDOW = 48     # past 48 steps
HORIZON = 1     # predict 1-step ahead

X, y = create_windows(scaled, window=WINDOW, horizon=HORIZON)
print("X shape:", X.shape, "y shape:", y.shape)

# Train/Val/Test split (70/15/15)
n_samples = X.shape[0]
i_train_end = int(0.7 * n_samples)
i_val_end = int(0.85 * n_samples)

train_X, val_X, test_X = X[:i_train_end], X[i_train_end:i_val_end], X[i_val_end:]
train_y, val_y, test_y = y[:i_train_end], y[i_train_end:i_val_end], y[i_val_end:]

print("Splits:", train_X.shape, val_X.shape, test_X.shape)


### -----------------------------
### 3) Baseline LSTM model
### -----------------------------
def build_baseline_lstm(window, features, horizon, hidden=64, lr=1e-3):
    inp = layers.Input(shape=(window, features))
    x = layers.LSTM(hidden, return_sequences=False)(inp)
    out = layers.Dense(horizon)(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="mse")
    return model

baseline = build_baseline_lstm(WINDOW, X.shape[-1], HORIZON, hidden=64, lr=1e-3)
baseline.summary()

es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
t0 = time.time()
history_baseline = baseline.fit(
    train_X, train_y,
    validation_data=(val_X, val_y),
    epochs=50,
    batch_size=32,
    callbacks=[es],
    verbose=1
)
print("Baseline training time (s):", time.time() - t0)
baseline_preds = baseline.predict(test_X)


### -----------------------------
### 4) Attention layer (Luong-style) and Attention-LSTM model
### -----------------------------
class LuongAttention(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        # input_shape: (batch, timesteps, hidden)
        hidden_size = input_shape[-1]
        # weight matrix for score
        self.W = self.add_weight(shape=(hidden_size, hidden_size),
                                 initializer="glorot_uniform", trainable=True, name="W_att")
        # final projection vector
        self.v = self.add_weight(shape=(hidden_size, 1),
                                 initializer="glorot_uniform", trainable=True, name="v_att")

    def call(self, H, mask=None):
        # H: (batch, timesteps, hidden)
        # score_t = v^T tanh(H_t W)
        # compute intermediate = tanh(H W) -> (batch, timesteps, hidden)
        intermediate = tf.tanh(tf.tensordot(H, self.W, axes=[[2], [0]]))
        # scores shape: (batch, timesteps, 1)
        scores = tf.tensordot(intermediate, self.v, axes=[[2], [0]])
        # attention weights
        weights = tf.nn.softmax(scores, axis=1)  # across timesteps
        # context: weighted sum of H
        context = tf.reduce_sum(weights * H, axis=1)  # (batch, hidden)
        # return context and weights
        return context, tf.squeeze(weights, axis=-1)  # weights -> (batch, timesteps)

def build_attention_lstm(window, features, horizon, lstm_units=64, lr=1e-3):
    inp = layers.Input(shape=(window, features), name="input")
    H = layers.LSTM(lstm_units, return_sequences=True, name="lstm_seq")(inp)
    context, att_weights = LuongAttention(name="luong_att")(H)  # context shape (batch, hidden)
    out = layers.Dense(horizon, name="out_dense")(context)
    # model trains to predict only 'out'
    model = models.Model(inputs=inp, outputs=out, name="att_model")
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="mse")
    # separate model to fetch attention weights for inference
    att_model_for_weights = models.Model(inputs=inp, outputs=att_weights, name="att_weights_model")
    return model, att_model_for_weights

att_model, att_weights_model = build_attention_lstm(WINDOW, X.shape[-1], HORIZON, lstm_units=64, lr=1e-3)
att_model.summary()

t0 = time.time()
history_att = att_model.fit(
    train_X, train_y,
    validation_data=(val_X, val_y),
    epochs=50,
    batch_size=32,
    callbacks=[es],
    verbose=1
)
print("Attention-model training time (s):", time.time() - t0)
att_preds = att_model.predict(test_X)
att_weights_all = att_weights_model.predict(test_X)  # shape (n_test, timesteps)


### -----------------------------
### 5) Evaluation utils & metrics
### -----------------------------
def evaluate(true, pred):
    # true/pred shape (N, horizon) ; horizon=1 typical
    true_flat = true.flatten()
    pred_flat = pred.flatten()
    mae = mean_absolute_error(true_flat, pred_flat)
    rmse = np.sqrt(mean_squared_error(true_flat, pred_flat))
    # avoid division by zero in MAPE: add small epsilon
    eps = 1e-8
    mape = np.mean(np.abs((true_flat - pred_flat) / (np.abs(true_flat) + eps))) * 100
    # directional accuracy: compare sign of increments
    if len(true_flat) > 1:
        da = np.mean((np.sign(true_flat[1:] - true_flat[:-1]) == np.sign(pred_flat[1:] - pred_flat[:-1])).astype(float))
    else:
        da = np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "DirectionalAccuracy": da}

base_metrics = evaluate(test_y, baseline_preds)
att_metrics = evaluate(test_y, att_preds)

print("\n=== Evaluation Metrics ===")
print("Baseline:", base_metrics)
print("Attention:", att_metrics)

# statistical test (paired t-test) on absolute errors
base_errs = np.abs(test_y.flatten() - baseline_preds.flatten())
att_errs = np.abs(test_y.flatten() - att_preds.flatten())
t_stat, p_val = ttest_rel(base_errs, att_errs)
print("\nPaired t-test results on absolute errors:")
print("t-statistic = {:.4f}, p-value = {:.6f}".format(t_stat, p_val))


### -----------------------------
### 6) Show sample attention weights & interpretation
### -----------------------------
def summarize_attention(weights_array, example_idx=0, top_k=5):
    # weights_array: (n_examples, timesteps)
    w = weights_array[example_idx]
    top_idx = np.argsort(w)[-top_k:][::-1].tolist()
    return {"example_index": int(example_idx), "top_k_timesteps (relative to window start)": top_idx, "top_k_weights": [float(w[i]) for i in top_idx], "all_weights": [float(x) for x in w.tolist()]}

EXAMPLE_IDX = min(100, att_weights_all.shape[0]-1)
att_summary = summarize_attention(att_weights_all, example_idx=EXAMPLE_IDX, top_k=5)
print("\nAttention summary for test example index", EXAMPLE_IDX)
print(att_summary)


### -----------------------------
### 7) Optional: Visualizations (attention + sample prediction)
### -----------------------------
def plot_attention_for_example(example_idx=EXAMPLE_IDX):
    fig, axs = plt.subplots(2, 1, figsize=(10,6), constrained_layout=True)
    # de-scale the inputs for plotting the main series
    # For plotting, reconstruct absolute values for the main series of the window
    window_scaled = test_X[example_idx][:, 0:1]  # (window, 1)
    # invert scaling for main only: need to know scaler mean/scale for that feature
    main_mean = scaler.mean_[0]
    main_scale = scaler.scale_[0]
    window_main = window_scaled.flatten() * main_scale + main_mean
    axs[0].plot(window_main, marker='o')
    axs[0].set_title(f"Input window (main series) for test example {example_idx} (most recent on right)")
    axs[0].set_xlabel("timesteps (older -> newer)")

    weights = att_weights_all[example_idx]
    axs[1].bar(np.arange(len(weights)), weights)
    axs[1].set_title("Attention weights over window timesteps (index 0 = oldest in window)")
    axs[1].set_xlabel("timestep index in window")
    plt.show()

# show one plot
try:
    plot_attention_for_example(EXAMPLE_IDX)
except Exception as e:
    print("Plotting failed (maybe headless environment). Error:", e)


### -----------------------------
### 8) Hyperparameter tuning scaffold
###    - Try Optuna if available; fallback to randomized search
### -----------------------------
def hp_search_with_fallback(train_X, train_y, val_X, val_y, mode="optuna", n_trials=20):
    results = []
    try:
        if mode == "optuna":
            import optuna
            def objective(trial):
                lr = trial.suggest_loguniform("lr", 1e-4, 1e-2)
                lstm_units = trial.suggest_categorical("lstm_units", [32, 64, 96, 128])
                batch = trial.suggest_categorical("batch", [16, 32, 64])
                model, _ = build_attention_lstm(WINDOW, X.shape[-1], HORIZON, lstm_units=lstm_units, lr=lr)
                es_local = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=0)
                history = model.fit(train_X, train_y, validation_data=(val_X, val_y), epochs=20, batch_size=batch, callbacks=[es_local], verbose=0)
                val_loss = min(history.history["val_loss"])
                return val_loss
            study = optuna.create_study(direction="minimize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            print("Optuna best params:", study.best_params)
            return study.best_params
        else:
            raise ImportError("Run randomized fallback")
    except Exception as e:
        print("Optuna not available or failed, falling back to randomized search. Reason:", str(e))
        # randomized search fallback
        candidate_space = []
        for _ in range(n_trials):
            candidate_space.append({
                "lr": 10**np.random.uniform(-4, -2),
                "lstm_units": random.choice([32, 64, 96, 128]),
                "batch": random.choice([16, 32, 64])
            })
        best = None
        best_loss = np.inf
        for idx, cand in enumerate(candidate_space):
            print(f"Randsearch trial {idx+1}/{len(candidate_space)}: {cand}")
            model, _ = build_attention_lstm(WINDOW, X.shape[-1], HORIZON, lstm_units=cand["lstm_units"], lr=cand["lr"])
            es_local = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=0)
            history = model.fit(train_X, train_y, validation_data=(val_X, val_y), epochs=20, batch_size=cand["batch"], callbacks=[es_local], verbose=0)
            val_loss = min(history.history["val_loss"])
            print(" -> val_loss:", val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best = cand
        print("Best randomized candidate:", best, "val_loss:", best_loss)
        return best

# Example: run a very small search (turn off if you don't want extra training time)
# best_hps = hp_search_with_fallback(train_X, train_y, val_X, val_y, mode="optuna", n_trials=8)
# print("Best hyperparams (example):", best_hps)


### -----------------------------
### 9) Final summary printout (text outputs you can copy)
### -----------------------------
def print_final_report():
    print("\n--- FINAL REPORT SUMMARY ---")
    print("Dataset: synthetic multivariate (main + 2 aux), length=", len(df))
    print("Window:", WINDOW, "Horizon:", HORIZON)
    print("\nBaseline LSTM metrics:")
    for k, v in base_metrics.items():
        print(f"  {k}: {v:.6f}")
    print("\nAttention-LSTM metrics:")
    for k, v in att_metrics.items():
        print(f"  {k}: {v:.6f}")
    print("\nPaired t-test on abs errors: p-value = {:.6f}".format(p_val))
    print("\nExample attention summary (JSON-like):")
    print(att_summary)
    print("\nYou can inspect att_weights_all (shape {}) for per-example per-timestep weights.".format(att_weights_all.shape))

print_final_report()


# If running as script, optionally save models/weights
if __name__ == "__main__":
    # Save small artifacts (optional)
    baseline.save("baseline_lstm_model.h5")
    att_model.save("attention_lstm_model.h5")
    print("\nSaved models: baseline_lstm_model.h5, attention_lstm_model.h5")
