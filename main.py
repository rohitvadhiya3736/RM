import asyncio
import json
import ssl
import certifi
import warnings
import threading
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import websockets
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

warnings.filterwarnings("ignore")


# CONFIG
SYMBOL = "btcusdt"
STREAM = f"{SYMBOL}@trade"
WS_URL = f"wss://stream.binance.com:9443/ws/{STREAM}"

#data Storage
WINDOW = 20
INITIAL_ROWS_FOR_TRAINING = 800
MAX_TOTAL_ROWS = 2000
FUTURE_STEPS = 5 

RAW_CSV = "all_live_data.csv"
MODEL_RESULTS_CSV = "all_model_results.csv"
LIVE_SIGNAL_CSV = "all_live_signals.csv"

feature_cols = [
    "return_1",
    "ma_5",
    "ma_10",
    "ema_5",
    "ema_10",
    "volatility_5",
    "volume_ma_5",
    "close_ma5_gap",
    "close_ema5_gap"
]

# GLOBAL STORAGE
prices = deque(maxlen=WINDOW)
volumes = deque(maxlen=WINDOW)

raw_rows = []
signal_rows = []

model = None
scaler = None
best_model_name = None
training_done = False

position = 0
entry_price = None
total_profit = 0.0

streaming_finished = False

# FEATURE ENGINEERING

def compute_features():
    if len(prices) < WINDOW:
        return None

    price_list = list(prices)
    volume_list = list(volumes)

    current_price = price_list[-1]
    prev_price = price_list[-2]

    return_1 = (current_price - prev_price) / (prev_price + 1e-10)
    ma_5 = sum(price_list[-5:]) / 5
    ma_10 = sum(price_list[-10:]) / 10
    ema_5 = pd.Series(price_list).ewm(span=5, adjust=False).mean().iloc[-1]
    ema_10 = pd.Series(price_list).ewm(span=10, adjust=False).mean().iloc[-1]
    volatility_5 = pd.Series(price_list).pct_change().rolling(5).std().iloc[-1]
    volume_ma_5 = sum(volume_list[-5:]) / 5
    close_ma5_gap = (current_price - ma_5) / (ma_5 + 1e-10)
    close_ema5_gap = (current_price - ema_5) / (ema_5 + 1e-10)

    return {
        "return_1": return_1,
        "ma_5": ma_5,
        "ma_10": ma_10,
        "ema_5": ema_5,
        "ema_10": ema_10,
        "volatility_5": 0.0 if pd.isna(volatility_5) else volatility_5,
        "volume_ma_5": volume_ma_5,
        "close_ma5_gap": close_ma5_gap,
        "close_ema5_gap": close_ema5_gap
    }

# TRAIN MODELS
def train_models_from_live_data():
    global model, scaler, best_model_name, training_done

    df = pd.DataFrame(raw_rows)

    if len(df) < INITIAL_ROWS_FOR_TRAINING:
        return False

    df = df.copy()

    # remove flat repeated prices
    df = df[df["price"].diff() != 0]

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)

    if len(df) < 200:
        return False

    # target: future movement after a few ticks
    df["future_price"] = df["price"].shift(-FUTURE_STEPS)
    df["target"] = (df["future_price"] > df["price"]).astype(int)
    df = df.dropna(subset=["future_price"]).reset_index(drop=True)

    X = df[feature_cols].copy()
    y = df["target"].copy()

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna()
    y = y.loc[X.index]

    if len(X) < 200:
        return False

    split_index = int(len(X) * 0.7)
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    scaler_local = StandardScaler()
    X_train_scaled = scaler_local.fit_transform(X_train)
    X_test_scaled = scaler_local.transform(X_test)

    models = {
        "SVM": SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "DLNN": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=1000,
            random_state=42,
            early_stopping=True
        )
    }

    results = []
    trained_models = {}

    print("\n========== TRAINING MODELS ==========")
    print("Rows used for training:", len(df))
    print("\nTarget distribution:")
    print(df["target"].value_counts())
    print(df["target"].value_counts(normalize=True))

    for name, mdl in models.items():
        if name == "Random Forest":
            mdl.fit(X_train, y_train)
            y_pred = mdl.predict(X_test)
        else:
            mdl.fit(X_train_scaled, y_train)
            y_pred = mdl.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print(f"\n{name}")
        print("Accuracy :", round(acc, 4))
        print("Precision:", round(prec, 4))
        print("Recall   :", round(rec, 4))
        print("F1 Score :", round(f1, 4))

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1
        })

        trained_models[name] = mdl

    results_df = pd.DataFrame(results)
    results_df.to_csv(MODEL_RESULTS_CSV, index=False)

    best_row = results_df.sort_values(by=["F1_Score", "Accuracy"], ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    model = trained_models[best_model_name]
    scaler = scaler_local
    training_done = True

    joblib.dump(model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(feature_cols, "feature_cols.pkl")

    print("\n========== FINAL COMPARISON ==========")
    print(results_df)
    print(f"\nBest model selected: {best_model_name}")
    print("Training complete.\n")

    return True

# LIVE ML SIGNAL
def predict_signal(features):
    global model, scaler, best_model_name

    X_live = pd.DataFrame([features])[feature_cols]
    X_live = X_live.replace([np.inf, -np.inf], np.nan).fillna(0)

    if best_model_name == "Random Forest":
        pred = model.predict(X_live)[0]
        prob_up = model.predict_proba(X_live)[0][1]
    else:
        X_scaled = scaler.transform(X_live)
        pred = model.predict(X_scaled)[0]
        prob_up = model.predict_proba(X_scaled)[0][1]

    signal = "BUY" if pred == 1 else "SELL"
    return signal, float(prob_up)

# PAPER TRADING
def update_trade(signal, price):
    global position, entry_price, total_profit

    realized_profit = 0.0
    action = "WAIT"

    if signal == "BUY" and position == 0:
        position = 1
        entry_price = price
        action = "OPEN_LONG"

    elif signal == "SELL" and position == 1:
        realized_profit = price - entry_price
        total_profit += realized_profit
        position = 0
        entry_price = None
        action = "CLOSE_LONG"

    unrealized_profit = 0.0
    if position == 1 and entry_price is not None:
        unrealized_profit = price - entry_price

    return action, realized_profit, unrealized_profit


# VISUALIZATION
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

def animate(frame):
    try:
        if len(signal_rows) == 0:
            axes[0].clear()
            axes[1].clear()
            axes[2].clear()

            axes[0].set_title("Waiting for training and live signals...")
            axes[1].set_title("Probability of Up Move")
            axes[2].set_title("Paper Trading Profit")
            plt.tight_layout()
            return

        df = pd.DataFrame(signal_rows)
        if df.empty:
            return

        df["trade_time"] = pd.to_datetime(df["trade_time"], errors="coerce")
        df = df.dropna(subset=["trade_time"])

        axes[0].clear()
        axes[1].clear()
        axes[2].clear()

        # Price + signals
        axes[0].plot(df["trade_time"], df["price"], label="Price")
        buy_df = df[df["signal"] == "BUY"]
        sell_df = df[df["signal"] == "SELL"]

        axes[0].scatter(buy_df["trade_time"], buy_df["price"], marker="^", label="BUY")
        axes[0].scatter(sell_df["trade_time"], sell_df["price"], marker="v", label="SELL")
        axes[0].set_title("Live Price with BUY/SELL Signal")
        axes[0].legend()

        # Probability
        axes[1].plot(df["trade_time"], df["prob_up"], label="Prob Up")
        axes[1].set_title("Probability of Up Move")
        axes[1].legend()

        # Profit
        axes[2].plot(df["trade_time"], df["total_profit"], label="Total Profit")
        axes[2].set_title("Paper Trading Profit")
        axes[2].legend()

        plt.tight_layout()

    except Exception as e:
        print("Visualization error:", e)


# SAVE FILES
def save_files():
    if len(raw_rows) > 0:
        pd.DataFrame(raw_rows).to_csv(RAW_CSV, index=False)
    if len(signal_rows) > 0:
        pd.DataFrame(signal_rows).to_csv(LIVE_SIGNAL_CSV, index=False)


# LIVE STREAM

async def stream_data():
    global training_done, streaming_finished

    print(f"Connecting to {SYMBOL.upper()} live stream...")
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    while True:
        try:
            async with websockets.connect(
                WS_URL,
                ssl=ssl_context,
                ping_interval=20,
                ping_timeout=None,
                close_timeout=5,
                max_queue=1024
            ) as ws:
                print("Connected.")

                while True:
                    message = await ws.recv()
                    data = json.loads(message)

                    trade_price = float(data["p"])
                    trade_qty = float(data["q"])
                    trade_time = datetime.fromtimestamp(
                        data["T"] / 1000
                    ).strftime("%Y-%m-%d %H:%M:%S.%f")

                    prices.append(trade_price)
                    volumes.append(trade_qty)

                    features = compute_features()
                    if features is None:
                        print(f"Collecting initial ticks... {len(prices)}/{WINDOW}")
                        continue

                    raw_row = {
                        "trade_time": trade_time,
                        "price": trade_price,
                        "qty": trade_qty,
                        **features
                    }
                    raw_rows.append(raw_row)

                    if len(raw_rows) % 50 == 0:
                        pd.DataFrame(raw_rows).to_csv(RAW_CSV, index=False)

                    if (not training_done) and len(raw_rows) >= INITIAL_ROWS_FOR_TRAINING:
                        print(f"\nCollected {len(raw_rows)} rows. Starting training...")
                        train_models_from_live_data()

                    if training_done:
                        signal, prob_up = predict_signal(features)
                        action, realized_profit, unrealized_profit = update_trade(signal, trade_price)

                        signal_row = {
                            "trade_time": trade_time,
                            "price": trade_price,
                            "qty": trade_qty,
                            "signal": signal,
                            "prob_up": prob_up,
                            "action": action,
                            "position": position,
                            "entry_price": 0.0 if entry_price is None else entry_price,
                            "realized_profit": realized_profit,
                            "unrealized_profit": unrealized_profit,
                            "total_profit": total_profit
                        }
                        signal_rows.append(signal_row)

                        if len(signal_rows) % 20 == 0:
                            pd.DataFrame(signal_rows).to_csv(LIVE_SIGNAL_CSV, index=False)

                        print(
                            f"Time: {trade_time} | "
                            f"Price: {trade_price:.2f} | "
                            f"Signal: {signal} | "
                            f"ProbUp: {prob_up:.3f} | "
                            f"Action: {action} | "
                            f"PnL: {total_profit:.2f}"
                        )
                    else:
                        print(f"Collecting training data... rows={len(raw_rows)}")

                    if len(raw_rows) >= MAX_TOTAL_ROWS:
                        save_files()
                        print("\nFinished. Data saved.")
                        streaming_finished = True
                        return

        except websockets.exceptions.ConnectionClosedError as e:
            print(f"Connection lost: {e}. Reconnecting in 3 seconds...")
            save_files()
            await asyncio.sleep(3)

        except Exception as e:
            print(f"Unexpected stream error: {e}. Reconnecting in 3 seconds...")
            save_files()
            await asyncio.sleep(3)

# THREAD RUNNER FOR ASYNC
def run_async_stream():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(stream_data())
    finally:
        loop.close()

# MAIN
def main():
    stream_thread = threading.Thread(target=run_async_stream, daemon=True)
    stream_thread.start()

    ani = FuncAnimation(fig, animate, interval=2000, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        print("Stopped manually.")
    finally:
        save_files()

if __name__ == "__main__":
    main()