import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("all_live_signals.csv")

# Convert time
df["trade_time"] = pd.to_datetime(df["trade_time"], errors="coerce")
df = df.dropna(subset=["trade_time"])

# Plot price
plt.figure(figsize=(14,6))
plt.plot(df["trade_time"], df["price"], label="Price")

# BUY points
buy_df = df[df["signal"] == "BUY"]
plt.scatter(buy_df["trade_time"], buy_df["price"], marker="^", label="BUY")

# SELL points
sell_df = df[df["signal"] == "SELL"]
plt.scatter(sell_df["trade_time"], sell_df["price"], marker="v", label="SELL")

plt.title("Live Price with BUY/SELL Signals")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14,6))
plt.plot(df["trade_time"], df["total_profit"], label="Total Profit")
plt.title("Cumulative Profit")
plt.xlabel("Time")
plt.ylabel("Profit")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14,6))
plt.plot(df["trade_time"], df["prob_up"], label="Probability Up")
plt.title("Model Confidence")
plt.xlabel("Time")
plt.ylabel("Probability")
plt.legend()
plt.tight_layout()
plt.show()

df["signal"].value_counts().plot(kind="bar")
plt.title("BUY vs SELL Distribution")
plt.show()

res = pd.read_csv("all_model_results.csv")

res.set_index("Model")[["Accuracy","Precision","Recall","F1_Score"]].plot(kind="bar")
plt.title("Model Comparison")
plt.show()