import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

FILE = "all_live_signals.csv"

fig, ax = plt.subplots(figsize=(12, 6))


def update(frame):
    ax.clear()

    try:
        df = pd.read_csv(FILE)
        df["trade_time"] = pd.to_datetime(df["trade_time"], errors="coerce")
        df = df.dropna()

        ax.plot(df["trade_time"], df["price"], label="Price")

        buy = df[df["signal"] == "BUY"]
        sell = df[df["signal"] == "SELL"]

        ax.scatter(buy["trade_time"], buy["price"], marker="^", label="BUY")
        ax.scatter(sell["trade_time"], sell["price"], marker="v", label="SELL")

        ax.legend()
        ax.set_title("Live HFT Signals")

    except:
        pass


ani = FuncAnimation(fig, update, interval=2000)
plt.show()