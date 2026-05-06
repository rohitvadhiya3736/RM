import os
import time
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Live HFT Dashboard", layout="wide")

st.title("Live HFT ML Dashboard")

AUTO_REFRESH_SECONDS = 3

# MANUAL REFRESH BUTTON
col1, col2 = st.columns([1, 4])
with col1:
    if st.button("Refresh Now"):
        st.rerun()
with col2:
    st.write(f"Auto refresh every {AUTO_REFRESH_SECONDS} seconds")

# FILE NAMES
LIVE_SIGNALS_FILE = "all_live_signals.csv"
LIVE_DATA_FILE = "all_live_data.csv"
MODEL_RESULTS_FILE = "all_model_results.csv"

# LOAD FILES SAFELY
def load_csv_safe(file_name):
    if not os.path.exists(file_name):
        return None
    try:
        df = pd.read_csv(file_name)
        return df
    except Exception:
        return None

signals_df = load_csv_safe(LIVE_SIGNALS_FILE)
live_data_df = load_csv_safe(LIVE_DATA_FILE)
results_df = load_csv_safe(MODEL_RESULTS_FILE)

# SHOW STATUS
status_col1, status_col2, status_col3 = st.columns(3)
status_col1.info(f"Signals file: {'Found' if signals_df is not None else 'Waiting'}")
status_col2.info(f"Live data file: {'Found' if live_data_df is not None else 'Waiting'}")
status_col3.info(f"Model results file: {'Found' if results_df is not None else 'Waiting'}")

# MODEL COMPARISON
st.subheader("Model Comparison")

if results_df is not None and not results_df.empty:
    st.dataframe(results_df, use_container_width=True)

    metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1_Score"] if c in results_df.columns]
    if "Model" in results_df.columns and metric_cols:
        plot_df = results_df.set_index("Model")[metric_cols]
        st.bar_chart(plot_df)
else:
    st.warning("Model comparison not available yet.")

# LIVE SIGNALS DASHBOARD
st.subheader("Live Trading Signals")

if signals_df is not None and not signals_df.empty:
    if "trade_time" in signals_df.columns:
        signals_df["trade_time"] = pd.to_datetime(signals_df["trade_time"], errors="coerce")
        signals_df = signals_df.dropna(subset=["trade_time"])

    latest = signals_df.iloc[-1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Latest Price", f"{latest['price']:.2f}" if "price" in latest else "N/A")
    m2.metric("Latest Signal", str(latest["signal"]) if "signal" in latest else "N/A")
    m3.metric("Prob Up", f"{latest['prob_up']:.3f}" if "prob_up" in latest else "N/A")
    m4.metric("Position", str(int(latest["position"])) if "position" in latest else "N/A")
    m5.metric("Total Profit", f"{latest['total_profit']:.2f}" if "total_profit" in latest else "N/A")

    m6, m7, m8 = st.columns(3)
    m6.metric("Entry Price", f"{latest['entry_price']:.2f}" if "entry_price" in latest else "N/A")
    m7.metric("Realized Profit", f"{latest['realized_profit']:.2f}" if "realized_profit" in latest else "N/A")
    m8.metric("Unrealized Profit", f"{latest['unrealized_profit']:.2f}" if "unrealized_profit" in latest else "N/A")

    if "trade_time" in signals_df.columns and "price" in signals_df.columns:
        st.markdown("### Live Price")
        st.line_chart(signals_df.set_index("trade_time")["price"])

    if "trade_time" in signals_df.columns and "prob_up" in signals_df.columns:
        st.markdown("### Probability of Up Move")
        st.line_chart(signals_df.set_index("trade_time")["prob_up"])

    if "trade_time" in signals_df.columns and "total_profit" in signals_df.columns:
        st.markdown("### Cumulative Profit")
        st.line_chart(signals_df.set_index("trade_time")["total_profit"])

    if "signal" in signals_df.columns:
        st.markdown("### Signal Distribution")
        st.bar_chart(signals_df["signal"].value_counts())

    st.markdown("### Recent Signal Rows")
    st.dataframe(signals_df.tail(25), use_container_width=True)
else:
    st.warning("Live signals not available yet. Start main.py first.")

# LIVE FEATURE DATA
st.subheader("Live Feature Data")

if live_data_df is not None and not live_data_df.empty:
    if "trade_time" in live_data_df.columns:
        live_data_df["trade_time"] = pd.to_datetime(live_data_df["trade_time"], errors="coerce")
        live_data_df = live_data_df.dropna(subset=["trade_time"])

    if "trade_time" in live_data_df.columns and "price" in live_data_df.columns:
        st.markdown("### Raw Live Price")
        st.line_chart(live_data_df.set_index("trade_time")["price"])

    feature_candidates = [
        "return_1",
        "volatility_5",
        "close_ma5_gap",
        "close_ema5_gap",
        "volume_ma_5"
    ]

    available_features = [f for f in feature_candidates if f in live_data_df.columns]

    if available_features and "trade_time" in live_data_df.columns:
        selected_feature = st.selectbox("Select Feature", available_features)
        st.line_chart(live_data_df.set_index("trade_time")[selected_feature])

    st.markdown("### Recent Feature Rows")
    st.dataframe(live_data_df.tail(25), use_container_width=True)
else:
    st.warning("Live feature data not available yet.")

# AUTO REFRESH
time.sleep(AUTO_REFRESH_SECONDS)
st.rerun()

#streamlit run dashboard.py