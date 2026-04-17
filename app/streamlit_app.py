import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.title("Retail Forecasting & Inventory Dashboard")

# Load data
df = pd.read_csv("data/raw/data.csv", parse_dates=["date"])

# Load model
model = joblib.load("models/model.pkl")

# Feature engineering
df = df.sort_values("date")
df["lag_1"] = df["qty_sold"].shift(1)
df["lag_7"] = df["qty_sold"].shift(7)
df["rolling_mean_7"] = df["qty_sold"].rolling(7).mean()
df["day_of_week"] = df["date"].dt.dayofweek
df.dropna(inplace=True)

X = df[["lag_1", "lag_7", "rolling_mean_7", "day_of_week"]]

# Forecast
forecast = model.predict(X.tail(30))

# Inventory
std_dev = df["qty_sold"].std()
lead_time = 7

safety_stock = 1.65 * std_dev * (lead_time ** 0.5)
reorder_point = sum(forecast[:lead_time]) + safety_stock

# Show results
st.subheader("Inventory Metrics")
st.write("Safety Stock:", round(safety_stock, 2))
st.write("Reorder Point:", round(reorder_point, 2))

# Plot graph
st.subheader("Sales Forecast")

fig, ax = plt.subplots()
ax.plot(df["date"], df["qty_sold"], label="Actual")
ax.plot(df["date"].tail(30), forecast, label="Forecast")

ax.legend()
st.pyplot(fig)
