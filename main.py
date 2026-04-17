import pandas as pd
from src.data_preprocessing import load_data, clean_data
from src.feature_engineering import create_features
from src.train_model import train_model, save_model
from src.inventory import calculate_inventory

# Load data
df = load_data("data/raw/data.csv")
df = clean_data(df)

# Features
df = create_features(df)

X = df[["lag_1", "lag_7", "rolling_mean_7", "day_of_week"]]
y = df["qty_sold"]

# Train
model = train_model(X, y)
save_model(model, "models/model.pkl")

# Forecast (simple)
forecast = model.predict(X.tail(30))

# Inventory
std_dev = y.std()
ss, rop = calculate_inventory(forecast, std_dev, lead_time=7)

print("Safety Stock:", ss)
print("Reorder Point:", rop)

import pandas as pd

output = pd.DataFrame({
    "forecast": forecast[:7]
})

output.to_csv("outputs/forecasts.csv", index=False)

print("Saved forecasts to outputs/")

import matplotlib.pyplot as plt

# Plot actual sales
plt.figure()
plt.plot(df["date"], df["qty_sold"], label="Actual Sales")

# Plot forecast
plt.plot(df["date"].tail(30), forecast, label="Forecast")

plt.legend()
plt.title("Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.savefig("images/forecast.png")
plt.show()
