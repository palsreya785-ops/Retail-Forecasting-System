def create_features(df):
    df = df.sort_values("date")

    df["lag_1"] = df["qty_sold"].shift(1)
    df["lag_7"] = df["qty_sold"].shift(7)

    df["rolling_mean_7"] = df["qty_sold"].rolling(7).mean()

    df["day_of_week"] = df["date"].dt.dayofweek

    df.dropna(inplace=True)
    return df