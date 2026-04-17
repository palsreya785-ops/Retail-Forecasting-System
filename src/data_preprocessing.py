import pandas as pd

def load_data(path):
    df = pd.read_csv(path, parse_dates=["date"])
    return df

def clean_data(df):
    df = df.drop_duplicates()
    df = df[df["qty_sold"] >= 0]

    if "stockout_flag" in df.columns:
        df = df[df["stockout_flag"] == 0]

    df.fillna(0, inplace=True)
    return df
