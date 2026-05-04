import pandas as pd

df = pd.read_parquet("data/btc_1m.parquet")

print("Rows:", len(df))
print("Start:", df.index.min())
print("End:", df.index.max())
print("Duplicates:", df.index.duplicated().sum())
print("NaT:", df.index.isna().sum())
print("Columns:", df.columns.tolist())

# Check gaps
diff = df.index.to_series().diff()
gaps = diff[diff > pd.Timedelta(minutes=1)]

print("Gaps:", len(gaps))