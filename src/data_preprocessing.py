"""Step 1: check the raw data and save a cleaned copy to data/processed/."""
from common import *


def main():
    df = load_data(DATA_PATH)
    print("Shape:", df.shape)
    print("Missing values:", int(df.isnull().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))

    df = df.drop_duplicates().dropna()
    for c in MACHINES + [AGG]:
        df = df[df[c] >= 0]                       # no negative power

    if "timestamp" in df.columns:
        print("Time range:", df["timestamp"].min(), "->", df["timestamp"].max())
    calc = df[MACHINES].sum(axis=1) + df[BASE]
    print("Max |Aggregate - (machines + base)|:",
          round((df[AGG] - calc).abs().max(), 4))

    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clean_data.csv", index=False)
    print("Saved:", out / "clean_data.csv", df.shape)


if __name__ == "__main__":
    main()
