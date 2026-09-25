"""Step 4: use the saved model to estimate machine-wise power."""
import joblib
from common import *


def load_bundle(path=MODEL_PATH):
    return joblib.load(path)


def predict_machines(df: pd.DataFrame, bundle) -> pd.DataFrame:
    """Return df plus Pred_<machine> columns. Needs at least Aggregate_Power_kW."""
    df = clean_columns(df)
    if AGG not in df.columns:
        raise ValueError(f"Column '{AGG}' not found in the uploaded data.")
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp")
    df = df.reset_index(drop=True)
    X = make_features(df)[bundle["features"]]
    pred = np.clip(bundle["model"].predict(X), 0, None)
    out = pd.DataFrame(pred, columns=[f"Pred_{m}" for m in MACHINES], index=df.index)
    return pd.concat([df, out], axis=1)


def summarise(result: pd.DataFrame, interval_h: float) -> pd.DataFrame:
    """Machine-wise energy (kWh) and % of total aggregate energy."""
    total = result[AGG].sum() * interval_h
    rows = []
    for m in MACHINES:
        e = result[f"Pred_{m}"].sum() * interval_h
        rows.append({"Machine": m.replace("_kW", ""), "Energy (kWh)": e})
    rows.append({"Machine": "Base / other",
                 "Energy (kWh)": max(total - sum(r["Energy (kWh)"] for r in rows), 0)})
    t = pd.DataFrame(rows)
    t["Percentage (%)"] = t["Energy (kWh)"] / total * 100
    return t


if __name__ == "__main__":
    b = load_bundle()
    d = load_data(DATA_PATH)
    r = predict_machines(d, b)
    print(summarise(r, infer_interval_hours(d)).round(2).to_string(index=False))
