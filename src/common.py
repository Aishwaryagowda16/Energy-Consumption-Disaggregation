"""Shared settings and helper functions used by every script."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "industrial_energy_disaggregation_3000.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
RESULTS_DIR = ROOT / "results"

AGG = "Aggregate_Power_kW"
MACHINES = ["Motor_kW", "Pump_kW", "Compressor_kW", "Conveyor_kW", "HVAC_kW"]
STATUS = ["Motor_Status", "Pump_Status", "Compressor_Status",
          "Conveyor_Status", "HVAC_Status"]
BASE = "Base_Load_kW"
DEFAULT_INTERVAL_H = 5 / 60          # 5-minute readings


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove stray spaces / BOM characters and standardise the timestamp name."""
    df = df.copy()
    df.columns = (df.columns.astype(str).str.strip()
                  .str.replace("\ufeff", "", regex=False))
    df = df.rename(columns={c: "timestamp" for c in df.columns
                            if c.lower() == "timestamp"})
    return df


def load_data(source) -> pd.DataFrame:
    """Read a CSV or Excel file (path or uploaded file object)."""
    name = str(getattr(source, "name", source)).lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(source)
    else:
        df = pd.read_csv(source)
    df = clean_columns(df)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def infer_interval_hours(df: pd.DataFrame) -> float:
    """Length of one reading in hours (falls back to 5 minutes)."""
    if "timestamp" in df.columns and len(df) > 2:
        step = df["timestamp"].diff().median()
        if pd.notna(step) and step.total_seconds() > 0:
            return step.total_seconds() / 3600
    return DEFAULT_INTERVAL_H


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Model inputs. Only the aggregate power and the time are used.
    Machine columns, Status columns, Total_Machine_Power_kW and Base_Load_kW
    are NOT used (they would leak the answer).
    """
    a = df[AGG].astype(float)
    X = pd.DataFrame(index=df.index)
    X[AGG] = a
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
        hour = ts.dt.hour + ts.dt.minute / 60
        X["dayofweek"] = ts.dt.dayofweek
    else:
        hour = pd.Series(0.0, index=df.index)
        X["dayofweek"] = 0
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["lag1"] = a.shift(1).bfill()
    X["lag2"] = a.shift(2).bfill()
    X["lead1"] = a.shift(-1).ffill()
    X["diff1"] = a - X["lag1"]
    X["roll_mean3"] = a.rolling(3, center=True, min_periods=1).mean()
    X["roll_std3"] = a.rolling(3, center=True, min_periods=1).std().fillna(0)
    return X
