"""Step 2: exploratory analysis. Saves graphs into results/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from common import *


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_data(DATA_PATH)
    cols = MACHINES + [BASE]

    # 1. Energy share of each load
    share = df[cols].sum() / df[AGG].sum() * 100
    print("Energy share (%):\n", share.round(2))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    share.plot.bar(ax=ax[0], color="steelblue")
    ax[0].set_title("Energy share by load (%)")
    ax[0].set_ylabel("%")
    ax[1].pie(share, labels=share.index, autopct="%1.1f%%",
              wedgeprops=dict(width=0.45))
    ax[1].set_title("Share of total energy")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "energy_share.png", dpi=150)
    plt.close()

    # 2. Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[[AGG] + MACHINES].corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation: aggregate vs machines")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "correlation.png", dpi=150)
    plt.close()

    # 3. Aggregate over time
    plt.figure(figsize=(12, 4))
    x = df["timestamp"] if "timestamp" in df.columns else df.index
    plt.plot(x, df[AGG], lw=0.7)
    plt.title("Aggregate power over time"); plt.ylabel("kW")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "aggregate_over_time.png", dpi=150)
    plt.close()

    # 4. Average daily profile
    if "timestamp" in df.columns:
        prof = df.groupby(df["timestamp"].dt.hour)[MACHINES].mean()
        prof.plot(figsize=(10, 5), marker="o")
        plt.title("Average power by hour of day"); plt.ylabel("kW")
        plt.xlabel("Hour"); plt.tight_layout()
        plt.savefig(RESULTS_DIR / "hourly_profile.png", dpi=150); plt.close()

    # 5. How often each machine is ON
    if all(s in df.columns for s in STATUS):
        on = df[STATUS].mean() * 100
        print("ON time (%):\n", on.round(1))
        plt.figure(figsize=(7, 4)); on.plot.bar(color="seagreen")
        plt.title("Time each machine is ON (%)"); plt.tight_layout()
        plt.savefig(RESULTS_DIR / "on_time.png", dpi=150); plt.close()

    print("Graphs saved in", RESULTS_DIR)


if __name__ == "__main__":
    main()
