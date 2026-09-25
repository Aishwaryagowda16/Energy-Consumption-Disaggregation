"""Step 3: train several models, compare MAE / RMSE / R2, save the best one."""
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.tree import DecisionTreeRegressor
from common import *

warnings.filterwarnings("ignore")


def evaluate(y_true, y_pred):
    rows = []
    for i, m in enumerate(MACHINES):
        t, p = y_true.iloc[:, i], y_pred[:, i]
        rows.append({"Machine": m,
                     "MAE": mean_absolute_error(t, p),
                     "RMSE": np.sqrt(mean_squared_error(t, p)),
                     "R2": r2_score(t, p)})
    return pd.DataFrame(rows)


def get_models():
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=5,
                                               random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                               n_jobs=-1, random_state=42),
        "Gradient Boosting": MultiOutputRegressor(
            GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)),
    }
    try:                                   # optional
        from xgboost import XGBRegressor
        models["XGBoost"] = MultiOutputRegressor(
            XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1,
                         random_state=42, verbosity=0))
    except ImportError:
        pass
    return models


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_data(DATA_PATH)
    X, y = make_features(df), df[MACHINES]

    # Chronological split (no shuffling): first 80% train, last 20% test
    split = int(len(df) * 0.8)
    X_tr, X_te, y_tr, y_te = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    print(f"Train rows: {len(X_tr)} | Test rows: {len(X_te)}")

    summary, per_machine, fitted, preds = [], [], {}, {}
    for name, model in get_models().items():
        model.fit(X_tr, y_tr)
        p = np.clip(model.predict(X_te), 0, None)
        r = evaluate(y_te, p)
        r.insert(0, "Model", name)
        per_machine.append(r)
        summary.append({"Model": name, "MAE": r["MAE"].mean(),
                        "RMSE": r["RMSE"].mean(), "R2": r["R2"].mean()})
        fitted[name], preds[name] = model, p
        print(f"{name:20s} MAE={r['MAE'].mean():.4f}  RMSE={r['RMSE'].mean():.4f}  "
              f"R2={r['R2'].mean():.4f}")

    summary = pd.DataFrame(summary).sort_values("RMSE").reset_index(drop=True)
    per_machine = pd.concat(per_machine, ignore_index=True)
    summary.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    per_machine.to_csv(RESULTS_DIR / "per_machine_metrics.csv", index=False)

    best = summary.loc[0, "Model"]
    print("\nBest model (lowest RMSE):", best)
    joblib.dump({"model": fitted[best], "name": best,
                 "features": list(X.columns), "machines": MACHINES,
                 "test_start_index": split}, MODEL_PATH)
    print("Saved model ->", MODEL_PATH)

    # --- graphs ---
    summary.set_index("Model")[["MAE", "RMSE"]].plot.bar(figsize=(8, 5))
    plt.title("Model comparison (lower is better)"); plt.xticks(rotation=20)
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    n = min(288, len(y_te))                 # ~1 day of 5-minute data
    fig, axes = plt.subplots(len(MACHINES), 1, figsize=(12, 3 * len(MACHINES)),
                             sharex=True)
    for i, (ax, m) in enumerate(zip(axes, MACHINES)):
        ax.plot(y_te.iloc[:n, i].values, label="Actual")
        ax.plot(preds[best][:n, i], "--", label="Predicted")
        ax.set_ylabel(m); ax.legend(loc="upper right")
    axes[0].set_title(f"Actual vs predicted (test set) - {best}")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(MACHINES), figsize=(4 * len(MACHINES), 4))
    for i, (ax, m) in enumerate(zip(axes, MACHINES)):
        ax.scatter(y_te.iloc[:, i], preds[best][:, i], s=6, alpha=0.5)
        lim = [0, max(y_te.iloc[:, i].max(), 0.1)]
        ax.plot(lim, lim, "r--"); ax.set_title(m)
        ax.set_xlabel("Actual kW"); ax.set_ylabel("Predicted kW")
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "scatter_actual_vs_pred.png", dpi=150)
    plt.close()

    if hasattr(fitted[best], "feature_importances_"):
        imp = pd.Series(fitted[best].feature_importances_, index=X.columns).sort_values()
        imp.plot.barh(figsize=(7, 5)); plt.title("Feature importance")
        plt.tight_layout(); plt.savefig(RESULTS_DIR / "feature_importance.png", dpi=150)
        plt.close()

    print("\nModel comparison:\n", summary.round(4).to_string(index=False))
    print("\nPer-machine metrics (best model):\n",
          per_machine[per_machine.Model == best].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
