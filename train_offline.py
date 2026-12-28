"""
Etape 2b - Approche A (hors-ligne) : comparaison de plusieurs modeles + sauvegarde du meilleur.
Usage :  python train_offline.py --horizon 10
Validation CHRONOLOGIQUE : entrainement = debut, test = fin (avec un trou de H secondes).
Les modeles predisent la VARIATION T(t+H)-T(t) ; on reconstruit la temperature absolue.
"""
import argparse, os, time, warnings
import joblib, numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=UserWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NOT_FEATURES = ["y_abs", "y_delta", "y_max", "session"]


class Naive:
    """Reference : 'la temperature ne change pas' T(t+H) = T(t)."""
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--test-frac", type=float, default=0.3)
    a = ap.parse_args()
    H = a.horizon

    ds = pd.read_csv(f"data/dataset_H{H}.csv", index_col=0, parse_dates=True).sort_index()
    feats = [c for c in ds.columns if c not in NOT_FEATURES]
    cut = int(len(ds) * (1 - a.test_frac))
    train, test = ds.iloc[:cut - H], ds.iloc[cut:]          # trou de H s : pas de fuite
    Xtr, ytr, Xte = train[feats], train["y_delta"], test[feats]
    print(f"train={len(train)}  test={len(test)}  variables={len(feats)}  H={H}s\n")

    models = {
        "Naive (T constante)": Naive(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12,
                                              min_samples_leaf=5, n_jobs=-1, random_state=0),
        "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                  subsample=0.8, colsample_bytree=0.8, verbose=-1, random_state=0),
    }
    rows, preds = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        if hasattr(m, "get_params") and "n_jobs" in m.get_params():
            m.set_params(n_jobs=1)              # inference rapide (1 ligne a la fois)
        p_abs = test["temp_now"].values + m.predict(Xte)
        one = Xte.iloc[[0]]
        t0 = time.perf_counter()
        for _ in range(100):
            m.predict(one)
        ms = (time.perf_counter() - t0) / 100 * 1000
        y = test["y_abs"].values
        rows.append({"modele": name,
                     "RMSE_C": np.sqrt(mean_squared_error(y, p_abs)),
                     "MAE_C": mean_absolute_error(y, p_abs),
                     "R2": r2_score(y, p_abs),
                     "R2_variation": r2_score(test["y_delta"], p_abs - test["temp_now"]),
                     "inference_ms": ms})
        preds[name] = p_abs
    res = pd.DataFrame(rows).round(3)
    print(res.to_string(index=False))

    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    res.to_csv(f"results/metrics_offline_H{H}.csv", index=False)

    cand = res[res.modele != "Naive (T constante)"].sort_values("RMSE_C").iloc[0]
    best = cand["modele"]
    print(f"\nMeilleur modele : {best}  (RMSE {cand['RMSE_C']} C)")
    final = models[best]
    final.fit(pd.concat([Xtr, Xte]), pd.concat([ytr, test['y_delta']]))   # re-entrainement complet
    joblib.dump({"model": final, "features": feats, "horizon": H, "name": best,
                 "target": "delta"}, f"models/best_offline_H{H}.joblib")

    plt.figure(figsize=(11, 4.5))
    plt.plot(test.index, test["y_abs"], label=f"Reel T(t+{H}s)", lw=1.6)
    plt.plot(test.index, preds[best], "--", label=f"Prevu ({best})", lw=1.2)
    plt.plot(test.index, test["temp_now"], ":", label="T(t) actuelle", lw=1, alpha=.7)
    plt.ylabel("Temperature CPU (C)"); plt.legend(); plt.title("Jeu de test (chronologique)")
    plt.tight_layout(); plt.savefig(f"results/pred_vs_real_H{H}.png", dpi=150)
    print(f"Sauvegarde : models/best_offline_H{H}.joblib , results/pred_vs_real_H{H}.png")


if __name__ == "__main__":
    main()
