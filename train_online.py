"""
Etape 3 - Approche B (continue / online) : le modele s'adapte au fil du temps.
Simulation realiste "en flux" : a l'instant t, l'etiquette T(t+H) n'est connue qu'a t+H,
donc le modele n'apprend que sur des lignes d'au moins H secondes dans le passe.

Strategies comparees (sur la partie 'flux' = apres l'echauffement) :
  - Naive                  : T(t+H) = T(t)
  - SGD fige               : meme modele, jamais mis a jour (reference 'hors-ligne')
  - SGD en ligne           : apprentissage incremental partial_fit
  - Ridge fenetre glissante: re-entrainement periodique sur les N dernieres secondes

Usage :  python train_online.py --horizon 10
"""
import argparse, copy, os, time, warnings
import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
NOT_FEATURES = ["y_abs", "y_delta", "y_max", "session"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--warmup", type=float, default=0.3, help="part initiale pour pre-entrainer")
    ap.add_argument("--batch", type=int, default=10, help="pas de mise a jour (secondes)")
    ap.add_argument("--window", type=int, default=900, help="fenetre glissante Ridge (secondes)")
    ap.add_argument("--online-lr", type=float, default=0.0005, help="pas d'apprentissage en ligne (plus faible que le pre-entrainement)")
    ap.add_argument("--refit", type=int, default=60, help="periode de re-entrainement Ridge (s)")
    a = ap.parse_args()
    H, B = a.horizon, a.batch

    ds = pd.read_csv(f"data/dataset_H{H}.csv", index_col=0, parse_dates=True).sort_index()
    feats = [c for c in ds.columns if c not in NOT_FEATURES]
    X = ds[feats].values.astype(float)
    yd = ds["y_delta"].values
    ynow, yabs = ds["temp_now"].values, ds["y_abs"].values
    n, w = len(ds), int(len(ds) * a.warmup)
    print(f"lignes={n}  echauffement={w}  flux={n - w}  variables={len(feats)}  H={H}s\n")

    scaler = StandardScaler().fit(X[:w])
    Xs = np.clip(scaler.transform(X), -5, 5)

    # --- pre-entrainement (etiquettes connues : lignes < w - H)
    sgd = SGDRegressor(alpha=1e-3, learning_rate="constant", eta0=0.003, random_state=0)
    rng = np.random.default_rng(0)
    idx = np.arange(max(1, w - H))
    for _ in range(30):
        rng.shuffle(idx)
        for k in range(0, len(idx), 32):
            j = idx[k:k + 32]
            sgd.partial_fit(Xs[j], yd[j])
    frozen = copy.deepcopy(sgd)
    sgd.set_params(eta0=a.online_lr)          # adaptation douce : evite d'oublier ce qui est appris
    ridge = Ridge(alpha=1.0).fit(Xs[:max(2, w - H)], yd[:max(2, w - H)])

    # --- flux : predire d'abord, apprendre ensuite (prequential)
    names = ["Naive", "SGD fige", "SGD en ligne", "Ridge fenetre glissante"]
    P = {k: np.zeros(n - w) for k in names}
    upd_ms, last_refit = [], 0
    for i in range(w, n, B):
        e = min(n, i + B)
        P["Naive"][i - w:e - w] = 0.0
        P["SGD fige"][i - w:e - w] = frozen.predict(Xs[i:e])
        P["SGD en ligne"][i - w:e - w] = sgd.predict(Xs[i:e])
        P["Ridge fenetre glissante"][i - w:e - w] = ridge.predict(Xs[i:e])
        lo, hi = i - H, e - H                       # etiquettes devenues connues
        t0 = time.perf_counter()
        if hi > lo and lo >= 0:
            sgd.partial_fit(Xs[lo:hi], yd[lo:hi])
        upd_ms.append((time.perf_counter() - t0) * 1000)
        if (i - w) - last_refit >= a.refit and hi > 50:
            s = max(0, hi - a.window)
            ridge = Ridge(alpha=1.0).fit(Xs[s:hi], yd[s:hi])
            last_refit = i - w

    y, now, yd_s = yabs[w:], ynow[w:], yd[w:]
    rows = []
    for k in names:
        pa = now + P[k]
        rows.append({"strategie": k,
                     "RMSE_C": np.sqrt(mean_squared_error(y, pa)),
                     "MAE_C": mean_absolute_error(y, pa),
                     "R2_variation": r2_score(yd_s, P[k])})
    res = pd.DataFrame(rows).round(3)
    print(res.to_string(index=False))
    print(f"\nMise a jour SGD : {np.mean(upd_ms):.3f} ms par pas de {B} s (temps reel largement OK)")

    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    res.to_csv(f"results/metrics_online_H{H}.csv", index=False)
    joblib.dump({"model": sgd, "scaler": scaler, "features": feats, "horizon": H, "clip": 5.0,
                 "name": "SGDRegressor (partial_fit)", "target": "delta"},
                f"models/online_sgd_H{H}.joblib")

    plt.figure(figsize=(11, 4.5))
    t = ds.index[w:]
    for k, st in zip(names, [":", "--", "-", "-."]):
        err = pd.Series((now + P[k] - y) ** 2, index=t).rolling(120, min_periods=30).mean() ** 0.5
        plt.plot(t, err, st, label=k, lw=1.6)
    plt.ylabel("RMSE glissant (C, fenetre 120 s)"); plt.legend()
    plt.title("Adaptation au fil du temps (flux simule)"); plt.tight_layout()
    plt.savefig(f"results/online_adaptation_H{H}.png", dpi=150)
    print(f"Sauvegarde : models/online_sgd_H{H}.joblib , results/online_adaptation_H{H}.png")


if __name__ == "__main__":
    main()
