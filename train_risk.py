"""
Etape 2c - Classification du RISQUE THERMIQUE : Normal / Modere / Critique
Cible = temperature maximale atteinte dans les H prochaines secondes (y_max).
Usage :  python train_risk.py --horizon 10 --thr-moderate 85 --thr-critical 95
(Adaptez les seuils a VOS donnees : le script affiche la repartition des classes.)
"""
import argparse, os, time, warnings
import joblib, numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=UserWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NOT_FEATURES = ["y_abs", "y_delta", "y_max", "session"]
NAMES = ["Normal", "Modere", "Critique"]


def to_class(t, thr_mod, thr_cri):
    return np.where(t >= thr_cri, 2, np.where(t >= thr_mod, 1, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--thr-moderate", type=float, default=None, help="seuil Modere (C) ; defaut = percentile 70 des donnees")
    ap.add_argument("--thr-critical", type=float, default=None, help="seuil Critique (C) ; defaut = percentile 90")
    ap.add_argument("--test-frac", type=float, default=0.3)
    a = ap.parse_args()
    H = a.horizon

    ds = pd.read_csv(f"data/dataset_H{H}.csv", index_col=0, parse_dates=True).sort_index()
    feats = [c for c in ds.columns if c not in NOT_FEATURES]
    cut = int(len(ds) * (1 - a.test_frac))
    if a.thr_moderate is None or a.thr_critical is None:     # seuils adaptes a VOS donnees
        q1, q2 = np.quantile(ds["y_max"].iloc[:cut - H], [0.70, 0.90])
        a.thr_moderate, a.thr_critical = round(float(q1) * 2) / 2, round(float(q2) * 2) / 2
        print(f"Seuils automatiques (percentiles 70/90 de l'entrainement) : "
              f"Modere>={a.thr_moderate} C, Critique>={a.thr_critical} C")
    ds["risk"] = to_class(ds["y_max"].values, a.thr_moderate, a.thr_critical)
    dist = ds["risk"].value_counts(normalize=True).reindex([0, 1, 2]).fillna(0) * 100
    print("Repartition des classes (%):",
          {NAMES[i]: round(float(dist[i]), 1) for i in range(3)})
    train, test = ds.iloc[:cut - H], ds.iloc[cut:]
    if train["risk"].nunique() < 2:
        raise SystemExit("Une seule classe dans l'entrainement : baissez --thr-moderate / --thr-critical.")
    Xtr, ytr, Xte, yte = train[feats], train["risk"], test[feats], test["risk"].values
    print(f"train={len(train)} test={len(test)} H={H}s "
          f"seuils: Modere>={a.thr_moderate} C, Critique>={a.thr_critical} C\n")

    models = {
        "Persistance (classe actuelle)": None,
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                               class_weight="balanced_subsample", n_jobs=-1, random_state=0),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                   class_weight="balanced", verbose=-1, random_state=0),
    }
    rows, preds = [], {}
    for name, m in models.items():
        if m is None:
            p = to_class(test["temp_now"].values, a.thr_moderate, a.thr_critical)
            ms = 0.0
        else:
            m.fit(Xtr, ytr)
            if hasattr(m, "set_params") and "n_jobs" in m.get_params():
                m.set_params(n_jobs=1)          # inference rapide (1 ligne a la fois)
            p = m.predict(Xte)
            one = Xte.iloc[[0]]; t0 = time.perf_counter()
            for _ in range(100):
                m.predict(one)
            ms = (time.perf_counter() - t0) / 100 * 1000
        rows.append({"modele": name, "accuracy": accuracy_score(yte, p),
                     "F1_macro": f1_score(yte, p, average="macro", labels=[0, 1, 2], zero_division=0),
                     "rappel_critique": recall_score(yte, p, labels=[2], average="macro", zero_division=0),
                     "inference_ms": ms})
        preds[name] = p
    res = pd.DataFrame(rows).round(3)
    print(res.to_string(index=False))

    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    res.to_csv(f"results/metrics_risk_H{H}.csv", index=False)
    cand = res[res.modele != "Persistance (classe actuelle)"].sort_values("F1_macro", ascending=False).iloc[0]
    best = cand["modele"]
    print(f"\nMeilleur modele : {best}  (F1 macro {cand['F1_macro']})")

    cm = confusion_matrix(yte, preds[best], labels=[0, 1, 2])
    print("Matrice de confusion (lignes = reel, colonnes = prevu) :\n", cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(NAMES); ax.set_yticks(range(3)); ax.set_yticklabels(NAMES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Prevu"); ax.set_ylabel("Reel"); ax.set_title(f"Risque thermique - {best}")
    plt.tight_layout(); plt.savefig(f"results/confusion_risk_H{H}.png", dpi=150)

    final = models[best]
    final.fit(pd.concat([Xtr, Xte]), pd.concat([ytr, test["risk"]]))
    joblib.dump({"model": final, "features": feats, "horizon": H, "name": best,
                 "thr_moderate": a.thr_moderate, "thr_critical": a.thr_critical,
                 "classes": NAMES}, f"models/best_risk_H{H}.joblib")
    print(f"Sauvegarde : models/best_risk_H{H}.joblib , results/confusion_risk_H{H}.png")


if __name__ == "__main__":
    main()
