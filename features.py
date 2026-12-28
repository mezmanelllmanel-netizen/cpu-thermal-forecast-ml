"""
Etape 2a - Construction du dataset : variables temporelles + cible decalee T(t+H).
Usage :  python features.py              (H = 10 s par defaut)
         python features.py --horizon 15
Lit data/log_*.csv  ->  ecrit data/dataset_H<H>.csv
Chaque fichier log = 1 session ; les fenetres glissantes ne traversent JAMAIS deux sessions.
"""
import argparse, glob, json, os
import pandas as pd

BASE = ["cpu_pct", "cpu_max_core", "cpu_freq_mhz", "ram_pct", "disk_read_mb_s",
        "disk_write_mb_s", "n_procs", "top1_cpu", "top2_cpu", "top3_cpu", "on_battery"]


def load_session(path):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated()]
    cols = [c for c in BASE + ["temp_c"] if c in df.columns]
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    num = num.dropna(axis=1, how="all")                 # ex: frequence absente
    num = num.resample("1s").mean().interpolate(limit=3)  # grille reguliere 1 s
    # capteurs HWiNFO supplementaires (si le fichier hw_*.csv existe)
    hw_path = path.replace("log_", "hw_")
    if os.path.exists(hw_path):
        hw = pd.read_csv(hw_path)
        hw["timestamp"] = pd.to_datetime(hw["timestamp"])
        hw = hw.set_index("timestamp").sort_index()
        hw = hw[~hw.index.duplicated()].apply(pd.to_numeric, errors="coerce")
        hw = hw.resample("1s").mean().interpolate(limit=3)
        keep = [c for c in hw.columns if hw[c].notna().all() and hw[c].nunique() > 1]
        num = num.join(hw[keep], how="left")
        try:
            meta = json.load(open(hw_path.replace(".csv", ".json"), encoding="utf-8"))
            num.attrs["power_cols"] = [c for c in keep if meta.get(c, {}).get("type") == "POWER"]
        except Exception:
            num.attrs["power_cols"] = []
    return num.dropna()


def build_features(df, H, with_target=True):
    f = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c != "temp_c":
            f[c] = df[c]
    for w in (5, 15, 30, 60):
        f[f"cpu_mean_{w}s"] = df["cpu_pct"].rolling(w).mean()
        f[f"ram_mean_{w}s"] = df["ram_pct"].rolling(w).mean()
    f["cpu_std_15s"] = df["cpu_pct"].rolling(15).std()
    f["cpu_max_30s"] = df["cpu_pct"].rolling(30).max()
    f["cpu_diff_1s"] = df["cpu_pct"].diff(1)
    f["cpu_diff_5s"] = df["cpu_pct"].diff(5)
    f["ram_diff_5s"] = df["ram_pct"].diff(5)
    # etat thermique courant (mesurable en direct par l'application)
    for c in df.attrs.get("power_cols", []):          # puissance : source directe de la chaleur
        f[c + "_m5"] = df[c].rolling(5).mean()
        f[c + "_m15"] = df[c].rolling(15).mean()
    f["temp_now"] = df["temp_c"]
    f["temp_diff_5s"] = df["temp_c"].diff(5)
    f["temp_diff_15s"] = df["temp_c"].diff(15)
    f["temp_mean_10s"] = df["temp_c"].rolling(10).mean()
    if with_target:                                    # cibles (absentes en temps reel)
        f["y_abs"] = df["temp_c"].shift(-H)            # T(t+H)
        f["y_delta"] = f["y_abs"] - df["temp_c"]       # variation a predire
        # pic de temperature sur les H prochaines secondes (t+1 .. t+H) : cible de risque
        f["y_max"] = df["temp_c"][::-1].rolling(H).max()[::-1].shift(-1)
    return f.dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10, help="Delta t en secondes")
    a = ap.parse_args()
    files = sorted(glob.glob("data/log_*.csv"))
    if not files:
        raise SystemExit("Aucun fichier data/log_*.csv")
    parts = []
    for i, p in enumerate(files):
        s = load_session(p)
        feats = build_features(s, a.horizon)
        feats["session"] = i
        feats.attrs["has_hw"] = any(c.startswith("hw") for c in feats.columns)
        print(f"session {i}: {os.path.basename(p)}  {len(s)} s  ->  {len(feats)} lignes  "
              f"| T min/moy/max = {s.temp_c.min():.0f}/{s.temp_c.mean():.0f}/{s.temp_c.max():.0f} C")
        parts.append(feats)
    if any(p.attrs.get("has_hw") for p in parts):          # garder seulement les sessions riches
        common = set.intersection(*[set(p.columns) for p in parts if p.attrs.get("has_hw")])
        skipped = sum(1 for p in parts if not p.attrs.get("has_hw") and len(p))
        parts = [p[sorted(common)] for p in parts if p.attrs.get("has_hw")]
        if skipped:
            print(f"(!) {skipped} session(s) sans capteurs HWiNFO ignoree(s)")
    ds = pd.concat(parts)
    out = f"data/dataset_H{a.horizon}.csv"
    ds.to_csv(out)
    print(f"\nTotal : {len(ds)} lignes, {ds.shape[1]-3} variables (hors cibles/session) -> {out}")


if __name__ == "__main__":
    main()
