"""
Moteur temps reel du projet : sources de donnees (capteurs ou rejeu), variables glissantes,
prevision T(t+H) (A : modele fige / B : apprentissage continu), classe de risque.
Utilise EXACTEMENT les memes variables que l'entrainement (features.build_features).
"""
import glob, json, os, time
from collections import deque
from datetime import datetime
import joblib, numpy as np, pandas as pd
import features as F

MIN_BUFFER = 65                       # secondes d'historique necessaires (fenetre max = 60 s)
RISK_FALLBACK = (70.0, 85.0)          # seuils si aucun modele de risque n'est disponible


class LiveSource:
    """Lecture reelle : psutil + HWiNFO (memoire partagee)."""
    name = "Direct (capteurs)"

    def __init__(self):
        import psutil
        import collector as col
        import hwinfo_reader
        self.ps, self.col, self.hw = psutil, col, hwinfo_reader
        self.ncpu = psutil.cpu_count()
        psutil.cpu_percent(None); psutil.cpu_percent(None, percpu=True)
        col.top_processes(3, self.ncpu)
        self.prev_io, self.prev_t = psutil.disk_io_counters(), time.time()

    def read(self):
        ps, now = self.ps, time.time()
        per = ps.cpu_percent(None, percpu=True)
        io = ps.disk_io_counters(); dt = max(now - self.prev_t, 1e-6)
        rd = (io.read_bytes - self.prev_io.read_bytes) / dt / 1e6
        wr = (io.write_bytes - self.prev_io.write_bytes) / dt / 1e6
        self.prev_io, self.prev_t = io, now
        tops = self.col.top_processes(3, self.ncpu)
        temp, _src = self.col.read_temp()
        bat, freq = ps.sensors_battery(), ps.cpu_freq()
        row = {"ts": datetime.now(), "cpu_pct": sum(per) / len(per), "cpu_max_core": max(per),
               "cpu_freq_mhz": freq.current if freq else np.nan, "ram_pct": ps.virtual_memory().percent,
               "disk_read_mb_s": rd, "disk_write_mb_s": wr, "n_procs": len(ps.pids()),
               "top1_cpu": tops[0][0] if len(tops) > 0 else 0, "top2_cpu": tops[1][0] if len(tops) > 1 else 0,
               "top3_cpu": tops[2][0] if len(tops) > 2 else 0,
               "on_battery": int(bool(bat and not bat.power_plugged)), "temp_c": temp,
               "tops": [(n, c) for c, n in tops]}
        items = self.hw.read_all((3, 5, 6)) if self.hw else None
        for it in items or []:
            row[it["key"]] = it["value"]
        return row


class ReplaySource:
    """Rejeu d'un enregistrement data/log_*.csv (+ hw_*.csv) : utile pour tester et pour la demo."""
    def __init__(self, log_path):
        self.name = f"Rejeu : {os.path.basename(log_path)}"
        df = pd.read_csv(log_path)
        hw = os.path.join(os.path.dirname(log_path), os.path.basename(log_path).replace("log_", "hw_", 1))
        if os.path.exists(hw):
            df = df.merge(pd.read_csv(hw), on="timestamp", how="left")
        self.rows, self.i = df.to_dict("records"), 0

    def read(self):
        r = dict(self.rows[self.i]); self.i = (self.i + 1) % len(self.rows)
        r["ts"] = datetime.now()
        r["tops"] = [(str(r.get(f"top{j}_name", "") or ""), float(r.get(f"top{j}_cpu", 0) or 0))
                     for j in (1, 2, 3)]
        return r


def _power_cols():
    files = sorted(glob.glob("data/hw_*.json"))
    if not files:
        return []
    meta = json.load(open(files[-1], encoding="utf-8"))
    return [k for k, v in meta.items() if v.get("type") == "POWER"]


def _load(path):
    return joblib.load(path) if os.path.exists(path) else None


class Engine:
    def __init__(self, source, mode="B", H=10, models_dir="models"):
        self.source, self.mode, self.H = source, mode, H
        self.off = _load(f"{models_dir}/best_offline_H{H}.joblib")
        self.onl = _load(f"{models_dir}/online_sgd_H{H}.joblib")
        self.risk = _load(f"{models_dir}/best_risk_H{H}.joblib")
        need = self.off if mode == "A" else self.onl
        if need is None:
            raise FileNotFoundError("Modele introuvable : lancez d'abord train_offline.py / train_online.py")
        self.power_cols = _power_cols()
        self.buf = deque(maxlen=200)
        self.temps, self.pending, self.pred_for = [], [], {}
        self.hist = []                                  # historique affiche (graphique)
        self.err_model, self.err_naive = deque(maxlen=120), deque(maxlen=120)
        self.n_updates, self.infer_ms, self.missing = 0, 0.0, 0

    @property
    def model_name(self):
        return ("SGDRegressor - apprentissage continu (partial_fit)" if self.mode == "B"
                else f"{self.off['name']} - modele fige")

    def _frame(self):
        df = pd.DataFrame(list(self.buf))
        keep = [c for c in df.columns if c in F.BASE or c == "temp_c" or c.startswith("hw")]
        df = df[keep].apply(pd.to_numeric, errors="coerce").ffill().dropna(axis=1, how="all")
        df.attrs["power_cols"] = [c for c in self.power_cols if c in df.columns]
        return df

    def step(self):
        row = self.source.read()
        st = {"row": row, "ready": False, "warmup": 0.0, "error": None, "tops": row.get("tops", [])}
        temp = row.get("temp_c")
        if temp is None or (isinstance(temp, float) and np.isnan(temp)):
            st["error"] = "Temperature illisible : lancez HWiNFO (Sensors-only + Shared Memory)."
            return st
        self.buf.append(row)
        self.temps.append(float(temp))
        idx = len(self.temps) - 1
        if len(self.buf) < MIN_BUFFER:
            st["warmup"] = len(self.buf) / MIN_BUFFER
            return st
        f = F.build_features(self._frame(), self.H, with_target=False)
        if f.empty:
            st["warmup"] = 0.95
            return st
        last = f.iloc[[-1]]
        t0 = time.perf_counter()
        if self.mode == "A":
            feats = self.off["features"]
            self.missing = sum(c not in last.columns for c in feats)
            delta = float(self.off["model"].predict(last.reindex(columns=feats, fill_value=0.0))[0])
            xs = None
        else:
            feats = self.onl["features"]
            self.missing = sum(c not in last.columns for c in feats)
            xs = np.clip(self.onl["scaler"].transform(last.reindex(columns=feats, fill_value=0.0).values),
                         -self.onl["clip"], self.onl["clip"])
            delta = float(self.onl["model"].predict(xs)[0])
        self.infer_ms = (time.perf_counter() - t0) * 1000
        pred = temp + delta
        self.pred_for[idx + self.H] = pred

        # --- risque
        if self.risk:
            rf = self.risk["features"]
            Xr = last.reindex(columns=rf, fill_value=0.0)
            c = int(self.risk["model"].predict(Xr)[0])
            names = self.risk["classes"]
            thr = (self.risk["thr_moderate"], self.risk["thr_critical"])
        else:
            thr = RISK_FALLBACK; names = ["Normal", "Modere", "Critique"]
            c = 2 if pred >= thr[1] else 1 if pred >= thr[0] else 0

        # --- apprentissage continu : une etiquette T(t+H) devient connue H secondes plus tard
        if self.mode == "B":
            self.pending.append((idx, xs[0]))
            ready = [(i, x) for i, x in self.pending if i + self.H <= idx]
            if ready:
                self.pending = [(i, x) for i, x in self.pending if i + self.H > idx]
                Xb = np.array([x for _, x in ready])
                yb = np.array([self.temps[i + self.H] - self.temps[i] for i, _ in ready])
                self.onl["model"].partial_fit(Xb, yb)
                self.n_updates += len(ready)

        # --- erreur reelle des previsions faites il y a H secondes
        if idx in self.pred_for:
            self.err_model.append(abs(self.temps[idx] - self.pred_for.pop(idx)))
            self.err_naive.append(abs(self.temps[idx] - self.temps[idx - self.H]))

        st.update(ready=True, temp=float(temp), pred=pred, delta=delta, risk=c, risk_name=names[c],
                  thr=thr, cpu=float(row["cpu_pct"]), ram=float(row["ram_pct"]))
        self.hist.append({"ts": row["ts"], "temp": float(temp), "pred": pred, "cpu": float(row["cpu_pct"])})
        self.hist = self.hist[-600:]
        return st

    def stats(self):
        return {"mae_model": float(np.mean(self.err_model)) if self.err_model else None,
                "mae_naive": float(np.mean(self.err_naive)) if self.err_naive else None,
                "n_updates": self.n_updates, "infer_ms": self.infer_ms, "missing": self.missing}
