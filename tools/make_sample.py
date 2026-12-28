"""
Cree un petit jeu de donnees ANONYMISE (sample_data/) a partir de votre derniere session,
pour que d'autres personnes puissent tester le projet sans votre materiel.
Les noms de processus sont remplaces par app_1, app_2, ...
Usage (depuis la racine du projet) :  python tools/make_sample.py
"""
import glob, os, shutil
import pandas as pd

MAX_ROWS = 1800                                   # 30 minutes a 1 Hz
logs = [p for p in sorted(glob.glob("data/log_*.csv")) if os.path.exists(p.replace("log_", "hw_", 1))]
if not logs:
    raise SystemExit("Aucune session avec fichier hw_ associe dans data/")
src = logs[-1]
df = pd.read_csv(src).head(MAX_ROWS)
names = {}
for j in (1, 2, 3):
    col = f"top{j}_name"
    df[col] = df[col].fillna("").map(lambda n: names.setdefault(n, f"app_{len(names) + 1}") if n else "")
hw = pd.read_csv(src.replace("log_", "hw_", 1))
hw = hw[hw["timestamp"].isin(df["timestamp"])]
os.makedirs("sample_data", exist_ok=True)
df.to_csv("sample_data/log_sample.csv", index=False)
hw.to_csv("sample_data/hw_sample.csv", index=False)
js = src.replace("log_", "hw_", 1).replace(".csv", ".json")
if os.path.exists(js):
    shutil.copy(js, "sample_data/hw_sample.json")
print(f"sample_data/ cree : {len(df)} lignes depuis {os.path.basename(src)} (noms de processus anonymises)")
