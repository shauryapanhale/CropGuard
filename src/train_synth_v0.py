import os, glob
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

G = 9.80665
from features import feats

d = np.load(os.path.join("data", "processed", "synthetic_windows.npz"))
Xs = pd.DataFrame([feats(a.astype(float), g.astype(float)) for a, g in zip(d["acc"], d["gyr"])])
ys = d["label"]

ROOT = os.path.join("data", "raw", "road_data", "Road Data", "Road Anomalies")
rows, names = [], []
for fd in sorted(glob.glob(os.path.join(ROOT, "*")), key=lambda p: int(os.path.basename(p).split(".")[0])):
    nm = os.path.basename(fd)
    t = pd.read_csv(os.path.join(fd, "TotalAcceleration.csv"))[["x", "y", "z"]].values / G
    g = pd.read_csv(os.path.join(fd, "Gyroscope.csv"))[["x", "y", "z"]].values
    n = min(len(t), len(g))
    if n / 100.0 > 8:
        continue
    for i in range(0, n - 200 + 1, 100):
        rows.append(feats(t[i:i+200], g[i:i+200])); names.append(nm)
Xr = pd.DataFrame(rows)

Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.25, random_state=1, stratify=ys)
rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(Xtr, ytr)
print("== synthetic hold-out (optimistic by design) ==")
print(classification_report(yte, rf.predict(Xte), digits=3))
os.makedirs("models", exist_ok=True)
joblib.dump((rf, list(Xs.columns)), os.path.join("models", "local_v0.joblib"))

if Xr.empty:
    print("Skipping optional road check: no short raw recordings found.")
else:
    predictions = rf.predict(Xr[Xs.columns])
    print(pd.crosstab(pd.Series(names, name="folder"), predictions))
