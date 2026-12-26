import os, glob
import numpy as np, pandas as pd, joblib
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

G = 9.80665
BANDS = [(0.5, 5), (5, 10), (10, 20), (20, 50)]

def angle(u, v):
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

def feats(acc, gyr):
    f = {}
    for p, m in (("acc", acc), ("gyr", gyr)):
        for i, ax in enumerate("xyz"):
            v = m[:, i]
            f[f"{p}_{ax}_mean"] = v.mean(); f[f"{p}_{ax}_std"] = v.std()
            f[f"{p}_{ax}_rms"] = np.sqrt((v**2).mean()); f[f"{p}_{ax}_peak"] = np.abs(v).max()
        mag = np.sqrt((m**2).sum(1))
        f[f"{p}_mag_mean"] = mag.mean(); f[f"{p}_mag_std"] = mag.std()
        f[f"{p}_mag_peak"] = mag.max(); f[f"{p}_mag_min"] = mag.min()
        f[f"{p}_mag_kurt"] = kurtosis(mag); f[f"{p}_mag_skew"] = skew(mag)
        sp = np.abs(np.fft.rfft(mag - mag.mean())) ** 2
        fr = np.fft.rfftfreq(len(mag), d=0.01)
        for lo, hi in BANDS:
            f[f"{p}_band_{lo}_{hi}"] = sp[(fr >= lo) & (fr < hi)].sum()
    g0, g1 = acc[:50].mean(0), acc[-50:].mean(0)
    f["grav_change_deg"] = angle(g0, g1)
    up = g0 / (np.linalg.norm(g0) + 1e-9)
    dev = acc - np.outer(acc @ up, up)
    f["horiz_mean_dev"] = np.linalg.norm(dev.mean(0))
    sm = np.convolve(np.linalg.norm(dev, axis=1), np.ones(25) / 25, mode="valid")
    f["horiz_smooth_peak"] = sm.max()
    f["freefall_frac"] = (np.sqrt((acc**2).sum(1)) < 0.3).mean()
    return f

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
joblib.dump((rf, list(Xs.columns)), os.path.join("models", "rf_synth_v0.joblib"))

pr = rf.predict(Xr[Xs.columns])
res = pd.DataFrame({"folder": names, "pred": pr})
print("== real short bump/pothole windows: predicted class counts ==")
print(pd.crosstab(res.folder, res.pred))
print(res.pred.value_counts())
imp = pd.Series(rf.feature_importances_, index=Xs.columns).sort_values(ascending=False).head(8)
print(imp.round(3))
