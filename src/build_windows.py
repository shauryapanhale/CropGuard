import os, glob
import numpy as np, pandas as pd
from scipy.stats import kurtosis, skew

ROOT = os.path.join("data", "raw", "road_data", "Road Data")
W, S, G = 100, 50, 9.80665
BANDS = [(0.5, 5), (5, 10), (10, 20), (20, 50)]

def feats(prefix, m):
    out = {}
    for i, ax in enumerate(["x", "y", "z"]):
        v = m[:, i]
        out[f"{prefix}_{ax}_mean"] = v.mean()
        out[f"{prefix}_{ax}_std"] = v.std()
        out[f"{prefix}_{ax}_rms"] = np.sqrt((v**2).mean())
        out[f"{prefix}_{ax}_peak"] = np.abs(v).max()
    mag = np.sqrt((m**2).sum(1))
    out[f"{prefix}_mag_mean"] = mag.mean()
    out[f"{prefix}_mag_std"] = mag.std()
    out[f"{prefix}_mag_peak"] = mag.max()
    out[f"{prefix}_mag_kurt"] = kurtosis(mag)
    out[f"{prefix}_mag_skew"] = skew(mag)
    sp = np.abs(np.fft.rfft(mag - mag.mean())) ** 2
    fr = np.fft.rfftfreq(len(mag), d=0.01)
    for lo, hi in BANDS:
        out[f"{prefix}_band_{lo}_{hi}"] = sp[(fr >= lo) & (fr < hi)].sum()
    return out

rows = []
for grp in ["Road Anomalies", "Driving Behaviour"]:
    for d in sorted(glob.glob(os.path.join(ROOT, grp, "*")), key=lambda p: int(os.path.basename(p).split(".")[0])):
        name = os.path.basename(d)
        kind = name.split(". ")[1]
        a = pd.read_csv(os.path.join(d, "Accelerometer.csv"))
        g = pd.read_csv(os.path.join(d, "Gyroscope.csv"))
        n = min(len(a), len(g))
        A = a[["x", "y", "z"]].values[:n]
        Gy = g[["x", "y", "z"]].values[:n]
        dur = n / 100.0
        for i in range(0, n - W + 1, S):
            wa, wg = A[i:i+W], Gy[i:i+W]
            pk = np.sqrt((wa**2).sum(1)).max()
            hp = np.sqrt(wa[:, 0]**2 + wa[:, 1]**2).max()
            if grp == "Road Anomalies":
                if kind in ("Bump", "Pothole"):
                    label = kind.lower() if (dur <= 8 or pk >= 5) else "normal_road"
            else:
                label = "hard_brake_turn" if (kind == "Aggressive" and hp >= 5) else "normal_road"
            r = dict(folder=name, source="public_road", label=label, t_start=i / 100.0)
            r.update(feats("acc", wa / G))
            r.update(feats("gyr", wg))
            rows.append(r)

df = pd.DataFrame(rows)
os.makedirs(os.path.join("data", "processed"), exist_ok=True)
df.to_csv(os.path.join("data", "processed", "public_road_windows.csv"), index=False)
print("shape:", df.shape)
print(df.groupby("label").size())
print(pd.crosstab(df.folder, df.label))
