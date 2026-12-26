import os, glob
import numpy as np, pandas as pd

ROOT = os.path.join("data", "raw", "road_data", "Road Data")
W, S, G = 200, 100, 9.80665
EXCLUDE = {"2. Aggressive", "6. Slow"}
acc_list, gyr_list, src = [], [], []
for grp in ["Road Anomalies", "Driving Behaviour"]:
    for d in sorted(glob.glob(os.path.join(ROOT, grp, "*")), key=lambda p: int(os.path.basename(p).split(".")[0])):
        name = os.path.basename(d)
        if name in EXCLUDE:
            continue
        kind = name.split(". ")[1]
        t = pd.read_csv(os.path.join(d, "TotalAcceleration.csv"))
        a = pd.read_csv(os.path.join(d, "Accelerometer.csv"))
        g = pd.read_csv(os.path.join(d, "Gyroscope.csv"))
        n = min(len(t), len(a), len(g))
        T = t[["x", "y", "z"]].values[:n] / G
        A = a[["x", "y", "z"]].values[:n]
        Gy = g[["x", "y", "z"]].values[:n]
        dur = n / 100.0
        if grp == "Road Anomalies" and dur <= 8:
            continue
        for i in range(0, n - W + 1, S):
            wa = A[i:i+W]
            pk = np.sqrt((wa**2).sum(1)).max()
            hp = np.sqrt(wa[:, 0]**2 + wa[:, 1]**2).max()
            if pk >= 5 or hp >= 5:
                continue
            acc_list.append(T[i:i+W]); gyr_list.append(Gy[i:i+W]); src.append(name)

acc = np.array(acc_list, dtype=np.float32)
gyr = np.array(gyr_list, dtype=np.float32)
np.savez_compressed(os.path.join("data", "processed", "background_bank.npz"), acc=acc, gyr=gyr, src=np.array(src))
print("windows:", acc.shape, gyr.shape)
print("acc_mag_mean(g):", round(float(np.sqrt((acc**2).sum(2)).mean()), 3))
print("acc_std_per_axis(g):", acc.reshape(-1, 3).std(0).round(3))
print("gyr_std_per_axis(rad/s):", gyr.reshape(-1, 3).std(0).round(3))
print(pd.Series(src).value_counts().sort_index().to_string())
