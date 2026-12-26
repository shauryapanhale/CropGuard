import os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join("data", "raw", "road_data", "Road Data")
rows = []
for grp in ["Road Anomalies", "Driving Behaviour"]:
    for d in sorted(glob.glob(os.path.join(ROOT, grp, "*")), key=lambda p: int(os.path.basename(p).split(".")[0])):
        acc = pd.read_csv(os.path.join(d, "Accelerometer.csv"))
        tot = pd.read_csv(os.path.join(d, "TotalAcceleration.csv"))
        gyr = pd.read_csv(os.path.join(d, "Gyroscope.csv"))
        t = acc["seconds_elapsed"].values
        mag = np.sqrt(acc.x**2 + acc.y**2 + acc.z**2)
        tmag = np.sqrt(tot.x**2 + tot.y**2 + tot.z**2)
        rows.append(dict(group=grp, folder=os.path.basename(d), n=len(acc), dur_s=round(t[-1]-t[0],1),
            hz=round(1/np.median(np.diff(t)),1), acc_mean=round(mag.mean(),3), acc_max=round(mag.max(),2),
            tot_mean=round(tmag.mean(),3), gyro_max=round(np.abs(gyr[["x","y","z"]].values).max(),2)))
df = pd.DataFrame(rows)
os.makedirs("outputs", exist_ok=True)
df.to_csv(os.path.join("outputs", "recording_summary.csv"), index=False)
print(df.to_string(index=False))

picks = [("Road Anomalies", "1. Bump"), ("Road Anomalies", "10. Pothole"), ("Driving Behaviour", "1. Aggressive")]
fig, axs = plt.subplots(3, 1, figsize=(12, 9))
for ax, (g, f) in zip(axs, picks):
    a = pd.read_csv(os.path.join(ROOT, g, f, "Accelerometer.csv"))
    ax.plot(a.seconds_elapsed, a.z, lw=0.6, label="z")
    ax.plot(a.seconds_elapsed, a.x, lw=0.6, label="x")
    ax.plot(a.seconds_elapsed, a.y, lw=0.6, label="y")
    ax.set_title(f"{g} / {f}"); ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join("outputs", "explore.png"), dpi=110)
print("saved outputs/explore.png")
