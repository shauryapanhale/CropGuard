import os, glob
import numpy as np, pandas as pd

ROOT = os.path.join("data", "raw", "road_data", "Road Data")
W, S = 100, 50
rows = []
for grp in ["Road Anomalies", "Driving Behaviour"]:
    for d in sorted(glob.glob(os.path.join(ROOT, grp, "*")), key=lambda p: int(os.path.basename(p).split(".")[0])):
        a = pd.read_csv(os.path.join(d, "Accelerometer.csv"))[["x","y","z"]].values
        mag = np.sqrt((a**2).sum(1))
        horiz = np.sqrt(a[:,0]**2 + a[:,1]**2)
        pk, hp = [], []
        for i in range(0, len(mag)-W+1, S):
            pk.append(mag[i:i+W].max()); hp.append(horiz[i:i+W].max())
        pk, hp = np.array(pk), np.array(hp)
        rows.append(dict(folder=os.path.basename(d), win=len(pk),
            p50=np.percentile(pk,50), p90=np.percentile(pk,90), p99=np.percentile(pk,99), mx=pk.max(),
            f_gt3=(pk>3).mean(), f_gt5=(pk>5).mean(), f_gt8=(pk>8).mean(), h_p90=np.percentile(hp,90), h_mx=hp.max()))
df = pd.DataFrame(rows).round(2)
df.to_csv(os.path.join("outputs", "window_peaks.csv"), index=False)
print(df.to_string(index=False))
