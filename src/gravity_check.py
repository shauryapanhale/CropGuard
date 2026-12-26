import os, glob
import numpy as np, pandas as pd
ROOT = os.path.join("data", "raw", "road_data", "Road Data")
rows = []
for grp in ["Road Anomalies", "Driving Behaviour"]:
    for d in sorted(glob.glob(os.path.join(ROOT, grp, "*")), key=lambda p: int(os.path.basename(p).split(".")[0])):
        t = pd.read_csv(os.path.join(d, "TotalAcceleration.csv"))
        m = t[["x", "y", "z"]].mean()
        s = t[["x", "y", "z"]].std()
        rows.append(dict(folder=os.path.basename(d), mx=m.x, my=m.y, mz=m.z, sx=s.x, sy=s.y, sz=s.z,
                         down=["x", "y", "z"][int(np.argmax(np.abs(m.values)))]))
print(pd.DataFrame(rows).round(2).to_string(index=False))
