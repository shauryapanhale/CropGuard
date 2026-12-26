import os
import numpy as np, pandas as pd

G = 9.80665
ROOT = os.path.join("data", "raw", "road_data", "Road Data")
rng = np.random.default_rng(7)

def export(folder, out, heat):
    t = pd.read_csv(os.path.join(ROOT, folder, "TotalAcceleration.csv"))[["x", "y", "z"]].values / G
    g = pd.read_csv(os.path.join(ROOT, folder, "Gyroscope.csv"))[["x", "y", "z"]].values
    n = min(len(t), len(g), 12000)
    ts = np.arange(n) / 100.0
    temp = 27.0 + rng.normal(0, 0.05, n)
    if heat:
        ramp = np.clip((ts - 60) / 30.0, 0, 1)
        temp = temp + ramp * 14.0
    df = pd.DataFrame({"t": ts.round(2), "ax": t[:n, 0], "ay": t[:n, 1], "az": t[:n, 2],
                       "gx": g[:n, 0], "gy": g[:n, 1], "gz": g[:n, 2], "temp": temp.round(2)})
    df.round(5).to_csv(out, index=False)
    print(out, df.shape, "dur_s:", ts[-1])

export(os.path.join("Road Anomalies", "9. Bump"), os.path.join("data", "trips", "trip_real_bump9.csv"), False)
export(os.path.join("Driving Behaviour", "3. Standard"), os.path.join("data", "trips", "trip_real_standard3_heat.csv"), True)
