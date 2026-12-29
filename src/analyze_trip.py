import os, sys, json
import numpy as np, pandas as pd, joblib
from features import feats

W, S = 200, 100
POINTS = {"drop_impact": (25, 100), "rough_road": (4, 40), "hard_brake_turn": (6, 30), "tilt": (10, 30)}
HEAT_C, COLD_C = 35.0, 2.0

def analyze(path):
    try:
        df = pd.read_csv(path)
        columns = "t ax ay az gx gy gz temp".split()
        df = df[columns].astype(float)
    except (KeyError, ValueError, pd.errors.ParserError) as exc:
        raise ValueError("Expected numeric CSV columns: t,ax,ay,az,gx,gy,gz,temp") from exc
    if len(df) < W or not np.isfinite(df.values).all():
        raise ValueError("Need at least 200 rows of finite readings")
    if abs(df.t.iloc[0]) > 1e-6 or not np.allclose(np.diff(df.t), 0.01, atol=1e-5, rtol=0):
        raise ValueError("Start t at zero and use uniform 0.01 second steps")
    t = df["t"].values
    fs = 1.0 / np.median(np.diff(t))
    acc = df[["ax", "ay", "az"]].values
    gyr = df[["gx", "gy", "gz"]].values
    temp = df["temp"].values
    rf, cols = joblib.load(os.path.join("models", "local_v0.joblib"))
    starts = list(range(0, len(df) - W + 1, S))
    X = pd.DataFrame([feats(acc[i:i+W], gyr[i:i+W]) for i in starts])[cols]
    proba = rf.predict_proba(X)
    lab = rf.classes_[proba.argmax(1)]
    conf = proba.max(1)

    events = []
    for i, l, c in zip(starts, lab, conf):
        if l not in POINTS or c < 0.5:
            continue
        t0, t1 = float(t[i]), float(t[i + W - 1])
        pk = float(np.sqrt((acc[i:i+W] ** 2).sum(1)).max())
        if events and events[-1]["label"] == l and t0 <= events[-1]["end_s"]:
            e = events[-1]
            e["end_s"] = t1; e["_c"].append(float(c)); e["peak_g"] = max(e["peak_g"], pk)
        else:
            events.append({"label": str(l), "start_s": t0, "end_s": t1, "peak_g": pk, "_c": [float(c)]})
    for e in events:
        e["confidence"] = round(float(np.mean(e.pop("_c"))), 2)
        e["peak_g"] = round(e["peak_g"], 2)

    heat_s = float((temp > HEAT_C).sum() / fs)
    cold_s = float((temp < COLD_C).sum() / fs)
    risk = 0.0
    for l, (pts, cap) in POINTS.items():
        n = sum(1 for e in events if e["label"] == l)
        risk += min(cap, pts * n)
    risk += min(30.0, heat_s / 60.0 * 2.0) + min(30.0, cold_s / 60.0 * 2.0)
    report = {
        "file": os.path.basename(path), "duration_s": round(float(t[-1] - t[0]), 1),
        "sample_rate_hz": round(float(fs), 1),
        "window_counts": {str(k): int(v) for k, v in pd.Series(lab).value_counts().items()},
        "events": events,
        "temperature": {"min_c": round(float(temp.min()), 1), "max_c": round(float(temp.max()), 1),
                        "seconds_above_35c": round(heat_s, 1), "seconds_below_2c": round(cold_s, 1)},
        "risk_score": round(min(100.0, risk), 1),
        "temp_series": [round(float(x), 1) for x in temp[::int(round(fs))]],
    }
    return report

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    for p in sys.argv[1:]:
        r = analyze(p)
        out = os.path.join("outputs", os.path.splitext(os.path.basename(p))[0] + "_report.json")
        with open(out, "w") as f:
            json.dump(r, f, indent=2)
        print("====", r["file"], "| dur", r["duration_s"], "s | risk", r["risk_score"])
        print("windows:", r["window_counts"])
        print("temp:", r["temperature"])
        print("events:", len(r["events"]))
        for e in r["events"][:12]:
            print("  ", e)
        print("saved", out)


