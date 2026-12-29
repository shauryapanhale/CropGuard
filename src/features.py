import numpy as np
from scipy.stats import kurtosis, skew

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
        f[f"{p}_mag_kurt"] = kurtosis(mag) if np.ptp(mag) > 1e-12 else 0.0; f[f"{p}_mag_skew"] = skew(mag) if np.ptp(mag) > 1e-12 else 0.0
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
