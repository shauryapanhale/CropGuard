import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
W, T = 200, 2000
tt = np.arange(W) / 100.0
t1k = np.arange(T) / 1000.0
N_PER_CLASS = 500

bank = np.load(os.path.join("data", "processed", "background_bank.npz"))
BA, BG = bank["acc"], bank["gyr"]

def unit(v):
    return v / np.linalg.norm(v)

def rot(axis, ang):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)

def horiz_basis(gv):
    up = unit(gv)
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(up, a))
    e2 = np.cross(up, e1)
    return up, e1, e2

def rand_h(gv):
    up, e1, e2 = horiz_basis(gv)
    th = rng.uniform(0, 2 * np.pi)
    return np.cos(th) * e1 + np.sin(th) * e2

def pick():
    i = rng.integers(len(BA))
    ba, bg = BA[i].astype(float), BG[i].astype(float)
    gv0 = ba.mean(0)
    gv = rot(rand_h(gv0), rng.normal(0, np.radians(5))) @ gv0
    return gv, ba - gv0, bg - bg.mean(0)

def finalize(acc1k, gyr1k, ns, an, gn):
    acc = acc1k.reshape(W, 10, 3).mean(1) + an * ns + rng.normal(0, 0.004, (W, 3))
    gyr = gyr1k.reshape(W, 10, 3).mean(1) + gn * ns + rng.normal(0, 0.003, (W, 3))
    return np.clip(acc, -16, 16), np.clip(gyr, -34, 34)

def const(gv):
    return np.tile(gv, (T, 1)), np.zeros((T, 3))

def gen_idle(gv):
    a, g = const(gv)
    return a, g, rng.uniform(0.08, 0.2)

def gen_normal(gv):
    a, g = const(gv)
    return a, g, rng.uniform(0.8, 1.4)

def gen_rough(gv):
    up = unit(gv)
    acc, gyr = const(gv)
    for _ in range(rng.integers(1, 4)):
        t0 = rng.uniform(0.1, 1.8)
        m = t1k >= t0
        tr = t1k[m] - t0
        A = float(np.exp(rng.uniform(np.log(0.12), np.log(3.0)))) * rng.choice([-1, 1])
        env = np.exp(-tr / rng.uniform(0.04, 0.12)) * np.sin(2 * np.pi * rng.uniform(8, 20) * tr)
        acc[m] += np.outer(A * env, up) + np.outer(rng.uniform(0.1, 0.3) * A * env, rand_h(gv))
        gyr[m] += np.outer(rng.uniform(0.2, 1.0) * env, rand_h(gv))
    return acc, gyr, rng.uniform(1.0, 1.8)

def gen_brake(gv):
    t0, dur = rng.uniform(0.2, 0.9), rng.uniform(0.5, 1.2)
    x = np.clip((t1k - t0) / dur, 0, 1)
    env = np.sin(np.pi * x) ** 2
    h = rand_h(gv)
    acc = gv + np.outer(rng.uniform(0.25, 0.8) * env, h)
    up = unit(gv)
    if rng.random() < 0.5:
        gyr = np.outer(rng.uniform(0.2, 0.8) * rng.choice([-1, 1]) * env, up)
    else:
        gyr = np.outer(rng.uniform(0.05, 0.15) * env, np.cross(up, h))
    return acc, gyr, rng.uniform(1.0, 1.5)

def gen_drop(gv):
    t0 = rng.uniform(0.3, 0.9)
    h = rng.uniform(0.05, 1.2)
    ti = t0 + np.sqrt(2 * h / 9.81)
    gv2 = rot(rand_h(gv), rng.uniform(0, np.pi / 2)) @ gv
    up2 = unit(gv2)
    acc = np.where((t1k < t0)[:, None], gv, np.where((t1k < ti)[:, None], 0.03 * gv, gv2))
    gyr = np.zeros((T, 3))
    gyr[(t1k >= t0) & (t1k < ti)] = rng.normal(0, 1.5, 3)
    P = rng.uniform(4, 16)
    dur = rng.uniform(0.003, 0.010)
    m = (t1k >= ti) & (t1k < ti + dur)
    pulse = np.sin(np.pi * (t1k[m] - ti) / dur)
    acc[m] += np.outer(P * pulse, up2) + np.outer(rng.uniform(0.2, 0.5) * P * pulse, rand_h(gv2))
    m2 = t1k >= ti + dur
    tr = t1k[m2] - ti - dur
    ring = np.exp(-tr / rng.uniform(0.02, 0.06)) * np.sin(2 * np.pi * rng.uniform(25, 80) * tr)
    acc[m2] += np.outer(0.3 * P * rng.uniform(0.5, 1.0) * ring, up2)
    m3 = t1k >= ti
    gyr[m3] += np.outer(np.exp(-(t1k[m3] - ti) / 0.05), rng.normal(0, 4, 3))
    ns = np.where(tt < t0, 0.7, np.where(tt < ti, 0.1, 0.2))[:, None]
    return acc, gyr, ns

def gen_tilt(gv):
    t0, d = rng.uniform(0.2, 0.8), rng.uniform(0.3, 1.2)
    th = np.radians(rng.uniform(25, 90))
    ax = rand_h(gv)
    x = np.clip((t1k - t0) / d, 0, 1)
    s = 3 * x**2 - 2 * x**3
    ds = np.where((x > 0) & (x < 1), (6 * x - 6 * x**2) / d, 0.0)
    a = th * s
    acc = (gv * np.cos(a)[:, None] + np.cross(ax, gv) * np.sin(a)[:, None]
           + ax * np.dot(ax, gv) * (1 - np.cos(a))[:, None])
    gyr = np.outer(th * ds, ax)
    acc += np.outer(rng.uniform(0.03, 0.12) * ds / ds.max(), rand_h(gv))
    ns = np.where(tt < t0 + d, 0.5, 0.25)[:, None]
    return acc, gyr, ns

GENS = {"idle": gen_idle, "normal_road": gen_normal, "rough_road": gen_rough,
        "hard_brake_turn": gen_brake, "drop_impact": gen_drop, "tilt": gen_tilt}

A_all, G_all, L_all = [], [], []
for label, fn in GENS.items():
    for _ in range(N_PER_CLASS):
        gv, an, gn = pick()
        a1, g1, ns = fn(gv)
        a, g = finalize(a1, g1, ns, an, gn)
        A_all.append(a); G_all.append(g); L_all.append(label)

A_all = np.array(A_all, dtype=np.float32)
G_all = np.array(G_all, dtype=np.float32)
L_all = np.array(L_all)
np.savez_compressed(os.path.join("data", "processed", "synthetic_windows.npz"), acc=A_all, gyr=G_all, label=L_all)

mag = np.sqrt((A_all.astype(float) ** 2).sum(2))
gm = np.sqrt((G_all.astype(float) ** 2).sum(2))
print("saved", A_all.shape)
print("class            n   acc_peak_g  acc_min_g  acc_std_g  gyr_peak")
for c in GENS:
    m = L_all == c
    print(f"{c:<16}{m.sum():>4}  {mag[m].max(1).mean():>9.2f}  {mag[m].min(1).mean():>9.2f}  {mag[m].std(1).mean():>9.3f}  {gm[m].max(1).mean():>8.2f}")

fig, axs = plt.subplots(2, 3, figsize=(15, 7))
for ax, c in zip(axs.ravel(), GENS):
    i = np.where(L_all == c)[0][0]
    for k, nm in enumerate("xyz"):
        ax.plot(tt, A_all[i][:, k], lw=0.8, label=nm)
    ax.set_title(c); ax.set_xlabel("s"); ax.set_ylabel("g"); ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join("outputs", "synthetic_examples.png"), dpi=110)
print("saved outputs/synthetic_examples.png")

