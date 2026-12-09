"""The author's k-means-free variant: centers moved by random vectors scaled by a damped oscillator,
labels = nearest center at every step, final labels from each element's label Markov chain.
Compared with the random start itself, k-means from the same start, and a data-driven random search."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, time, numpy as np, faiss
sys.path.insert(0, ROOT)
from sklearn.metrics import adjusted_rand_score as ari
from kmeans_accel import datasets
from experiments.oscillator_markov import markov_full, random_centers

def nearest(X32, C):
    idx = faiss.IndexFlatL2(X32.shape[1]); idx.add(np.ascontiguousarray(C, dtype=np.float32))
    D, I = idx.search(X32, 1); return I[:, 0].astype(np.int64), D[:, 0]

def sse(X, L, k):
    cnt = np.bincount(L, minlength=k); S = np.zeros((k, X.shape[1])); np.add.at(S, L, X)
    G = S / np.maximum(cnt, 1)[:, None]
    return float(((X - G[L]) ** 2).sum())

def osc(t, zeta=0.3, omega=0.3):
    return np.exp(-zeta * omega * t) * np.cos(omega * np.sqrt(1 - zeta ** 2) * t)

def random_walk(X, X32, C0, sigma, rng, accept=False, max_t=2000, tol=1e-3):
    """C_t = C_{t-1} + sigma * h(t) * xi_t. accept=True keeps a move only if the SSE (to the centers) falls."""
    C = C0.copy(); L, D = nearest(X32, C); E = float(D.sum())
    L0 = L.copy(); ev_i, ev_t, ev_to = [], [], []
    t = 0
    while t < max_t:
        t += 1
        h = osc(t)
        if abs(h) < tol and np.exp(-0.09 * t) < tol:
            break
        Cn = C + sigma * h * rng.standard_normal(C.shape)
        Ln, Dn = nearest(X32, Cn)
        if accept and float(Dn.sum()) > E:
            Ln = L
        else:
            C, E = Cn, float(Dn.sum())
        mv = np.flatnonzero(Ln != L)
        if len(mv):
            ev_i.append(mv.astype(np.int32)); ev_t.append(np.full(len(mv), t, np.int32)); ev_to.append(Ln[mv].astype(np.int16))
        L = Ln
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dt)
    Lm = markov_full(L0, cat(ev_i, np.int32), cat(ev_t, np.int32), cat(ev_to, np.int16), t)
    return L, Lm, t

def kmeans(X, X32, C0, max_it=1000):
    C = C0.copy(); L = None
    for it in range(max_it):
        Ln, _ = nearest(X32, C)
        if L is not None and (Ln == L).all(): break
        L = Ln; cnt = np.bincount(L, minlength=len(C)); S = np.zeros_like(C); np.add.at(S, L, X)
        m = cnt > 0; C[m] = S[m] / cnt[m, None]
    return L, it

X, y, _ = datasets.gmm(50_000, 8, 20, sep=1.5, seed=3)
X = np.ascontiguousarray(X, dtype=np.float64); X32 = X.astype(np.float32); k = 20
std = float(X.std(0).mean())
print(f"data 50,000 x 8, k = 20 (GMM, sep 1.5); per-dimension std {std:.2f}")
rows = []
for seed in range(3):
    C0 = random_centers(X, k, seed); rng = np.random.default_rng(100 + seed)
    L0, _ = nearest(X32, C0)
    rows.append(("random start (no step)", seed, sse(X, L0, k), ari(y, L0), 0))
    Lk, it = kmeans(X, X32, C0); rows.append(("k-means from the same start", seed, sse(X, Lk, k), ari(y, Lk), it))
    for s in (0.1, 0.3, 1.0):
        L, Lm, T = random_walk(X, X32, C0, s * std, rng)
        rows.append((f"random vectors x h(t), sigma {s} std: last labels", seed, sse(X, L, k), ari(y, L), T))
        rows.append((f"random vectors x h(t), sigma {s} std: Markov chain", seed, sse(X, Lm, k), ari(y, Lm), T))
    L, Lm, T = random_walk(X, X32, C0, 0.3 * std, rng, accept=True)
    rows.append(("random vectors, kept only if SSE falls: Markov chain", seed, sse(X, Lm, k), ari(y, Lm), T))
import pandas as pd
df = pd.DataFrame(rows, columns=["method", "seed", "sse", "ari", "steps"])
best = df[df.method.str.startswith("k-means")].set_index("seed").sse
df["sse_vs_kmeans"] = df.sse / df.seed.map(best) - 1
print(df.groupby("method", sort=False)[["sse_vs_kmeans", "ari", "steps"]].mean().round(3).to_string())
