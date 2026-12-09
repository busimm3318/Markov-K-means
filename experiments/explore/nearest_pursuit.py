"""The author's variant: no centroids; each center steps toward its nearest element, the step scaled by a damped
oscillator; labels = nearest center at every step; final labels from each element's label Markov chain."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, numpy as np, faiss, pandas as pd
sys.path.insert(0, ROOT)
from sklearn.metrics import adjusted_rand_score as ari
from kmeans_accel import datasets
from experiments.oscillator_markov import markov_full, random_centers

def nearest(X32, C):
    idx = faiss.IndexFlatL2(X32.shape[1]); idx.add(np.ascontiguousarray(C, dtype=np.float32))
    return idx.search(X32, 1)[1][:, 0].astype(np.int64)

def sse(X, L, k):
    cnt = np.bincount(L, minlength=k); S = np.zeros((k, X.shape[1])); np.add.at(S, L, X)
    return float(((X - (S / np.maximum(cnt, 1)[:, None])[L]) ** 2).sum())

def h_settle(t, A=0.5, z=0.3, w=0.3):      # overshoot, settle to the full step (1)
    return 1 + A * np.exp(-z * w * t) * np.cos(w * np.sqrt(1 - z * z) * t)

def h_decay(t, z=0.3, w=0.3):              # overshoot, settle to no step (0)
    return np.exp(-z * w * t) * np.cos(w * np.sqrt(1 - z * z) * t)

def pursuit(X, X32, data_index, C0, h, T=77):
    C = C0.copy(); L = nearest(X32, C); L0 = L.copy(); ev_i, ev_t, ev_to = [], [], []
    travelled = np.zeros(len(C))
    for t in range(1, T + 1):
        D, I = data_index.search(np.ascontiguousarray(C, dtype=np.float32), 2)
        nn = np.where(D[:, 0] > 1e-12, I[:, 0], I[:, 1])       # the nearest element other than the one it sits on
        step = h(t) * (X[nn] - C)
        travelled += np.sqrt((step ** 2).sum(1))
        C = C + step
        Ln = nearest(X32, C)
        mv = np.flatnonzero(Ln != L)
        if len(mv):
            ev_i.append(mv.astype(np.int32)); ev_t.append(np.full(len(mv), t, np.int32)); ev_to.append(Ln[mv].astype(np.int16))
        L = Ln
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dt)
    Lm = markov_full(L0, cat(ev_i, np.int32), cat(ev_t, np.int32), cat(ev_to, np.int16), T)
    net = np.sqrt(((C - C0) ** 2).sum(1))
    return L, Lm, float(net.mean()), float(travelled.mean())

def kmeans(X, X32, C0):
    C = C0.copy(); L = None
    for it in range(1000):
        Ln = nearest(X32, C)
        if L is not None and (Ln == L).all(): break
        L = Ln; cnt = np.bincount(L, minlength=len(C)); S = np.zeros_like(C); np.add.at(S, L, X)
        m = cnt > 0; C[m] = S[m] / cnt[m, None]
    return L, float(np.sqrt(((C - C0) ** 2).sum(1)).mean())

X, y, _ = datasets.gmm(50_000, 8, 20, sep=1.5, seed=3)
X = np.ascontiguousarray(X, dtype=np.float64); X32 = X.astype(np.float32); k = 20
data_index = faiss.IndexFlatL2(8); data_index.add(X32)
if __name__ == '__main__':
    rows = []
    for seed in range(3):
        C0 = random_centers(X, k, seed); L0 = nearest(X32, C0)
        rows.append(("random start (no step)", sse(X, L0, k), ari(y, L0), 0.0, 0.0))
        Lk, net = kmeans(X, X32, C0); rows.append(("k-means from the same start", sse(X, Lk, k), ari(y, Lk), net, np.nan))
        for name, h in (("h settles to 1", h_settle), ("h decays to 0", h_decay)):
            L, Lm, net, trav = pursuit(X, X32, data_index, C0, h)
            rows.append((f"toward nearest element, {name}: last labels", sse(X, L, k), ari(y, L), net, trav))
            rows.append((f"toward nearest element, {name}: Markov chain", sse(X, Lm, k), ari(y, Lm), net, trav))
    df = pd.DataFrame(rows, columns=["method", "sse", "ari", "net_move", "path_length"])
    df["seed"] = np.repeat(range(3), len(rows) // 3)
    km = df[df.method.str.startswith("k-means")].set_index("seed").sse
    df["sse_vs_kmeans"] = df.sse / df.seed.map(km) - 1
    print(f"per-dimension std of the data {X.std(0).mean():.2f}; typical nearest-neighbour distance "
          f"{np.sqrt(data_index.search(X32[:2000], 2)[0][:, 1]).mean():.3f}")
    print(df.groupby("method", sort=False)[["sse_vs_kmeans", "ari", "net_move", "path_length"]].mean().round(3).to_string())

    # a data-driven cousin without centroids: step toward ONE random element of the center's own cluster
    def member_pursuit(X, X32, C0, h, rng, T=77):
        C = C0.copy(); L = nearest(X32, C); L0 = L.copy(); ev_i, ev_t, ev_to = [], [], []
        order = np.argsort(L, kind="stable")
        for t in range(1, T + 1):
            cnt = np.bincount(L, minlength=len(C)); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            pick = np.where(cnt > 0, order[np.minimum(start + (rng.random(len(C)) * np.maximum(cnt, 1)).astype(int), len(X) - 1)], -1)
            tgt = np.where(pick[:, None] >= 0, X[np.maximum(pick, 0)], C)
            C = C + h(t) * (tgt - C)
            Ln = nearest(X32, C)
            mv = np.flatnonzero(Ln != L)
            if len(mv):
                ev_i.append(mv.astype(np.int32)); ev_t.append(np.full(len(mv), t, np.int32)); ev_to.append(Ln[mv].astype(np.int16))
            L = Ln; order = np.argsort(L, kind="stable")
        cat = lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dt)
        return L, markov_full(L0, cat(ev_i, np.int32), cat(ev_t, np.int32), cat(ev_to, np.int16), T)

    rows = []
    for seed in range(3):
        C0 = random_centers(X, k, seed); rng = np.random.default_rng(seed)
        Lk, _ = kmeans(X, X32, C0); base = sse(X, Lk, k)
        for name, h in (("h settles to 1", h_settle), ("h decays to 0", h_decay)):
            L, Lm = member_pursuit(X, X32, C0, h, rng)
            rows.append((f"toward a random member, {name}: last labels", sse(X, L, k) / base - 1, ari(y, L)))
            rows.append((f"toward a random member, {name}: Markov chain", sse(X, Lm, k) / base - 1, ari(y, Lm)))
    print(pd.DataFrame(rows, columns=["method", "sse_vs_kmeans", "ari"]).groupby("method", sort=False).mean().round(3).to_string())

