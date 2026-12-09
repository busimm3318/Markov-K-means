"""The author's variant with a no-return rule: each center steps toward the nearest element it has not
gone to before (its own visited list), the step scaled by a damped oscillator; labels = nearest center
at every step; final labels from each element's label Markov chain."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, numpy as np, faiss, pandas as pd
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from nearest_pursuit import nearest, sse, h_settle, h_decay, kmeans, X, X32, y, k, data_index   # same data and helpers
from sklearn.metrics import adjusted_rand_score as ari
from experiments.oscillator_markov import markov_full, random_centers

def tabu_pursuit(C0, h, T, shared=False):
    """shared=False: a center never goes back to an element it went to; shared=True: no element is gone to twice
    by any center."""
    C = C0.copy(); L = nearest(X32, C); L0 = L.copy(); ev_i, ev_t, ev_to = [], [], []
    visited = [set() for _ in range(len(C))]
    taken = set()
    path = np.zeros(len(C))
    for t in range(1, T + 1):
        m = (len(taken) if shared else max(len(v) for v in visited)) + 4
        D, I = data_index.search(np.ascontiguousarray(C, dtype=np.float32), m)
        for j in range(len(C)):
            seen = taken if shared else visited[j]
            nxt = next(i for i in I[j] if i not in seen)
            seen.add(int(nxt))
            step = h(t) * (X[nxt] - C[j])
            path[j] += np.sqrt((step ** 2).sum())
            C[j] = C[j] + step
        Ln = nearest(X32, C)
        mv = np.flatnonzero(Ln != L)
        if len(mv):
            ev_i.append(mv.astype(np.int32)); ev_t.append(np.full(len(mv), t, np.int32)); ev_to.append(Ln[mv].astype(np.int16))
        L = Ln
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dt)
    Lm = markov_full(L0, cat(ev_i, np.int32), cat(ev_t, np.int32), cat(ev_to, np.int16), T)
    return L, Lm, float(np.sqrt(((C - C0) ** 2).sum(1)).mean()), float(path.mean()), C

rows = []
for seed in range(3):
    C0 = random_centers(X, k, seed); L0 = nearest(X32, C0)
    Lk, net_k = kmeans(X, X32, C0); base = sse(X, Lk, k)
    rows.append(("random start (no step)", 0, sse(X, L0, k) / base - 1, ari(y, L0), 0.0, 0.0, np.nan))
    rows.append(("k-means from the same start", 0, 0.0, ari(y, Lk), net_k, np.nan, np.nan))
    # distance of the walk's end to the k-means center of the same start (how much it found the cluster)
    cnt = np.bincount(Lk, minlength=k); S = np.zeros((k, X.shape[1])); np.add.at(S, Lk, X); Ck = S / np.maximum(cnt, 1)[:, None]
    for name, h, T, shared in (("h settles to 1", h_settle, 77, False), ("h settles to 1", h_settle, 300, False),
                               ("h decays to 0", h_decay, 77, False), ("h settles to 1, no element shared", h_settle, 77, True)):
        L, Lm, net, path, C = tabu_pursuit(C0, h, T, shared)
        gap = float(np.sqrt(((C[:, None, :] - Ck[None]) ** 2).sum(2)).min(1).mean())
        for lab, LL in (("last labels", L), ("Markov chain", Lm)):
            rows.append((f"no return, {name}, {T} steps: {lab}", T, sse(X, LL, k) / base - 1, ari(y, LL), net, path, gap))
df = pd.DataFrame(rows, columns=["method", "steps", "sse_vs_kmeans", "ari", "net_move", "path_length", "dist_to_kmeans_center"])
print(df.groupby("method", sort=False)[["sse_vs_kmeans", "ari", "net_move", "path_length", "dist_to_kmeans_center"]]
      .mean().round(3).to_string())
