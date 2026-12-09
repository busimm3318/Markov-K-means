"""No return made structural: step only to the nearest element that is denser than the current one (a density
hill-climb, as in quick shift / density-peak clustering), the step scaled by the damped oscillator; Markov finish."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, numpy as np, pandas as pd
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from nearest_pursuit import nearest, sse, h_settle, kmeans, X, X32, y, k, data_index
from sklearn.metrics import adjusted_rand_score as ari
from experiments.oscillator_markov import markov_full, random_centers

Dk, Ik = data_index.search(X32, 65)
dens = 1.0 / np.sqrt(Dk[:, 1:17]).mean(1)            # inverse mean distance to the 16 nearest elements
def climb(C0, start_idx, h, T=77):
    C = C0.copy(); cur = start_idx.copy(); L = nearest(X32, C); L0 = L.copy(); ev = ([], [], [])
    for t in range(1, T + 1):
        for j in range(len(C)):
            up = [i for i in Ik[cur[j], 1:] if dens[i] > dens[cur[j]]]
            if up:
                cur[j] = up[0]
            C[j] = C[j] + h(t) * (X[cur[j]] - C[j])
        Ln = nearest(X32, C); mv = np.flatnonzero(Ln != L)
        if len(mv):
            ev[0].append(mv.astype(np.int32)); ev[1].append(np.full(len(mv), t, np.int32)); ev[2].append(Ln[mv].astype(np.int16))
        L = Ln
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dt)
    Lm = markov_full(L0, cat(ev[0], np.int32), cat(ev[1], np.int32), cat(ev[2], np.int16), T)
    return L, Lm, len(set(cur.tolist()))

rows = []
for seed in range(3):
    C0 = random_centers(X, k, seed)
    start = nearest(C0.astype(np.float32), X)  # placeholder (unused)
    start = data_index.search(C0.astype(np.float32), 1)[1][:, 0]
    Lk, _ = kmeans(X, X32, C0); base = sse(X, Lk, k)
    L, Lm, peaks = climb(C0, start, h_settle)
    rows.append(("denser-nearest walk: last labels", sse(X, L, k) / base - 1, ari(y, L), peaks))
    rows.append(("denser-nearest walk: Markov chain", sse(X, Lm, k) / base - 1, ari(y, Lm), peaks))
print(pd.DataFrame(rows, columns=["method", "sse_vs_kmeans", "ari", "distinct_end_points"]).groupby("method", sort=False)
      .mean().round(3).to_string())
