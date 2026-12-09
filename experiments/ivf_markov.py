"""Vector search: Markov-K-means in place of k-means in an IVF index.

An IVF index (FAISS IndexIVFFlat, as in RAG retrieval stacks) splits the base vectors into
nlist cells with k-means and lets a query scan only the nprobe cells with the nearest
centroids. Only the centroids change here; the search engine is FAISS's own.

    data       sift     ann-benchmarks sift-128-euclidean: 1,000,000 x 128, 10,000 queries
               glove    ann-benchmarks glove-100-angular: 1,183,514 x 100 (unit-normalized), 10,000 queries
               dbpedia  OpenAI text-embedding-ada-002 vectors of DBpedia entities (KShivendu/
                        dbpedia-entities-openai-1M, first 8 of 26 shards): 307,696 x 1536 unit vectors;
                        10,000 of them are held out as queries, exact top-10 by brute force
    index      nlist = 1024; training sample 256 x nlist = 262,144 base vectors (FAISS's default
               max_points_per_centroid); every method starts from the same 1024 random sample points
               (FAISS's default initialisation), seeds 0 and 1

    centroids  faiss10, faiss25   faiss.Kmeans with niter = 10 / 25 (Lloyd; 25 is FAISS's default)
               All other methods run on the same computation as FAISS (FaissLloyd below): each Lloyd
               iteration assigns with FAISS's IndexFlatL2 search (float32 GEMM, all threads) and takes the
               means; an emptied cluster is refilled by FAISS's split rule.
               lloyd25            FaissLloyd for 25 iterations (checks that the engine matches faiss25)
               converged          FaissLloyd until no label changes
               markov             FaissLloyd with the Markov layer as MarkovKMeans 0.5 runs it: the full monitor
                                  (stop_rule="monitor"), history settlement (assign_rule="history") and pseudo
                                  representatives; centroids = the means of its final labels (center_update="hard")
               markov06           the same with the 0.6 path: history-free stop_rule="unstable",
                                  assign_rule="oscillation", pseudo representatives
               recall_stop        a simplified version of "early termination by recall" (SuperKMeans, 2026):
                                  FaissLloyd, and after each iteration the recall@10 at nprobe = 16 of 1,000
                                  held-out base vectors searched among the training sample; stop at the first
                                  iteration t >= 3 with recall(t) - recall(t - 2) < 0.001 (evaluations timed)
               Each is trained in its own process, its time measured there after its compiled kernels were
               loaded on a small slice.
               Amendment (before any Markov result was seen): the first version ran converged, markov,
               markov06 and recall_stop on markov-kmeans' float64 numba Hamerly engine, about 3x slower per
               iteration than FAISS at nlist = 1024 (SIFT seed 0: converged 402 s for 230 iterations against
               faiss25's 13.8 s for 25); at the author's request they now run on the same computation as
               FAISS. The criterion is unchanged; the partial first run is kept in
               results/ivf_markov_hamerly_partial.csv.

    search     nprobe = 1, 2, 4, ..., 256: recall@10 against the exact top-10, distances computed per query
               (FAISS's ndis: the vectors scanned, independent of the machine) and the search time.
               Cost at a target recall: vectors scanned per query, interpolated in log scale between
               the nprobe values around the target (0.90 and 0.95).

Pre-registered criterion (fixed before the runs). Against faiss25 (the de facto default), with
means over the two seeds, replacing k-means by Markov-K-means (markov) is a meaningful change on a
dataset when either
    search: its cost at recall 0.90 and at 0.95 are both at least 3 % lower, with a training time at
            most 2x faiss25's; or
    build:  its training time is at least 20 % lower, with both costs within 1 % of faiss25's.
It is meaningful for vector search when this holds on at least 2 of the 3 datasets. markov06 is
judged the same way (reported); the other methods are reported as references.

    python -m experiments.ivf_markov fetch       # -> data/ann/*.hdf5, data/dbpedia_openai.npy
    python -m experiments.ivf_markov pilot
    python -m experiments.ivf_markov run         # -> results/ivf_markov.csv
    python -m experiments.ivf_markov report
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "ivf_cache")
RESULTS = os.path.join(ROOT, "experiments", "results")
OUT = os.path.join(RESULTS, "ivf_markov.csv")
DATASETS = ("sift", "glove", "dbpedia")
SEEDS = (0, 1)
NLIST = 1024
METHODS = ("faiss10", "faiss25", "lloyd25", "converged", "markov", "markov06", "recall_stop")
NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
TARGETS = (0.90, 0.95)
VAL_NPROBE, VAL_Q = 16, 1000


ANN_URL = "http://ann-benchmarks.com/{}.hdf5"
DBPEDIA_URL = "https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M/resolve/main/data/{}"
DBPEDIA_SHARDS = ("train-00000-of-00026-3c7b99d1c7eda36e.parquet", "train-00001-of-00026-2b24035a6390fdcb.parquet",
                  "train-00002-of-00026-b05ce48965853dad.parquet", "train-00003-of-00026-d116c3c239aa7895.parquet",
                  "train-00004-of-00026-5c2bcfc39e1019cd.parquet", "train-00005-of-00026-b674673d537c6296.parquet",
                  "train-00006-of-00026-56ad5cf7824f3ccd.parquet", "train-00007-of-00026-ff1a7a93f5f19199.parquet")


def fetch():
    """Download the three datasets into data/ (about 1 GB + 2.9 GB; needs h5py and pyarrow)."""
    import shutil
    import urllib.request

    import pyarrow.parquet as pq

    def get(url, path):
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with urllib.request.urlopen(url) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(path + ".part", path)

    for f in ("sift-128-euclidean", "glove-100-angular"):
        get(ANN_URL.format(f), os.path.join(DATA, "ann", f"{f}.hdf5"))
    out = os.path.join(DATA, "dbpedia_openai.npy")
    if not os.path.exists(out):
        parts = []
        for f in DBPEDIA_SHARDS:
            path = os.path.join(DATA, "dbpedia", f)
            get(DBPEDIA_URL.format(f), path)
            parts.append(np.asarray(pq.read_table(path, columns=["openai"]).column("openai").to_pylist(),
                                    dtype=np.float32))
        np.save(out, np.concatenate(parts))           # 307,696 x 1536
        shutil.rmtree(os.path.join(DATA, "dbpedia"))


def load(name):
    """(base, queries, exact top-10) as float32 / int64."""
    import h5py

    if name in ("sift", "glove", "pilot"):
        f = {"sift": "sift-128-euclidean", "glove": "glove-100-angular", "pilot": "sift-128-euclidean"}[name]
        with h5py.File(os.path.join(DATA, "ann", f"{f}.hdf5")) as h:
            xb, xq, gt = np.asarray(h["train"], dtype=np.float32), np.asarray(h["test"], dtype=np.float32), \
                np.asarray(h["neighbors"][:, :10], dtype=np.int64)
        if name == "glove":
            xb /= np.linalg.norm(xb, axis=1, keepdims=True) + 1e-12
            xq /= np.linalg.norm(xq, axis=1, keepdims=True) + 1e-12
        if name == "pilot":            # a 60k subset with its own exact neighbours
            xb, xq = xb[:60_000].copy(), xq[:500].copy()
            gt = exact_topk(xb, xq)
        return np.ascontiguousarray(xb), np.ascontiguousarray(xq), gt
    X = np.load(os.path.join(DATA, "dbpedia_openai.npy"))
    rng = np.random.default_rng(12345)
    q = np.zeros(len(X), dtype=bool)
    q[rng.choice(len(X), 10_000, replace=False)] = True
    xb, xq = np.ascontiguousarray(X[~q]), np.ascontiguousarray(X[q])
    path = os.path.join(CACHE, "dbpedia_gt.npy")
    if os.path.exists(path):
        gt = np.load(path)
    else:
        gt = exact_topk(xb, xq)
        os.makedirs(CACHE, exist_ok=True)
        np.save(path, gt)
    return xb, xq, gt


def exact_topk(xb, xq, k=10):
    import faiss

    idx = faiss.IndexFlatL2(xb.shape[1])
    idx.add(xb)
    return idx.search(xq, k)[1].astype(np.int64)


def nlist_of(name):
    return 64 if name == "pilot" else NLIST


def prefix(name, seed):
    return os.path.join(CACHE, f"{name}-s{seed}")


def prepare(name, seed):
    """Training sample, shared initial centroids, validation queries with their top-10 in the sample."""
    p = prefix(name, seed)
    if os.path.exists(p + "-xt.npy"):
        return
    os.makedirs(CACHE, exist_ok=True)
    xb, _, _ = load(name)
    k = nlist_of(name)
    rng = np.random.default_rng(seed)
    n_train = min(256 * k, len(xb) - VAL_Q)
    perm = rng.permutation(len(xb))
    xt = np.ascontiguousarray(xb[np.sort(perm[:n_train])])
    xv = np.ascontiguousarray(xb[perm[n_train:n_train + VAL_Q]])
    C0 = xt[np.random.default_rng(seed + 100).choice(n_train, k, replace=False)].copy()
    np.save(p + "-xt.npy", xt)
    np.save(p + "-xv.npy", xv)
    np.save(p + "-gtv.npy", exact_topk(xt, xv))
    np.save(p + "-C0.npy", C0)


class FaissLloyd:
    """Lloyd's iteration computed as faiss.Clustering does it: IndexFlatL2 assignment (float32 GEMM), means,
    FAISS's split rule for emptied clusters. Interface of markov_kmeans._engines (labels, centers, step,
    movers, nearest)."""

    exact = True

    def __init__(self, X32, X64, C0, seed):
        import faiss

        self.faiss = faiss
        self.X, self.X64 = X32, X64
        self.n, self.d = X32.shape
        self.k = C0.shape[0]
        self.rng = np.random.RandomState(seed + 1234)
        self.centers = np.ascontiguousarray(C0, dtype=np.float32)
        self.labels = self._assign(self.centers)
        self.movers = np.empty(0, dtype=np.int64)
        self.n_dist = self.n * self.k

    def _assign(self, C):
        index = self.faiss.IndexFlatL2(self.d)
        index.add(np.ascontiguousarray(C, dtype=np.float32))
        return index.search(self.X, 1)[1].ravel().astype(np.int64)

    def means(self, labels, split=True):
        from scipy.sparse import csr_matrix

        cnt = np.bincount(labels, minlength=self.k).astype(np.float64)
        A = csr_matrix((np.ones(self.n), (labels, np.arange(self.n))), shape=(self.k, self.n))
        S = np.asarray(A @ self.X64)
        C = self.centers.astype(np.float64).copy()
        m = cnt > 0
        C[m] = S[m] / cnt[m, None]
        if split and not m.all():                 # faiss Clustering.cpp, split_clusters
            EPS = 1.0 / 1024
            for ci in np.flatnonzero(~m):
                cj = 0
                while True:
                    p = (cnt[cj] - 1.0) / float(self.n - self.k)
                    if self.rng.rand() < p:
                        break
                    cj = (cj + 1) % self.k
                C[ci] = C[cj]
                sign = np.where(np.arange(self.d) % 2 == 0, 1.0, -1.0)
                C[ci] *= 1 + sign * EPS
                C[cj] *= 1 - sign * EPS
                cnt[ci] = cnt[cj] // 2
                cnt[cj] -= cnt[ci]
        return C

    def step(self):
        self.centers = self.means(self.labels).astype(np.float32)
        L = self._assign(self.centers)
        self.movers = np.flatnonzero(L != self.labels)
        self.labels = L
        return len(self.movers)

    def nearest(self, C, inplace=False):
        L = self._assign(C)
        if inplace:
            self.labels = L
        return L, self.n * self.k


def _markov_finish(X64, eng, mon, regime, assign_rule):
    """Settlement and pseudo representatives as MarkovKMeans.fit does them; returns the final labels."""
    from markov_kmeans import _rules
    from markov_kmeans.estimator import pseudo_finish

    W = mon.params.window
    L = eng.labels.copy()
    U = mon.unstable().astype(np.int64)
    if mon.history:
        Hw = mon.window(U)
        n_sw = _rules.switches(Hw)
    else:
        Hw, n_sw = None, mon.switch_counts(U)
    rule = assign_rule if (Hw is not None or regime != "oscillation") else "keep"
    labels_U, S, P, osc = _rules.settle(Hw, L[U], rule=rule, n_clusters=eng.k, regime=regime, n_switches=n_sw,
                                        width=W + 1)
    if mon.t < 2:
        out = L.copy()
        out[U] = labels_U
        return out
    return pseudo_finish(X64, eng, mon, L, None, U, S, P, osc, inplace=True, labels_U=labels_U)[0]


def _val_recall(xt, labels, C, xv, gtv, nprobe):
    """recall@10 of the validation queries searched among the training sample with the lists of `labels`."""
    order = np.argsort(labels, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(labels, minlength=C.shape[0]))])
    d = (xv * xv).sum(1)[:, None] - 2 * xv @ C.T + (C * C).sum(1)[None, :]
    probe = np.argpartition(d, nprobe - 1, axis=1)[:, :nprobe]
    hits = 0
    for i in range(len(xv)):
        cand = np.concatenate([order[starts[j]:starts[j + 1]] for j in probe[i]])
        if len(cand) == 0:
            continue
        dd = ((xt[cand] - xv[i]) ** 2).sum(1)
        top = cand[np.argpartition(dd, min(9, len(cand) - 1))[:10]]
        hits += len(np.intersect1d(top, gtv[i]))
    return hits / (10 * len(xv))


def _warmup(method, X32, X64, C0, seed):
    """Run the method briefly on a small slice so that the timed run pays no compilation or loading."""
    Xs, Xs64, Cs = np.ascontiguousarray(X32[:6000]), np.ascontiguousarray(X64[:6000]), np.ascontiguousarray(C0[:16])
    _fit(method, Xs, Xs64, Cs, seed, None, None, max_iter=12)


def _fit(method, X32, X64, C0, seed, xv, gtv, max_iter=3000):
    """(centroids, meta) of one FaissLloyd-based method."""
    from markov_kmeans import _rules

    eng = FaissLloyd(X32, X64, C0, seed)
    meta = {}
    if method == "lloyd25":
        for _ in range(25 if max_iter >= 25 else max_iter):
            eng.step()
        return eng.means(eng.labels), dict(iterations=25)
    if method in ("converged", "recall_stop"):
        rec, it, stopped = [], 0, None
        while it < max_iter:
            ch = eng.step()
            it += 1
            if method == "recall_stop" and xv is not None:
                rec.append(_val_recall(X32, eng.labels, eng.means(eng.labels, split=False), xv, gtv, VAL_NPROBE))
                if it >= 3 and rec[-1] - rec[-3] < 1e-3:
                    stopped = "recall"
                    break
            if ch == 0:
                stopped = "converged"
                break
        return eng.means(eng.labels), dict(iterations=it, stop=stopped, val_recall=rec[-1] if rec else None)
    rule, assign = ("unstable", "oscillation") if method == "markov06" else ("monitor", "history")
    mon = _rules.StateMonitor(eng.n, eng.k, _rules.StopParams(), exact=True, rule=rule, history=(rule != "unstable"))
    mon.push(eng.labels, eng.centers)
    it, stop_reason, regime = 0, "max_iter", "running"
    while it < max_iter:
        ch = eng.step()
        it += 1
        mon.push(eng.labels, eng.centers, ch, movers=eng.movers)
        stop, regime, _ = mon.assess()
        if stop:
            stop_reason = regime
            break
    if stop_reason == "converged":
        labels = eng.labels
    else:
        if regime == "running":
            regime = "drift"
        labels = _markov_finish(X64, eng, mon, regime, assign)
    from markov_kmeans._kernels import compute_centers

    C = compute_centers(X64, np.asarray(labels, dtype=np.int64), eng.centers.astype(np.float64))[0]
    meta.update(iterations=it, stop=stop_reason, moved_by_finish=int((np.asarray(labels) != eng.labels).sum())
                if stop_reason != "converged" else 0)
    return C, meta


def train(name, seed, method):
    """Runs in its own process: centroids and timing of one method."""
    p = prefix(name, seed)
    xt32 = np.load(p + "-xt.npy")
    C0 = np.load(p + "-C0.npy").astype(np.float64)
    k, d = C0.shape
    meta = dict(method=method)
    if method.startswith("faiss"):
        import faiss

        niter = int(method[5:])
        km = faiss.Kmeans(d, k, niter=niter, seed=seed, max_points_per_centroid=10 ** 9, verbose=False)
        t0 = time.perf_counter()
        km.train(xt32, init_centroids=C0.astype(np.float32))
        meta.update(seconds=time.perf_counter() - t0, iterations=niter)
        C = km.centroids.astype(np.float64)
    else:
        X64 = np.ascontiguousarray(xt32, dtype=np.float64)          # for the means and the Markov kernels
        xv, gtv = np.load(p + "-xv.npy"), np.load(p + "-gtv.npy")
        _warmup(method, xt32, X64, C0, seed)
        t0 = time.perf_counter()
        C, m = _fit(method, xt32, X64, C0, seed, xv, gtv)
        meta.update(seconds=time.perf_counter() - t0, **m)
    np.save(f"{p}-{method}.npy", C.astype(np.float32))
    with open(f"{p}-{method}.json", "w") as f:
        json.dump(meta, f)


def evaluate(xb, xq, gt, C):
    import faiss

    k, d = C.shape
    quantizer = faiss.IndexFlatL2(d)
    quantizer.add(np.ascontiguousarray(C, dtype=np.float32))
    index = faiss.IndexIVFFlat(quantizer, d, k)
    index.is_trained = True
    t0 = time.perf_counter()
    index.add(xb)
    add_s = time.perf_counter() - t0
    D, _ = quantizer.search(xb, 1)
    sizes = np.array([index.invlists.list_size(i) for i in range(k)])
    base = dict(add_seconds=add_s, mse=float(D.mean()), imbalance=float(index.invlists.imbalance_factor()),
                empty_lists=int((sizes == 0).sum()), max_list=int(sizes.max()))
    rows = []
    for nprobe in NPROBES:
        if nprobe > k:
            continue
        index.nprobe = nprobe
        faiss.cvar.indexIVF_stats.reset()
        t0 = time.perf_counter()
        _, I = index.search(xq, 10)
        secs = time.perf_counter() - t0
        ndis = faiss.cvar.indexIVF_stats.ndis / len(xq)
        recall = float(np.mean([len(np.intersect1d(I[i], gt[i])) for i in range(len(xq))]) / 10)
        rows.append(dict(base, nprobe=nprobe, recall=recall, ndis=ndis, query_ms=1e3 * secs / len(xq)))
    return rows


def run(datasets=DATASETS, seeds=SEEDS, methods=METHODS, out=OUT):
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(zip(old.dataset, old.seed, old.method)) if old is not None else set()
    for name in datasets:
        xb = None
        for seed in seeds:
            prepare(name, seed)
            for m in methods:
                if (name, seed, m) in done:
                    continue
                t0 = time.perf_counter()
                subprocess.run([sys.executable, "-u", "-m", "experiments.ivf_markov", "train", name, str(seed), m],
                               check=True, cwd=ROOT)
                if xb is None:
                    xb, xq, gt = load(name)
                with open(f"{prefix(name, seed)}-{m}.json") as f:
                    meta = json.load(f)
                C = np.load(f"{prefix(name, seed)}-{m}.npy")
                rows = evaluate(xb, xq, gt, C)
                df = pd.DataFrame(rows)
                for key, v in meta.items():
                    df[f"train_{key}" if key != "method" else "method"] = v
                df.insert(0, "dataset", name)
                df.insert(1, "seed", seed)
                old = df if old is None else pd.concat([old, df], ignore_index=True)
                old.to_csv(out, index=False)
                r = df.set_index("nprobe")
                print(f"{name} s{seed} {m:11s} train {meta['seconds']:7.1f}s it {meta.get('iterations')} "
                      f"mse {r.mse.iloc[0]:.5g} imb {r.imbalance.iloc[0]:.3f} "
                      f"recall@nprobe16 {r.recall.get(16, np.nan):.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)


def cost_at(g, target, col="ndis"):
    """Vectors scanned (or ms) per query at a target recall@10, log-interpolated between nprobe values."""
    g = g.sort_values("nprobe")
    r, c = g.recall.to_numpy(), g[col].to_numpy()
    i = np.flatnonzero(r >= target)
    if not len(i):
        return np.inf
    i = i[0]
    if i == 0:
        return float(c[0])
    f = (target - r[i - 1]) / (r[i] - r[i - 1])
    return float(np.exp(np.log(c[i - 1]) + f * (np.log(c[i]) - np.log(c[i - 1]))))


def summary(df):
    rows = []
    for (name, seed, m), g in df.groupby(["dataset", "seed", "method"], sort=False):
        row = dict(dataset=name, seed=seed, method=m, train_seconds=g.train_seconds.iloc[0],
                   iterations=g.train_iterations.iloc[0], mse=g.mse.iloc[0], imbalance=g.imbalance.iloc[0])
        for t in TARGETS:
            row[f"cost_{t:g}"] = cost_at(g, t)
            row[f"ms_{t:g}"] = cost_at(g, t, "query_ms")
        rows.append(row)
    s = pd.DataFrame(rows)
    return s.groupby(["dataset", "method"], sort=False).mean(numeric_only=True).reset_index()


def judge(s, method="markov", ref="faiss25"):
    out = []
    for name, g in s.groupby("dataset", sort=False):
        g = g.set_index("method")
        if method not in g.index or ref not in g.index:
            continue
        a, b = g.loc[method], g.loc[ref]
        rc = {t: a[f"cost_{t:g}"] / b[f"cost_{t:g}"] for t in TARGETS}
        rt = a.train_seconds / b.train_seconds
        search = all(v <= 0.97 for v in rc.values()) and rt <= 2.0
        build = rt <= 0.8 and all(abs(v - 1) <= 0.01 for v in rc.values())
        out.append(dict(dataset=name, method=method, cost_ratio_090=rc[0.90], cost_ratio_095=rc[0.95],
                         train_time_ratio=rt, search_better=search, build_better=build, meaningful=search or build))
    return pd.DataFrame(out)


def report(path=OUT):
    df = pd.read_csv(path)
    s = summary(df)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string(index=False))
    for m in ("markov", "markov06"):
        j = judge(s, m)
        print(j.round(4).to_string(index=False))
        print(f"{m}: meaningful on {int(j.meaningful.sum())}/{len(j)} datasets -> {int(j.meaningful.sum()) >= 2}")
    s.to_csv(os.path.join(RESULTS, "ivf_markov_summary.csv"), index=False)
    return s


METHOD_KO = {"faiss10": "FAISS k-means 10회", "faiss25": "FAISS k-means 25회 (기본값)",
             "converged": "수렴까지 (FAISS 방식)", "markov": "Markov-K-means 0.5 (FAISS 방식)",
             "markov06": "Markov-K-means 0.6 (FAISS 방식)", "recall_stop": "재현율 기반 정지 (단순 구현)"}
DATASET_KO = {"sift": "SIFT (100만 × 128)", "glove": "GloVe (118만 × 100, 각도)",
              "dbpedia": "DBpedia OpenAI 임베딩 (31만 × 1536)"}


def figure(path=OUT, out=None):
    """Recall@10 at equal search time and at equal training time, per dataset (means over the seeds)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from experiments.accelerators_markov import _korean_font
    from experiments.analyze_markov_tail import FIG, GRID as GRIDLINE, INK, INK2, SERIES, SURFACE

    plt.rcParams.update({"font.family": _korean_font(), "axes.unicode_minus": False, "figure.facecolor": SURFACE})
    df = pd.read_csv(path)
    have = df.groupby("dataset").method.apply(set)
    datasets = [d for d in DATASETS if d in have.index and {"faiss25", "markov"} <= have[d]]
    colour = {"faiss10": INK2, "faiss25": INK, "converged": SERIES[1], "markov": SERIES[0], "markov06": SERIES[2],
              "recall_stop": SERIES[3]}
    style = {"faiss10": ":", "faiss25": "-", "converged": "-", "markov": "-", "markov06": "--", "recall_stop": "-."}
    g = df.groupby(["dataset", "method", "nprobe"])[["recall", "query_ms", "ndis"]].mean().reset_index()
    tr = df.groupby(["dataset", "method", "seed"]).first().reset_index().groupby(["dataset", "method"])[
        ["train_seconds"]].mean()
    fig, axes = plt.subplots(3, len(datasets), figsize=(5.6 * len(datasets) + 1, 13.2), squeeze=False)
    for c, ds in enumerate(datasets):
        h = g[g.dataset == ds]
        # search time model: ms = a + b * vectors scanned (all methods, all nprobe)
        A = np.c_[np.ones(len(h)), h.ndis]
        coef, *_ = np.linalg.lstsq(A, h.query_ms, rcond=None)
        pred = A @ coef
        r2 = 1 - ((h.query_ms - pred) ** 2).sum() / ((h.query_ms - h.query_ms.mean()) ** 2).sum()
        ax1, ax2, ax3 = axes[0, c], axes[1, c], axes[2, c]
        base = h[h.method == "faiss25"].sort_values("nprobe")
        tb = coef[0] + coef[1] * base.ndis.to_numpy()
        grid = np.geomspace(tb.min(), tb.max(), 200)
        for m in METHOD_KO:
            q = h[h.method == m].sort_values("nprobe")
            if not len(q):
                continue
            ax1.plot(q.query_ms, 100 * q.recall, style[m], color=colour[m], lw=1.8, marker="o", ms=3.5,
                     label=METHOD_KO[m] if c == 0 else None)
            tm = coef[0] + coef[1] * q.ndis.to_numpy()
            rm = np.interp(np.log(grid), np.log(tm), q.recall)
            rb = np.interp(np.log(grid), np.log(tb), base.recall)
            ax2.plot(grid, 100 * (rm - rb), style[m], color=colour[m], lw=1.8)
            if m in tr.loc[ds].index:
                t = tr.loc[(ds, m), "train_seconds"]
                r16 = q.set_index("nprobe").recall.get(16, np.nan)
                ax3.scatter([t], [100 * r16], s=70, color=colour[m], edgecolor=SURFACE, zorder=3)
                # the three converged runs land on one point: stack their labels to the left of it
                dy = {"converged": 14, "markov": 0, "markov06": -14}.get(m)
                xy = (6, 4) if dy is None else (-9, dy - 3)
                # stacked labels start left of the leftmost of the three points, so none covers a point
                at = t if dy is None else tr.loc[ds].reindex(["converged", "markov", "markov06"]).train_seconds.min()
                ax3.annotate(METHOD_KO[m].split(" (")[0], (at, 100 * r16), xytext=xy, textcoords="offset points",
                             fontsize=8.5, color=colour[m], ha="left" if dy is None else "right")
        ax2.axhline(0, color=INK, lw=1.0)
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor(SURFACE)
            ax.set_xscale("log")
            ax.grid(True, color=GRIDLINE, lw=0.8)
            ax.tick_params(colors=INK2, labelsize=9)
            # plain decimals on the log axes (the default 10^-1 labels need a minus glyph the font lacks)
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            for sp in ax.spines.values():
                sp.set_visible(False)
        ax1.set_title(DATASET_KO[ds], loc="left", fontsize=12, color=INK, fontweight="bold")
        ax1.set_xlabel("질의 하나의 검색 시간 (ms, 실측, 로그)", color=INK2, fontsize=9.5)
        ax1.set_ylabel("재현율@10 (%)", color=INK2, fontsize=9.5)
        ax2.set_xlabel(f"질의 하나의 검색 시간 (ms, 비교한 벡터 수로 추정, R² = {r2:.3f})", color=INK2, fontsize=9.5)
        ax2.set_ylabel("같은 검색 시간에서 FAISS 25회 대비 재현율 차이 (%p)", color=INK2, fontsize=9.5)
        ax3.set_xlabel("인덱스 학습 시간 (초, 로그)", color=INK2, fontsize=9.5)
        ax3.set_ylabel("그 인덱스의 재현율@10, nprobe = 16 (%)", color=INK2, fontsize=9.5)
        lo, hi = ax3.get_ylim()
        ax3.set_ylim(lo - 0.1 * (hi - lo), hi + 0.25 * (hi - lo))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9.5,
               labelcolor=INK2)
    fig.suptitle("IVF 벡터 검색: 같은 시간을 썼을 때의 재현율 (윗줄·가운데: 검색 시간, 아랫줄: 학습 시간; 시드 2개 평균, nlist = 1024)",
                 x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out = out or os.path.join(FIG, "fig20_ivf_markov.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "fetch":
        fetch()
    elif cmd == "train":
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "pilot":
        p = os.path.join(RESULTS, "ivf_markov_pilot.csv")
        run(datasets=("pilot",), seeds=(0,), out=p)
        print(summary(pd.read_csv(p)).round(4).to_string(index=False))
    elif cmd == "run":
        run(tuple(sys.argv[2:]) or DATASETS)
    elif cmd == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else OUT)
    elif cmd == "figure":
        print(figure())
