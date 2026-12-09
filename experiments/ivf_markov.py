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
               converged          incremental Hamerly (experiments/accel_engines.py) until no label changes
               markov             MarkovKMeans(algorithm="hamerly") with its 0.5 defaults (stop, settlement,
                                  pseudo representatives); centroids = its cluster_centers_
               markov06           the same with the 0.6 path (stop_rule="unstable", assign_rule="oscillation")
               recall_stop        a simplified version of "early termination by recall" (SuperKMeans, 2026):
                                  Hamerly, and after each iteration the recall@10 at nprobe = 16 of 1,000 held-out
                                  base vectors searched among the training sample; stop at the first iteration
                                  t >= 3 with recall(t) - recall(t - 2) < 0.001 (its evaluations are timed)
               Each is trained in its own process (no thread-pool interference), its time measured there
               after its compiled kernels were loaded on a small slice (FAISS needs no such step).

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
METHODS = ("faiss10", "faiss25", "converged", "markov", "markov06", "recall_stop")
NPROBES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
TARGETS = (0.90, 0.95)
VAL_NPROBE, VAL_Q = 16, 1000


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


def _centroids(eng):
    m = eng.cnt > 0
    C = eng.centers.copy()
    C[m] = eng.S[m] / eng.cnt[m, None]
    return C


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


def _warmup(method, X, C0):
    """Load the compiled kernels on a small slice first, so that the timed run does not pay for it."""
    from threadpoolctl import threadpool_limits

    Xs, Cs = np.ascontiguousarray(X[:4000]), np.ascontiguousarray(C0[:16])
    with threadpool_limits(limits=1, user_api="blas"):
        if method in ("converged", "recall_stop"):
            from experiments.accel_engines import Hamerly

            eng = Hamerly(Xs, Cs)
            for _ in range(3):
                eng.step()
            _val_recall(Xs, eng.labels, _centroids(eng), Xs[:5], np.zeros((5, 10), dtype=np.int64), 2)
        else:
            from markov_kmeans import MarkovKMeans

            kw = dict(stop_rule="unstable", assign_rule="oscillation") if method == "markov06" else {}
            MarkovKMeans(n_clusters=16, init=Cs, algorithm="hamerly", max_iter=30, **kw).fit(Xs)


def train(name, seed, method):
    """Runs in its own process: centroids and timing of one method."""
    from threadpoolctl import threadpool_limits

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
        X = np.ascontiguousarray(xt32, dtype=np.float64)
        _warmup(method, X, C0)
        with threadpool_limits(limits=1, user_api="blas"):
            if method in ("converged", "recall_stop"):
                from experiments.accel_engines import Hamerly

                xv, gtv = np.load(p + "-xv.npy").astype(np.float64), np.load(p + "-gtv.npy")
                t0 = time.perf_counter()
                eng = Hamerly(X, C0)
                rec, it, stopped = [], 0, None
                while it < 3000:
                    ch = eng.step()
                    it += 1
                    if method == "recall_stop":
                        rec.append(_val_recall(X, eng.labels, _centroids(eng), xv, gtv, VAL_NPROBE))
                        if it >= 3 and rec[-1] - rec[-3] < 1e-3:
                            stopped = "recall"
                            break
                    if ch == 0:
                        stopped = "converged"
                        break
                C = _centroids(eng)
                meta.update(seconds=time.perf_counter() - t0, iterations=it, stop=stopped,
                            val_recall=rec[-1] if rec else None)
            else:
                from markov_kmeans import MarkovKMeans

                kw = dict(stop_rule="unstable", assign_rule="oscillation") if method == "markov06" else {}
                t0 = time.perf_counter()
                est = MarkovKMeans(n_clusters=k, init=C0, algorithm="hamerly", **kw).fit(X)
                meta.update(seconds=time.perf_counter() - t0, iterations=int(est.n_iter_), stop=est.stop_reason_,
                            pseudo_accepted=bool(est.pseudo_accepted_))
                C = est.cluster_centers_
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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "train":
        train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "pilot":
        p = os.path.join(RESULTS, "ivf_markov_pilot.csv")
        run(datasets=("pilot",), seeds=(0,), out=p)
        print(summary(pd.read_csv(p)).round(4).to_string(index=False))
    elif cmd == "run":
        run(tuple(sys.argv[2:]) or DATASETS)
    elif cmd == "report":
        report(sys.argv[2] if len(sys.argv) > 2 else OUT)
