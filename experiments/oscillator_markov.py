"""Damped-oscillator k-means with a Markov-chain finish.

The author's algorithm:
    1. t = 0: k random data points as centers (distinct points)
    2. G_t = the centers one k-means (Lloyd) step would give from C_{t-1} (assign, take the centroids)
    3. C_t = C_{t-1} + h(t) (G_t - C_{t-1}),   h(t) = 1 + A exp(-zeta omega t) cos(omega sqrt(1 - zeta^2) t)
       (the step overshoots first and settles to the plain Lloyd step as the oscillation dies out)
    4. repeat 2-3 until the centers stop changing (no label changes and the largest center move is
       below 10^-12 of the data's scale)
    5. then the change of cluster membership of every element over the whole run is written as a
       transition matrix (counts of its label moves, self-moves included, rows normalised; a state
       never left gets a self-loop) and the answer is fixed by the Markov chain: the element takes the
       cluster with the largest long-run probability of its chain started from its current label
       (the Cesaro limit, as markov_kmeans._markov computes it). Final centers = centroids of those labels.

    methods     damped         the algorithm above (the method judged)
                decay          the same with h(t) = 1 + A exp(-zeta omega t) (the envelope without the oscillation)
                lloyd_markov   the same with h = 1 (plain Lloyd steps, then the same Markov finish)
                lloyd          plain Lloyd to its fixed point (the baseline; no label tracking)
                squarem        SQUAREM (scheme S3, Varadhan & Roland 2008) with the energy safeguard of
                               experiments/accelerate.py: the fastest existing extrapolation found there
                All on the Hamerly engine of markov_kmeans, from the same random distinct data points, one BLAS
                thread. The tracked methods (damped, decay, lloyd_markov) pay for recording the label moves.
    also from the same runs (reported, not judged)
                - the Markov finish over the last W = 10 steps only (as the package's window)
                - an early stop as the package's 0.6 rule does it: the first step t >= 10 at which at most
                  0.1 % of the elements changed label within the last W steps, finished by the same Markov
                  chains over that window; its label disagreement with the run's own converged labels
    data        the 28 configurations of section 15 (GMM 10^6 x 16 with k = 50, covtype, MNIST, USCensus1990;
                k = 16, 64, 256)
    parameters  A, zeta, omega chosen on three pilot configurations outside the grid (GMM 2 x 10^5 sep 1.5
                k = 50 seed 7, covtype k = 32 seed 9, MNIST k = 32 seed 9) from A in {0.25, 0.5, 1},
                zeta in {0.1, 0.3, 0.7}, omega in {0.1, 0.3, 1} rad per step: the smallest median ratio of
                damped's time to Lloyd's among the combinations whose final SSE is within 0.1 % of Lloyd's on
                all three (if none, the smallest median ratio); then fixed in PARAMS
    measures    time to the answer (convergence + Markov finish); final SSE relative to Lloyd's; elements the
                Markov finish moves; time until the partition's SSE is within 10^-3 of Lloyd's final SSE

Amendments (each before any result of the new version). v1 (commit 696b962) scaled the move toward a
per-step pseudo representative; v2 (commit 810ce79) scaled the Lloyd step and fixed the clusters with
plain Lloyd steps. The author corrected the algorithm twice while the pilots were running; their
partial pilots are kept in results/oscillator_markov_pilot_v1.csv and _v2.csv (not part of any verdict). This version was not run: the author moved on to the k-means-free variants of docs/results.md, section 20.

Pre-registered criterion (fixed before this version's pilot). The algorithm is a meaningful
acceleration when all of
    D1  its time to the answer is at most 0.8x Lloyd's time to convergence in at least 2/3 of the 28 configurations,
    D2  its median time ratio to SQUAREM is at most 1.0,
    Q   its median final SSE is at most Lloyd's + 0.1 %, and no configuration is worse than + 1 %.
Reported alongside: the oscillation helps when the median time ratio of damped to decay is at most 0.95;
the Markov finish helps when it lowers the SSE of the converged partition in a majority of configurations.

    python -m experiments.oscillator_markov pilot     # -> results/oscillator_markov_pilot.csv
    python -m experiments.oscillator_markov run       # -> results/oscillator_markov.csv
    python -m experiments.oscillator_markov report
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit, prange

from experiments.accelerate import AcceleratedHamerly
from markov_kmeans import _markov
from markov_kmeans._kernels import compute_centers

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "oscillator_markov.csv")
PILOT = os.path.join(RESULTS, "oscillator_markov_pilot.csv")
TRACKED = ("lloyd_markov", "decay", "damped")
METHODS = ("lloyd", "squarem") + TRACKED
WINDOW, EARLY_TOL, MIN_ITER = 10, 1e-3, 10
MOVE_TOL = 1e-12
TAUS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)     # stops on the relative size of the representatives' move
MAX_ITER = 5000
# fixed after the pilot (see pilot()); the criterion above was written before the pilot was run
PARAMS = dict(A=None, zeta=None, omega=None)
PILOT_GRID = [(A, z, w) for A in (0.25, 0.5, 1.0) for z in (0.1, 0.3, 0.7) for w in (0.1, 0.3, 1.0)]
PILOT_CONFIGS = [("pilot", None, None, 50, 7), ("covtype", None, None, 32, 9), ("mnist", None, None, 32, 9)]


def h_of(t, kind, A, zeta, omega):
    """Scale of the Lloyd step at step t (t = 1, 2, ...)."""
    if kind == "lloyd_markov":
        return 1.0
    env = A * np.exp(-zeta * omega * t)
    if kind == "decay":
        return 1.0 + env
    return 1.0 + env * np.cos(omega * np.sqrt(max(1.0 - zeta * zeta, 0.0)) * t)


def random_centers(X, k, seed):
    """k distinct data points chosen at random (step 1)."""
    rng = np.random.default_rng(seed)
    m = min(len(X), 8 * k)
    cand = X[rng.choice(len(X), m, replace=False)]
    _, first = np.unique(cand, axis=0, return_index=True)
    pick = np.sort(first)[:k]
    if len(pick) < k:
        raise ValueError("fewer than k distinct points in the candidate sample")
    return np.ascontiguousarray(cand[pick], dtype=np.float64)


# --------------------------------------------------------------------------------------------- Markov finish

@njit(cache=True)
def _index(states, s, lab):
    for q in range(s):
        if states[q] == lab:
            return q
    return -1


@njit(cache=True)
def _settle_one(lab0, ev_t, ev_to, a, b, T, states, counts, P):
    """Long-run label of one element from its moves ev[a:b] (times ascending), observed at t = 0..T.

    The element's chain counts every observed move between consecutive steps, staying put included;
    a state never left gets a self-loop; the answer is the state with the largest Cesaro-limit
    probability of the chain started from the element's current (last) label, ties to the current one.
    """
    states[0] = lab0
    s = 1
    for e in range(a, b):
        if _index(states, s, ev_to[e]) < 0:
            states[s] = ev_to[e]
            s += 1
    if s == 1:
        return lab0
    for r in range(s):
        for q in range(s):
            counts[r, q] = 0.0
    cur, start = 0, 0
    for e in range(a, b):
        j = _index(states, s, ev_to[e])
        counts[cur, cur] += ev_t[e] - start - 1      # steps spent in the state before leaving it
        counts[cur, j] += 1.0
        cur, start = j, ev_t[e]
    counts[cur, cur] += T - start
    for r in range(s):
        tot = 0.0
        for q in range(s):
            tot += counts[r, q]
        for q in range(s):
            P[r, q] = counts[r, q] / tot if tot > 0.0 else (1.0 if q == r else 0.0)
    lim = _markov._limit_from(P[:s, :s].copy(), cur, 40)
    best = cur
    for q in range(s):
        if lim[q] > lim[best] + 1e-12:
            best = q
    return states[best]


@njit(cache=True, parallel=True)
def _settle_all(labels0, off, ev_t, ev_to, T, smax, out):
    n = len(labels0)
    for c in prange(64):
        states = np.empty(smax, dtype=np.int64)
        counts = np.empty((smax, smax))
        P = np.empty((smax, smax))
        for i in range(c * n // 64, (c + 1) * n // 64):
            out[i] = _settle_one(labels0[i], ev_t, ev_to, off[i], off[i + 1], T, states, counts, P)


def markov_full(labels0, ev_i, ev_t, ev_to, T):
    """Labels fixed by each element's Markov chain over the whole run (moves given as events)."""
    n = len(labels0)
    order = np.argsort(ev_i, kind="stable")          # events were recorded in time order
    ev_t, ev_to = ev_t[order], ev_to[order].astype(np.int64)
    cnt = np.bincount(ev_i, minlength=n)
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(cnt, out=off[1:])
    smax = int(cnt.max()) + 1 if len(cnt) else 1
    smax = min(smax, int(max(labels0.max(), ev_to.max() if len(ev_to) else 0)) + 1)
    out = np.empty(n, dtype=np.int64)
    _settle_all(labels0.astype(np.int64), off, ev_t.astype(np.int64), ev_to, int(T), max(smax, 2), out)
    return out


def markov_window(labels, ring, t, last_change, W=WINDOW):
    """Labels fixed by the Markov chains of the elements that moved within the last W steps (package window)."""
    U = np.flatnonzero(last_change > t - W)
    out = labels.astype(np.int64).copy()
    if len(U):
        rows = [s % (W + 1) for s in range(max(0, t - W), t + 1)]
        Hw = ring[rows][:, U].astype(np.int64)
        S, P = _markov.stationary(Hw)
        out[U] = _markov.argmax_label(S, P, out[U])
    return out, len(U)


def sse_of(X, labels, k, C):
    G, counts = compute_centers(X, np.ascontiguousarray(labels, dtype=np.int64), C)
    return float(np.einsum("ij,ij->", X, X) - (counts * (G * G).sum(1)).sum())


# --------------------------------------------------------------------------------------------- the run

def half_gap(C):
    """Half the distance from each center to its nearest other center (one BLAS product)."""
    sq = (C * C).sum(1)
    D = sq[:, None] + sq[None, :] - 2.0 * (C @ C.T)
    np.fill_diagonal(D, np.inf)
    return 0.5 * np.sqrt(np.maximum(D.min(1), 1e-300))


class Damped(AcceleratedHamerly):
    """Hamerly engine stepping C + h(t) (G - C), recording every label move."""

    def __init__(self, X, C0, kind="damped", A=0.5, zeta=0.3, omega=0.3, W=WINDOW):
        super().__init__(X, C0, method="lloyd")
        self.kind, self.A, self.zeta, self.omega, self.W = kind, A, zeta, omega, W
        self.n = X.shape[0]
        self.labels0 = self.labels.copy()
        self.ev_t, self.ev_i, self.ev_to = [], [], []
        self.last_change = np.zeros(self.n, dtype=np.int32)
        self.ring = np.empty((W + 1, self.n), dtype=np.int16)
        self.ring[0] = self.labels
        self.sse = np.inf

    def step(self):
        self.k_steps += 1
        t = self.k_steps
        G, counts = compute_centers(self.X, self.labels, self.centers)
        self.sse = self.xsq - float((counts * (G * G).sum(1)).sum())     # this partition with its centroids
        C = self.centers
        # size of the representatives' move a k-means step asks for, relative to half the gap to the nearest
        # other center (the scale at which labels start to flip); the unscaled step, so that a trough of h(t)
        # cannot fake a stop
        self.rel_move = float((np.sqrt(((G - C) ** 2).sum(1)) / half_gap(C)).max())
        h = h_of(t, self.kind, self.A, self.zeta, self.omega)
        C_new = G if h == 1.0 else C + h * (G - C)
        move = float(np.sqrt(((C_new - C) ** 2).sum(1)).max())
        prev = self.labels.copy()
        changed = self._move_to(np.ascontiguousarray(C_new))
        if changed:
            mv = np.flatnonzero(self.labels != prev).astype(np.int32)
            self.ev_t.append(np.full(len(mv), t, dtype=np.int32))
            self.ev_i.append(mv)
            self.ev_to.append(self.labels[mv].astype(np.int16))
            self.last_change[mv] = t
        self.ring[t % (self.W + 1)] = self.labels
        return changed, move


def run_tracked(X, C0, kind, params, max_iter=MAX_ITER):
    k = C0.shape[0]
    eng = Damped(X, C0, kind=kind, **params)
    scale = float(np.abs(X).max())
    trace, early, stops, pending = [], None, [], list(TAUS)
    t0 = time.perf_counter()
    off = 0.0                                           # bookkeeping time kept off the run's clock
    it = 0
    while it < max_iter:
        changed, move = eng.step()
        it += 1
        el = time.perf_counter() - t0 - off
        trace.append((el, eng.sse))
        hit = [tau for tau in pending if eng.rel_move <= tau]
        if hit:
            b0 = time.perf_counter()
            for tau in hit:
                pending.remove(tau)
            t_s = time.perf_counter()
            Lw, nU = markov_window(eng.labels, eng.ring, it, eng.last_change)
            settle = time.perf_counter() - t_s
            for tau in hit:
                stops.append(dict(tau=tau, t=it, seconds=el + settle, settle_seconds=settle, unstable=nU,
                                  keep=eng.labels.astype(np.int16), markov=Lw.astype(np.int16)))
            off += time.perf_counter() - b0 - settle
        if early is None and it >= max(MIN_ITER, WINDOW):
            if np.count_nonzero(eng.last_change > it - WINDOW) <= EARLY_TOL * eng.n:
                b0 = time.perf_counter()
                early = dict(t=it, seconds=el, labels=eng.labels.copy(), ring=eng.ring.copy(),
                             last_change=eng.last_change.copy())
                off += time.perf_counter() - b0
        if changed == 0 and move <= MOVE_TOL * scale:
            break
    conv_secs = time.perf_counter() - t0 - off
    L = eng.labels.copy()
    # step 5: the Markov finish over the whole run
    t1 = time.perf_counter()
    cat = (lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dtype=dt))
    ev_i, ev_t, ev_to = cat(eng.ev_i, np.int32), cat(eng.ev_t, np.int32), cat(eng.ev_to, np.int16)
    Lm = markov_full(eng.labels0, ev_i, ev_t, ev_to, it)
    markov_secs = time.perf_counter() - t1
    sse_conv = sse_of(X, L, k, eng.centers)
    sse_m = sse_of(X, Lm, k, eng.centers)
    Lw, nU = markov_window(L, eng.ring, it, eng.last_change)
    out = dict(method=kind, iterations=it, converged=it < max_iter, conv_seconds=conv_secs, markov_seconds=markov_secs,
               seconds=conv_secs + markov_secs, sse=sse_m, sse_converged=sse_conv,
               markov_moved=int((Lm != L).sum()), markov_moved_window=int((Lw != L).sum()),
               sse_markov_window=sse_of(X, Lw, k, eng.centers), unstable_at_end=nU, events=len(ev_i))
    out["stops"] = []
    for st in stops:
        out["stops"].append(dict(tau=st["tau"], t=st["t"], seconds=st["seconds"], unstable=st["unstable"],
                                 settle_seconds=st["settle_seconds"],
                                 err_keep=float((st["keep"] != L).mean()), err_markov=float((st["markov"] != L).mean()),
                                 sse_keep=sse_of(X, st["keep"].astype(np.int64), k, eng.centers),
                                 sse_markov=sse_of(X, st["markov"].astype(np.int64), k, eng.centers)))
    if early is not None:
        t2 = time.perf_counter()
        Le, nUe = markov_window(early["labels"], early["ring"], early["t"], early["last_change"])
        out.update(early_t=early["t"], early_seconds=early["seconds"] + time.perf_counter() - t2,
                   early_unstable=nUe, early_err=float((Le != L).mean()),
                   early_err_current=float((early["labels"] != L).mean()), early_sse=sse_of(X, Le, k, eng.centers))
    return out, np.array(trace)


def run_plain(X, C0, method, max_iter=MAX_ITER):
    eng = AcceleratedHamerly(X, C0, method=method)
    t0 = time.perf_counter()
    it, ch, trace = 0, -1, []
    while it < max_iter:
        ch = eng.step()
        it += 1
        trace.append((time.perf_counter() - t0, eng.E_keep))
        if ch == 0:
            break
    return dict(method=method, iterations=it, converged=ch == 0, seconds=time.perf_counter() - t0,
                sse=eng.energy()), np.array(trace)


def run_one(X, C0, method, params):
    return run_plain(X, C0, method) if method in ("lloyd", "squarem") else run_tracked(X, C0, method, params)


def time_to(trace, target):
    ok = np.flatnonzero(trace[:, 1] <= target)
    return float(trace[ok[0], 0]) if len(ok) else np.nan


def _load(cfg):
    from experiments.accelerators_markov import config_key, dataset

    name, sep, data_seed, k, seed = cfg
    X = dataset(name, sep, data_seed)
    return config_key(*cfg), X, random_centers(X, k, seed)


def _warm(X, C0):
    run_tracked(X[:3000], C0, "damped", dict(A=0.5, zeta=0.3, omega=0.3), max_iter=12)
    run_plain(X[:3000], C0, "squarem", max_iter=3)


def _row(r, base, key, cfg, X, params):
    r.update(config=key, dataset=cfg[0], n=X.shape[0], d=X.shape[1], k=cfg[3], seed=cfg[4],
             A=params.get("A"), zeta=params.get("zeta"), omega=params.get("omega"),
             time_ratio=r["seconds"] / base["seconds"], iter_ratio=r["iterations"] / base["iterations"],
             sse_vs_lloyd=r["sse"] / base["sse"] - 1)
    return r


def _fmt(key, r, extra=""):
    s = (f"{key:24s} {r['method']:12s}{extra} it {r['iterations']:5d} {r['seconds']:7.2f}s time {r['time_ratio']:.3f}  "
         f"sse {r['sse_vs_lloyd']:+.1e}")
    if "markov_moved" in r:
        s += (f"  markov moved {r['markov_moved']} (window {r['markov_moved_window']}) "
              f"{r['markov_seconds']:.2f}s")
    if r.get("early_t") == r.get("early_t") and "early_t" in r:
        s += f"  early t {r['early_t']} err {r['early_err']:.2e}"
    return s


def pilot():
    from threadpoolctl import threadpool_limits

    from experiments.accelerators_markov import GRID

    assert not set(PILOT_CONFIGS) & set(GRID)
    rows = []
    for cfg in PILOT_CONFIGS:
        key, X, C0 = _load(cfg)
        with threadpool_limits(limits=1, user_api="blas"):
            _warm(X, C0)
            runs = [("lloyd", {}), ("squarem", {})]
            runs += [("damped", dict(A=A, zeta=z, omega=w)) for A, z, w in PILOT_GRID]
            base = None
            for m, params in runs:
                r, _ = run_one(X, C0, m, params)
                base = base or r
                rows.append(_row(r, base, key, cfg, X, params))
                print(_fmt(key, r, f" A {params.get('A', '-')!s:4s} z {params.get('zeta', '-')!s:4s} "
                                   f"w {params.get('omega', '-')!s:4s}"), flush=True)
                pd.DataFrame(rows).to_csv(PILOT, index=False)
    return pick(pd.DataFrame(rows))


def pick(df):
    d = df[df.method == "damped"]
    g = d.groupby(["A", "zeta", "omega"])
    s = pd.DataFrame({"median_time_ratio": g.time_ratio.median(), "max_sse": g.sse_vs_lloyd.max()})
    ok = s[s.max_sse <= 1e-3]
    print(s.sort_values("median_time_ratio").round(4).head(12).to_string())
    best = (ok if len(ok) else s).median_time_ratio.idxmin()
    return dict(A=float(best[0]), zeta=float(best[1]), omega=float(best[2]))


def run(out=OUT, methods=METHODS):
    from threadpoolctl import threadpool_limits

    from experiments.accelerators_markov import GRID, config_key

    if PARAMS["A"] is None:
        raise SystemExit("fix PARAMS from the pilot first")
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(old.config) if old is not None else set()
    for cfg in GRID:
        if config_key(*cfg) in done:
            continue
        t0 = time.perf_counter()
        key, X, C0 = _load(cfg)
        rows, traces = [], {}
        with threadpool_limits(limits=1, user_api="blas"):
            _warm(X, C0)
            for m in methods:
                r, traces[m] = run_one(X, C0, m, PARAMS)
                rows.append(r)
        base = rows[0]
        t_base = time_to(traces["lloyd"], base["sse"] * (1 + 1e-3))
        for r in rows:
            _row(r, base, key, cfg, X, PARAMS)
            r["t_1e-3_ratio"] = time_to(traces[r["method"]], base["sse"] * (1 + 1e-3)) / t_base
        df = pd.DataFrame(rows)
        old = df if old is None else pd.concat([old, df], ignore_index=True)
        old.to_csv(out, index=False)
        print(f"{key} ({time.perf_counter() - t0:.0f}s)", flush=True)
        for r in rows:
            print("  " + _fmt("", r), flush=True)


def report(path=OUT):
    df = pd.read_csv(path)
    p = df.pivot_table(index="config", columns="method", values="seconds")
    q = df.pivot_table(index="config", columns="method", values="sse_vs_lloyd")
    n = len(p)
    ratio = p.div(p["lloyd"], axis=0)
    pd.set_option("display.width", 250)
    print(ratio.round(3).to_string())
    print("median time ratio to Lloyd:\n" + ratio.median().round(3).to_string())
    print("final SSE vs Lloyd (median, max):\n" + pd.DataFrame({"median": q.median(), "max": q.max()}).to_string())
    m = "damped"
    d1 = int((ratio[m] <= 0.8).sum())
    d2 = float((p[m] / p["squarem"]).median())
    qm, qx = float(q[m].median()), float(q[m].max())
    ok = d1 >= 2 * n / 3 and d2 <= 1.0 and qm <= 1e-3 and qx <= 1e-2
    print(f"D1 {d1}/{n} at <= 0.8x Lloyd (need {int(np.ceil(2 * n / 3))}); D2 median vs SQUAREM {d2:.3f}; "
          f"Q median SSE {qm:+.2e}, max {qx:+.2e} -> meaningful {ok}")
    print(f"oscillation: median damped / decay = {float((p['damped'] / p['decay']).median()):.3f} (helps if <= 0.95)")
    t = df[df.method.isin(TRACKED)]
    better = int((t[t.method == m].sse < t[t.method == m].sse_converged - 1e-9 * t[t.method == m].sse_converged).sum())
    print(f"Markov finish lowered the SSE of the converged partition in {better}/{n}; "
          f"elements moved: median {t[t.method == m].markov_moved.median():.0f}, max {t[t.method == m].markov_moved.max()}")
    return ratio, ok


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "pilot":
        print(pilot())
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
