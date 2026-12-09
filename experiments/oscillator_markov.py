"""Damped-oscillator k-means: each Lloyd step scaled by a damped harmonic oscillator.

The author's algorithm:
    1. t = 0: k random data points as centers (distinct points)
    2. G_t = the centers one k-means (Lloyd) step would give: assign every point to the nearest of
       C_{t-1}, take the centroids
    3. C_t = C_{t-1} + h(t) (G_t - C_{t-1}),   h(t) = 1 + A exp(-zeta omega t) cos(omega sqrt(1 - zeta^2) t)
       (the step overshoots first and settles to the plain Lloyd step as the oscillation dies out)
    4. repeat until the centers stop changing, in practice until a step leaves every label unchanged;
       then k-means (plain Lloyd steps) fixes the clusters: stop at the first Lloyd step that changes
       no label (a Lloyd fixed point)

    methods     lloyd          h = 1 (plain Lloyd)
                damped         the algorithm above, every step taken as computed
                damped_guard   the same with the energy safeguard of experiments/accelerate.py: a scaled step
                               that raises the SSE (of the centers with the labels they induce) is replaced by
                               the plain Lloyd step from the last kept state
                decay          h(t) = 1 + A exp(-zeta omega t): the same envelope without the oscillation
                squarem        SQUAREM (scheme S3, Varadhan & Roland 2008) with the same safeguard, the fastest
                               extrapolation in experiments/accelerate.py: the existing method to beat
    engine      the Hamerly engine (markov_kmeans) under all of them; one BLAS thread
    data        the 28 configurations of section 15 (GMM 10^6 x 16 with k = 50, covtype, MNIST, USCensus1990;
                k = 16, 64, 256), all methods from the same random distinct data points (step 1)
    parameters  A, zeta, omega chosen on three pilot configurations outside the grid (GMM 2 x 10^5
                sep 1.5 k = 50 seed 7, covtype k = 32 seed 9, MNIST k = 32 seed 9) from A in {0.25, 0.5, 1},
                zeta in {0.1, 0.3, 0.7}, omega in {0.1, 0.3, 1} rad per step: the smallest median ratio of
                time to convergence to Lloyd's among the combinations whose final SSE is within 0.1 % of
                Lloyd's on all three (if none, the smallest median ratio); then fixed in PARAMS
    measures    time and steps to convergence; time until the SSE is within 10^-3 of Lloyd's final SSE;
                final SSE relative to Lloyd's

Amendment (before any result of this version): the first version of this study (commit 696b962)
scaled the move toward the per-step pseudo representative (an AR(1) fixed point of each center's
recent path) instead of the Lloyd step. The author replaced it with the algorithm above while its
pilot was running; the partial pilot is kept in results/oscillator_markov_pilot_v1.csv (all
combinations 1.3-3.1x slower than Lloyd on the three pilot configurations, SQUAREM 0.61-1.07x).

Pre-registered criterion (fixed before the pilot of this version). The damped-oscillator k-means
is a meaningful acceleration when all of
    D1  its time to convergence is at most 0.8x Lloyd's in at least 2/3 of the 28 configurations,
    D2  its median time ratio to SQUAREM is at most 1.0,
    Q   its median final SSE is at most Lloyd's + 0.1 %, and no configuration is worse than + 1 %.
Reported alongside: the oscillation itself helps when the median time ratio of damped to decay is at
most 0.95; damped_guard is judged by the same D1, D2, Q.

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

from experiments.accelerate import AcceleratedHamerly

RESULTS = os.path.join(os.path.dirname(__file__), "results")
OUT = os.path.join(RESULTS, "oscillator_markov.csv")
PILOT = os.path.join(RESULTS, "oscillator_markov_pilot.csv")
METHODS = ("lloyd", "squarem", "decay", "damped", "damped_guard")
MAX_ITER = 5000
# fixed after the pilot (see pilot()); the criterion above was written before the pilot was run
PARAMS = dict(A=None, zeta=None, omega=None)
PILOT_GRID = [(A, z, w) for A in (0.25, 0.5, 1.0) for z in (0.1, 0.3, 0.7) for w in (0.1, 0.3, 1.0)]
PILOT_CONFIGS = [("pilot", None, None, 50, 7), ("covtype", None, None, 32, 9), ("mnist", None, None, 32, 9)]


def h_of(t, method, A, zeta, omega):
    """Scale of the Lloyd step at step t (t = 1, 2, ...)."""
    if method == "lloyd":
        return 1.0
    env = A * np.exp(-zeta * omega * t)
    if method == "decay":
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


class DampedHamerly(AcceleratedHamerly):
    """Hamerly engine whose center update is C + h(t) (G - C); plain Lloyd once a step changes no label."""

    def __init__(self, X, C0, method="damped", A=0.5, zeta=0.3, omega=0.3, guard=False):
        super().__init__(X, C0, method="lloyd")
        self.kind, self.guard = method, guard
        self.A, self.zeta, self.omega = A, zeta, omega
        self.final = method == "lloyd"
        self.final_step = None

    def _rejected(self, E):
        return self.guard and E > self.E_keep + 1e-12 * self.xsq

    def step(self):
        self.k_steps += 1
        E, G = self._energy_G()
        changed = 0
        if self.pending and self._rejected(E):             # safeguard: back to the plain step from the kept state
            self.rejected += 1
            self._reset()
            changed += self._move_to(self.G_keep)
            E, G = self._energy_G()
        self.pending = False
        self._keep(E, G)
        C = self.centers
        h = 1.0 if self.final else h_of(self.k_steps, self.kind, self.A, self.zeta, self.omega)
        scaled = h != 1.0
        self.proposals += int(scaled)
        moved = self._move_to(C + h * (G - C) if scaled else G)
        changed += moved
        self.pending = scaled
        if moved == 0 and scaled:
            # the step left every label unchanged: fix the clusters with plain k-means from here on
            self.final = True
            self.final_step = self.k_steps
            E2, G2 = self._energy_G()
            if self._rejected(E2):
                self.rejected += 1
                self._reset()
                changed += self._move_to(self.G_keep)
                E2, G2 = self._energy_G()
            self.pending = False
            self._keep(E2, G2)
            changed += self._move_to(G2)
        return changed


def engine(X, C0, method, params):
    if method == "squarem":
        return AcceleratedHamerly(X, C0, method="squarem")
    kind = "damped" if method == "damped_guard" else method
    return DampedHamerly(X, C0, method=kind, guard=method == "damped_guard", **params)


def run_one(X, C0, method, params, max_iter=MAX_ITER):
    """Run to the Lloyd fixed point; (summary, trace of (seconds, SSE of the last kept state))."""
    eng = engine(X, C0, method, params)
    trace = []
    t0 = time.perf_counter()
    it, ch = 0, -1
    while it < max_iter:
        ch = eng.step()
        it += 1
        trace.append((time.perf_counter() - t0, eng.E_keep))
        if ch == 0:
            break
    secs = time.perf_counter() - t0
    return dict(method=method, iterations=it, seconds=secs, converged=ch == 0, sse=eng.energy(), passes=eng.passes,
                proposals=eng.proposals, rejected=eng.rejected,
                final_from=getattr(eng, "final_step", None)), np.array(trace)


def time_to(trace, target):
    ok = np.flatnonzero(trace[:, 1] <= target)
    return float(trace[ok[0], 0]) if len(ok) else np.nan


def _load(cfg):
    from experiments.accelerators_markov import config_key, dataset

    name, sep, data_seed, k, seed = cfg
    X = dataset(name, sep, data_seed)
    return config_key(*cfg), X, random_centers(X, k, seed)


def _warm(X, C0):
    run_one(X[:2000], C0, "damped", dict(A=0.5, zeta=0.3, omega=0.3), max_iter=3)
    run_one(X[:2000], C0, "squarem", {}, max_iter=3)


def _row(r, base, key, cfg, X, params):
    r.update(config=key, dataset=cfg[0], n=X.shape[0], d=X.shape[1], k=cfg[3], seed=cfg[4],
             A=params.get("A"), zeta=params.get("zeta"), omega=params.get("omega"),
             time_ratio=r["seconds"] / base["seconds"], iter_ratio=r["iterations"] / base["iterations"],
             sse_vs_lloyd=r["sse"] / base["sse"] - 1)
    return r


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
                r, tr = run_one(X, C0, m, params)
                base = base or r
                rows.append(_row(r, base, key, cfg, X, params))
                print(f"{key:24s} {m:8s} A {params.get('A', '-')!s:4s} zeta {params.get('zeta', '-')!s:4s} "
                      f"omega {params.get('omega', '-')!s:4s} it {r['iterations']:5d} time {r['time_ratio']:.3f}  "
                      f"sse {r['sse_vs_lloyd']:+.1e}", flush=True)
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
            r["t_1e-3"] = time_to(traces[r["method"]], base["sse"] * (1 + 1e-3))
            r["t_1e-3_ratio"] = r["t_1e-3"] / t_base
        df = pd.DataFrame(rows)
        old = df if old is None else pd.concat([old, df], ignore_index=True)
        old.to_csv(out, index=False)
        print(f"{key} ({time.perf_counter() - t0:.0f}s)", flush=True)
        for r in rows:
            print(f"  {r['method']:13s} it {r['iterations']:5d} {r['seconds']:8.2f}s  time {r['time_ratio']:.3f}  "
                  f"t(1e-3) {r['t_1e-3_ratio']:.3f}  sse {r['sse_vs_lloyd']:+.1e}  rejected {r['rejected']}",
                  flush=True)


def report(path=OUT):
    df = pd.read_csv(path)
    p = df.pivot_table(index="config", columns="method", values="seconds")
    q = df.pivot_table(index="config", columns="method", values="sse_vs_lloyd")
    t3 = df.pivot_table(index="config", columns="method", values="t_1e-3_ratio")
    n = len(p)
    ratio = p.div(p["lloyd"], axis=0)
    pd.set_option("display.width", 250)
    print(ratio.round(3).to_string())
    print("median time ratio to Lloyd:\n" + ratio.median().round(3).to_string())
    print("median time-to-1e-3 ratio to Lloyd:\n" + t3.median().round(3).to_string())
    print("final SSE vs Lloyd (median, max):\n" + pd.DataFrame({"median": q.median(), "max": q.max()}).to_string())
    verdict = {}
    for m in ("damped", "damped_guard"):
        d1 = int((ratio[m] <= 0.8).sum())
        d2 = float((p[m] / p["squarem"]).median())
        qm, qx = float(q[m].median()), float(q[m].max())
        ok = d1 >= 2 * n / 3 and d2 <= 1.0 and qm <= 1e-3 and qx <= 1e-2
        verdict[m] = ok
        print(f"{m}: D1 {d1}/{n} at <= 0.8x Lloyd (need {int(np.ceil(2 * n / 3))}); D2 median vs SQUAREM {d2:.3f}; "
              f"Q median SSE {qm:+.2e}, max {qx:+.2e} -> meaningful {ok}")
    print(f"oscillation: median damped / decay = {float((p['damped'] / p['decay']).median()):.3f} (helps if <= 0.95)")
    return ratio, verdict


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "pilot":
        print(pilot())
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
