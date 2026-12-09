"""Damped-oscillator pseudo representatives: overshoot first, settle later.

Proposal (the author's): at every Lloyd step, take the pseudo representative (the long-run point of
each center's chain, as Markov-K-means 0.4 computes it at the end of a run) and move toward it by a
factor that follows a damped harmonic oscillator, so that the centers overshoot early and settle
as the run goes on.

    step t      G_t = centroids of the labels induced by the current centers C_t   (Lloyd map)
                P_t = pseudo representatives: per center, the fixed point a / (1 - rho) of the
                      AR(1) map G = a + rho C fitted by least squares to the last W = 10 pairs
                      (C_s, G_s) and the current one; rho clipped to [0, 0.95] (as in 0.4)
                C_{t+1} = G_t + h(t) (P_t - G_t)
    h(t)        oscillator     1 + A exp(-zeta omega t) cos(omega sqrt(1 - zeta^2) t), clipped at 0
                decay          1 + A exp(-zeta omega t)      (the same envelope without the oscillation)
                chain1         1                              (the pseudo representative at every step)
                lloyd          0                              (plain Lloyd)

A fixed point of Lloyd's map is a fixed point of every variant (there G = C and P = C), so all
of them stop at a Lloyd fixed point (labels unchanged under their centroids). All run on the
Hamerly engine of experiments/accelerate.py with its safeguard: a proposal is kept only if the
energy (the SSE of the centers with the labels they induce) does not rise, else the step falls
back to the plain Lloyd step from the last kept state. "oscillator_raw" is the oscillator
without the safeguard (every proposal kept). SQUAREM (scheme S3, Varadhan & Roland 2008) on the
same engine is the existing extrapolation to beat (the fastest in experiments/accelerate.py).

    configurations  the 28 exact configurations of section 15 (experiments/accelerators_markov.py):
                    GMM 10^6 x 16 (k = 50, two separations x two seeds), covtype, MNIST
                    (k = 16, 64, 256; seeds 0-2), USCensus1990 (k = 16, 64; seeds 0-2); k-means++
                    seeding; one BLAS thread, numba threads as available
    parameters      A, zeta, omega chosen on three pilot configurations that are not in the grid
                    (GMM 2 x 10^5 sep 1.5, covtype k = 32 seed 9, MNIST k = 32 seed 9) from
                    A in {0.5, 1, 2}, zeta in {0.1, 0.3, 0.7}, omega in {0.1, 0.3, 1} rad per
                    iteration: the smallest median time-to-convergence ratio to Lloyd; then fixed
    measures        time and iterations to convergence (the Lloyd fixed point); time to an
                    energy within 10^-3 of Lloyd's final SSE; final SSE relative to Lloyd's

Pre-registered criterion (fixed before the main runs, after the pilot). The oscillator is a
meaningful acceleration when all of
    O1  its time to convergence is at most 0.8x plain Lloyd's in at least 2/3 of the 28 configurations,
    O2  its median time ratio to SQUAREM is at most 1.0 (not slower than the existing extrapolation),
    Q   its final SSE is at most Lloyd's + 0.1 % in every configuration.
Reported alongside (not part of the verdict): O3 the oscillation itself helps when the median time
ratio of oscillator to decay is at most 0.95, and of oscillator to chain1 at most 0.95.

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
METHODS = ("lloyd", "squarem", "chain1", "decay", "oscillator", "oscillator_raw")
WINDOW, RHO_MAX = 10, 0.95
MAX_ITER = 5000
# fixed after the pilot (see pilot()); the criterion above was written before the pilot was run
PARAMS = dict(A=None, zeta=None, omega=None)
PILOT_GRID = [(A, z, w) for A in (0.5, 1.0, 2.0) for z in (0.1, 0.3, 0.7) for w in (0.1, 0.3, 1.0)]
PILOT_CONFIGS = [("pilot", None, None, 50, 7), ("covtype", None, None, 32, 9), ("mnist", None, None, 32, 9)]


def h_of(t, method, A, zeta, omega):
    if method == "chain1":
        return 1.0
    env = A * np.exp(-zeta * omega * t)
    if method == "decay":
        return 1.0 + env
    return max(0.0, 1.0 + env * np.cos(omega * np.sqrt(max(1.0 - zeta * zeta, 0.0)) * t))


def fixed_point(Cs, Gs, rho_max=RHO_MAX):
    """Per center, the fixed point a / (1 - rho) of the map G = a + rho C fitted to the pairs (C_s, G_s)."""
    x, y = np.asarray(Cs), np.asarray(Gs)
    mx, my = x.mean(0), y.mean(0)
    num = ((x - mx) * (y - my)).sum((0, 2))
    den = ((x - mx) ** 2).sum((0, 2))
    rho = np.clip(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), 0.0, rho_max)
    return (my - rho[:, None] * mx) / (1.0 - rho)[:, None]


class OscillatorHamerly(AcceleratedHamerly):
    """AcceleratedHamerly with the damped-oscillator pseudo representative (and its controls)."""

    def __init__(self, X, C0, method="oscillator", A=1.0, zeta=0.3, omega=0.3, guard=True):
        base = "lloyd" if method in ("chain1", "decay", "oscillator") else method
        super().__init__(X, C0, method=base, memory=WINDOW, period=WINDOW)
        self.kind = method
        self.A, self.zeta, self.omega, self.guard = A, zeta, omega, guard

    def _propose(self):
        if self.kind not in ("chain1", "decay", "oscillator"):
            return super()._propose()
        C, G = self.hist[-1]
        if len(self.hist) < 2:
            return G, False
        h = self.hist[-WINDOW:]
        P = fixed_point([c for c, _ in h], [g for _, g in h])
        f = h_of(self.k_steps, self.kind, self.A, self.zeta, self.omega)
        return G + f * (P - G), f != 0.0

    def step(self):
        if self.guard:
            return super().step()
        self.k_steps += 1
        E, G = self._energy_G()
        self._keep(E, G)
        C_next, accel = self._propose()
        self.proposals += int(accel)
        moved = self._move_to(C_next)
        if moved == 0 and accel:                 # labels unchanged under the proposal: settle with a Lloyd step
            E2, G2 = self._energy_G()
            self._keep(E2, G2)
            moved += self._move_to(G2)
        return moved


def engine(X, C0, method, params):
    if method in ("lloyd", "squarem"):
        return AcceleratedHamerly(X, C0, method=method)
    kind = "oscillator" if method == "oscillator_raw" else method
    return OscillatorHamerly(X, C0, method=kind, guard=method != "oscillator_raw", **params)


def run_one(X, C0, method, params, max_iter=MAX_ITER):
    """Run to the Lloyd fixed point; (summary, trace of (seconds, energy of the last kept state))."""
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
    E = eng.energy()
    return dict(method=method, iterations=it, seconds=secs, converged=ch == 0, sse=E, passes=eng.passes,
                proposals=eng.proposals, rejected=eng.rejected), np.array(trace)


def time_to(trace, target):
    ok = np.flatnonzero(trace[:, 1] <= target)
    return float(trace[ok[0], 0]) if len(ok) else np.nan


def run_config(cfg, methods, params, warm=True):
    from sklearn.cluster import kmeans_plusplus
    from threadpoolctl import threadpool_limits

    from experiments.accelerators_markov import config_key, dataset

    name, sep, data_seed, k, seed = cfg
    key = config_key(name, sep, data_seed, k, seed)
    X = dataset(name, sep, data_seed)
    C0, _ = kmeans_plusplus(X, k, random_state=seed)
    rows, traces = [], {}
    with threadpool_limits(limits=1, user_api="blas"):
        if warm:                                  # compile the kernels outside the timed runs
            run_one(X[:2000], C0, "oscillator", params, max_iter=3)
            run_one(X[:2000], C0, "squarem", params, max_iter=3)
        for m in methods:
            r, tr = run_one(X, C0, m, params)
            r.update(config=key, dataset=name, n=X.shape[0], d=X.shape[1], k=k, seed=seed, **params)
            rows.append(r)
            traces[m] = tr
    base = next(r for r in rows if r["method"] == "lloyd")
    for r in rows:
        r["time_ratio"] = r["seconds"] / base["seconds"]
        r["iter_ratio"] = r["iterations"] / base["iterations"]
        r["sse_vs_lloyd"] = r["sse"] / base["sse"] - 1
        r["t_1e-3"] = time_to(traces[r["method"]], base["sse"] * (1 + 1e-3))
        r["t_1e-3_ratio"] = r["t_1e-3"] / time_to(traces["lloyd"], base["sse"] * (1 + 1e-3))
    return rows


def pilot():
    """Choose (A, zeta, omega) on configurations outside the grid; Lloyd, SQUAREM and chain1 once per configuration."""
    from sklearn.cluster import kmeans_plusplus
    from threadpoolctl import threadpool_limits

    from experiments.accelerators_markov import GRID, config_key, dataset

    assert not set(PILOT_CONFIGS) & set(GRID)
    rows = []
    for cfg in PILOT_CONFIGS:
        name, sep, data_seed, k, seed = cfg
        key = config_key(*cfg)
        X = dataset(name, sep, data_seed)
        C0, _ = kmeans_plusplus(X, k, random_state=seed)
        with threadpool_limits(limits=1, user_api="blas"):
            run_one(X[:2000], C0, "oscillator", dict(A=1.0, zeta=0.3, omega=0.3), max_iter=3)
            run_one(X[:2000], C0, "squarem", {}, max_iter=3)
            runs = [(m, {}) for m in ("lloyd", "squarem", "chain1")]
            runs += [("oscillator", dict(A=A, zeta=z, omega=w)) for A, z, w in PILOT_GRID]
            base = None
            for m, params in runs:
                r, _ = run_one(X, C0, m, params if m != "chain1" else dict(A=0.0, zeta=0.0, omega=0.0))
                base = base or r
                r.update(config=key, A=params.get("A"), zeta=params.get("zeta"), omega=params.get("omega"),
                         time_ratio=r["seconds"] / base["seconds"], iter_ratio=r["iterations"] / base["iterations"],
                         sse_vs_lloyd=r["sse"] / base["sse"] - 1)
                rows.append(r)
                print(f"{key:24s} {m:10s} A {params.get('A', '-')!s:4s} zeta {params.get('zeta', '-')!s:4s} "
                      f"omega {params.get('omega', '-')!s:4s} it {r['iterations']:5d} time {r['time_ratio']:.3f}  "
                      f"sse {r['sse_vs_lloyd']:+.1e}  rejected {r['rejected']}", flush=True)
                pd.DataFrame(rows).to_csv(PILOT, index=False)
    return pick(pd.DataFrame(rows))


def pick(df):
    o = df[df.method == "oscillator"]
    s = o.groupby(["A", "zeta", "omega"]).time_ratio.median().sort_values()
    print(s.head(10).round(3).to_string())
    A, z, w = s.index[0]
    return dict(A=float(A), zeta=float(z), omega=float(w))


def run(out=OUT, methods=METHODS):
    from experiments.accelerators_markov import GRID

    if PARAMS["A"] is None:
        raise SystemExit("fix PARAMS from the pilot first")
    old = pd.read_csv(out) if os.path.exists(out) else None
    done = set(old.config) if old is not None else set()
    from experiments.accelerators_markov import config_key

    for cfg in GRID:
        key = config_key(*cfg)
        if key in done:
            continue
        t0 = time.perf_counter()
        rows = run_config(cfg, methods, PARAMS)
        df = pd.DataFrame(rows)
        old = df if old is None else pd.concat([old, df], ignore_index=True)
        old.to_csv(out, index=False)
        print(f"{key} ({time.perf_counter() - t0:.0f}s)", flush=True)
        for r in rows:
            print(f"  {r['method']:15s} it {r['iterations']:5d} {r['seconds']:8.2f}s  time {r['time_ratio']:.3f}  "
                  f"t(1e-3) {r['t_1e-3_ratio']:.3f}  sse {r['sse_vs_lloyd']:+.1e}  rejected {r['rejected']}",
                  flush=True)


def summary(df):
    p = df.pivot_table(index="config", columns="method", values="seconds")
    q = df.pivot_table(index="config", columns="method", values="sse_vs_lloyd")
    t3 = df.pivot_table(index="config", columns="method", values="t_1e-3_ratio")
    return p, q, t3


def report(path=OUT):
    df = pd.read_csv(path)
    p, q, t3 = summary(df)
    n = len(p)
    ratio = p.div(p["lloyd"], axis=0)
    pd.set_option("display.width", 250)
    print(ratio.round(3).to_string())
    print("median time ratio to Lloyd:\n" + ratio.median().round(3).to_string())
    print("median time-to-1e-3 ratio to Lloyd:\n" + t3.median().round(3).to_string())
    o1 = int((ratio["oscillator"] <= 0.8).sum())
    o2 = float((p["oscillator"] / p["squarem"]).median())
    qq = float(q["oscillator"].max())
    o3d = float((p["oscillator"] / p["decay"]).median())
    o3c = float((p["oscillator"] / p["chain1"]).median())
    print(f"O1 oscillator <= 0.8x Lloyd in {o1}/{n} (need {int(np.ceil(2 * n / 3))}) -> {o1 >= 2 * n / 3}")
    print(f"O2 median oscillator / SQUAREM = {o2:.3f} (need <= 1.0) -> {o2 <= 1.0}")
    print(f"Q  max final SSE vs Lloyd = {qq:+.2e} (need <= +1e-3) -> {qq <= 1e-3}")
    print(f"meaningful: {o1 >= 2 * n / 3 and o2 <= 1.0 and qq <= 1e-3}")
    print(f"O3 median oscillator / decay = {o3d:.3f}, oscillator / chain1 = {o3c:.3f} (oscillation helps if both <= 0.95)")
    print(f"oscillator_raw: median time ratio {ratio['oscillator_raw'].median():.3f}, "
          f"max SSE vs Lloyd {q['oscillator_raw'].max():+.2e}, not converged "
          f"{int((~df[df.method == 'oscillator_raw'].converged.astype(bool)).sum())}")
    return ratio


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "pilot":
        print(pilot())
    elif cmd == "run":
        run()
    elif cmd == "report":
        report()
