"""Exploratory: stop when the representatives' (relative) move is small, finish with the window Markov chains.
Pilot configurations only (outside the 28-configuration grid); parameters not tuned (A 0.5, zeta 0.3, omega 0.3)."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT)
from threadpoolctl import threadpool_limits
from experiments.oscillator_markov import run_one, _load, _warm, PILOT_CONFIGS
p = dict(A=0.5, zeta=0.3, omega=0.3)
rows = []
for cfg in PILOT_CONFIGS:
    key, X, C0 = _load(cfg)
    with threadpool_limits(limits=1, user_api="blas"):
        _warm(X, C0)
        base, _ = run_one(X, C0, "lloyd", p)
        for m in ("lloyd_markov", "damped"):
            r, _ = run_one(X, C0, m, p)
            for st in r["stops"]:
                rows.append(dict(config=key, method=m, conv_it=r["iterations"], conv_time=r["conv_seconds"] / base["seconds"],
                                 sse_conv_vs_lloyd=r["sse_converged"] / base["sse"] - 1, **{k: v for k, v in st.items()},
                                 time_vs_lloyd_conv=st["seconds"] / base["seconds"]))
df = pd.DataFrame(rows)
df["sse_keep_vs_own"] = df.sse_keep / (df.sse_conv_vs_lloyd + 1) / df.sse_keep * 0  # placeholder
pd.set_option("display.width", 250)
cols = ["config", "method", "conv_it", "conv_time", "sse_conv_vs_lloyd", "tau", "t", "time_vs_lloyd_conv", "unstable",
        "err_keep", "err_markov"]
print(df[cols].round(4).to_string(index=False))
df.to_csv(os.path.join(HERE, "out", "shiftstop.csv"), index=False)
