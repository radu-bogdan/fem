#!/usr/bin/env python
"""
CHOLMOD fill and timings for the reduced (u, gamma) systems saved by nnz_boon.py
(Method C against Boon et al.'s exact pairing).  Same SPD matrix size in both.

Run (needs scikit-sparse):
  /Users/radu/Documents/MATLAB/TeX/PAPERS/paired.edge.lumping.rt0/explorer/.venv/bin/python cholmod_fill.py [Ns]
"""
import sys, time, resource
import numpy as np
import scipy.sparse as sp
from sksparse.cholmod import cho_factor

def best(f, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t0)
    return min(ts), r

Ns = tuple(int(a) for a in sys.argv[1].split(',')) if len(sys.argv) > 1 else (16, 32, 64)
for N in Ns:
    print(f"\n=== N = {N} ===")
    for name in ('C', 'Boon'):
        K = sp.load_npz(f"_nnz_K_{name}_{N}.npz").tocsc()
        K = ((K + K.T) / 2).tocsc()
        b = np.random.default_rng(0).standard_normal(K.shape[0])
        for ordering in ('amd', 'metis'):
            tf, F = best(lambda: cho_factor(K, order=ordering))
            ts, x = best(lambda: F.solve(b))
            res = np.linalg.norm(K @ x - b) / np.linalg.norm(b)
            nL = F.nnz() if callable(F.nnz) else F.nnz
            print(f"  {name:5s} {ordering:5s} n = {K.shape[0]:6d}  nnz(K) = {K.nnz:8d}  nnz(L) = {nL:9d}"
                  f"  factor {tf*1e3:8.1f} ms  solve {ts*1e3:6.1f} ms  residual {res:.1e}", flush=True)
    print(f"  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GiB")
