#!/usr/bin/env python
"""
Sparsity of the reduced (u, gamma) system: Method C against Boon-Fumagalli-Nordbotten-Yotov
(arXiv:2511.06861, RT1-L1 MS-MFE at l = 0).

Both methods: RT1 stress rows, P1d displacement, continuous P1 rotation, stress compliance
integrated with the '2l' rule (vertices 1/12, centroid 3/4), stress eliminated block by block,
joint (u, gamma) system K = B^T M^{-1} B.  They differ only in the asymmetry pairing (as tau, eta):
  C    : '2l' quadrature (Method C)
  Boon : exact (Dunavant degree 4; the integrand has degree 3), as in their eq. (6.6)-(6.7)
  Boon+beta : Boon plus their beta_sigma (asym, asym)_Q2 compliance term (Remark 2.2), which
         vanishes only for mu_c = mu; included only to show that it does not change the pattern.

Reports per N: n, nnz of the blocks uu / ug / gg, the gamma stencil against the vertex graph
(distance 1 = vertices of a common triangle), u-columns per gamma row, L2 errors (trig, poly),
and saves K to _nnz_K_<variant>_<N>.npz for the CHOLMOD fill count in cholmod_fill.py.

Run:  /Users/radu/BDM1/cpp/venv/bin/python nnz_boon.py [Ns] [jitter]
"""
import sys, time, resource
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import spike as S
import pde

def beta_term(MESH):
    Bx, By = pde.hdiv.assemble(MESH, 'RT1', 'M', order='2l')
    D = pde.int.assemble(MESH, order='2l')
    return sp.bmat([[By @ D @ By.T, -(By @ D @ Bx.T)],
                    [-(Bx @ D @ By.T), Bx @ D @ Bx.T]]).tocsc()

def build(MESH, name):
    asq = '2l' if name == 'C' else 4
    M, C, AS = S.assemble(MESH, 'P1c', asq)
    if name == 'Boon+beta':
        M = (M + beta_term(MESH)).tocsc()
    Minv, nblk = S.block_inverse(M)
    B = sp.hstack([C, AS]).tocsc()
    K = (B.T @ Minv @ B).tocsc()
    K.data[np.abs(K.data) < 1e-14 * np.abs(K.data).max()] = 0; K.eliminate_zeros()
    return dict(M=M, Minv=Minv, B=B, K=K, nblk=nblk, nu=C.shape[1], ng=AS.shape[1])

def pattern(A):
    A = sp.csr_matrix(A, copy=True); A.data[:] = 1; return A

def vertex_graphs(MESH):
    t = MESH.t[:, :3]; nt, nP = MESH.nt, MESH.np
    v2t = sp.csr_matrix((np.ones(3*nt), (t.ravel(), np.repeat(np.arange(nt), 3))), shape=(nP, nt))
    A1 = pattern(v2t @ v2t.T)                 # distance <= 1 (incl. self)
    A2 = pattern(A1 @ A1)                     # distance <= 2
    return v2t, A1, A2

def stencil(MESH, sy):
    K = sy['K'].tocsr(); nu = sy['nu']
    Kgg = pattern(K[nu:, nu:]); Kug = pattern(K[:nu, nu:])
    v2t, A1, A2 = vertex_graphs(MESH)
    gg_rows = np.diff(Kgg.indptr)
    out1 = (Kgg - Kgg.multiply(A1)).nnz       # gamma entries beyond distance 1
    out2 = (Kgg - Kgg.multiply(A2)).nnz       # beyond distance 2
    # u columns per gamma row, and how many triangles they belong to
    ug_rows = np.diff(Kug.T.tocsr().indptr)
    return dict(gg_mean=gg_rows.mean(), gg_max=gg_rows.max(), gg_beyond1=out1, gg_beyond2=out2,
                ug_mean=ug_rows.mean(), ug_max=ug_rows.max())

def blocks(sy):
    K = sy['K'].tocsr(); nu = sy['nu']
    return K[:nu, :nu].nnz, 2*K[:nu, nu:].nnz, K[nu:, nu:].nnz

def run(Ns, jit, err_max=64):
    names = ['C', 'Boon', 'Boon+beta']
    sols = {s: S.make_solution(*S.SOLUTIONS[s]) for s in ('trig', 'poly')}
    for N in Ns:
        MESH = S.square_mesh(N, jitter=jit)
        print(f"\n=== N = {N}, jitter = {jit}: {MESH.np} vertices, {MESH.nt} triangles ===", flush=True)
        Kuu = {}
        for name in names:
            t0 = time.time(); sy = build(MESH, name)
            K = sy['K']; uu, ug, gg = blocks(sy); st = stencil(MESH, sy)
            Kuu[name] = sy['K'][:sy['nu'], :sy['nu']]
            print(f"  {name:10s} n = {K.shape[0]:7d}  nnz = {K.nnz:9d}  nnz/row {K.nnz/K.shape[0]:6.1f}"
                  f"  | uu {uu:9d}  ug+gu {ug:9d}  gg {gg:8d}"
                  f"  | gamma row: {st['gg_mean']:5.2f} gamma cols (max {st['gg_max']}),"
                  f" {st['ug_mean']:5.1f} u cols (max {st['ug_max']});"
                  f" gg entries beyond dist 1: {st['gg_beyond1']}, beyond dist 2: {st['gg_beyond2']}"
                  f"  [{time.time()-t0:.1f}s]", flush=True)
            sp.save_npz(f"_nnz_K_{name}_{N}.npz", K.tocsc())
            if N <= err_max and name != 'Boon+beta':
                for sname, sol in sols.items():
                    x, sig = S.solve(MESH, dict(pin=False), sy, sol)
                    e = S.errors(MESH, dict(rot='P1c'), sol, x, sig, sy['nu'])
                    print(f"      {sname:4s} errors: sigma {e[0]:.3e}  u {e[1]:.3e}  gamma {e[2]:.3e}", flush=True)
        d = abs(Kuu['C'] - Kuu['Boon']).max() / abs(Kuu['C']).max()
        print(f"  K_uu identical in C and Boon: rel. max diff {d:.1e}")
        print(f"  peak RSS so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GiB", flush=True)

if __name__ == '__main__':
    t0 = time.time()
    Ns = tuple(int(a) for a in sys.argv[1].split(',')) if len(sys.argv) > 1 else (8, 16, 32)
    jit = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    run(Ns, jit)
    print(f"\n[{time.time()-t0:.1f}s]")
