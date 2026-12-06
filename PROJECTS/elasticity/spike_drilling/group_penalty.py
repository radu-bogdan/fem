#!/usr/bin/env python
"""
Grouped rotation penalty for the RT1^2 - P1d^2 - P1+ weak-symmetry scheme ('2l' lumping),
2026-12-06.

Question: does the idea of the P2 mass-lumping note (lagrange.lumping/p2_note: compare a
nodal value with an affine reconstruction from a few nearby values, and group the stencils
so that the matrix stays block diagonal) remove the spurious kernel of the P1+ scheme while
the rotation can still be eliminated locally (displacement-only system) and all three
variables converge with order two?

Penalty on the rotation only (no displacement involved):

    s(g, e) = 2 mu delta  sum_groups  sum_{i in group}  w_i r_i(g) r_i(e)

  nodes of a group: its vertices (value g(v) = vertex dof) and the centroids of its
  triangles (value g(m_T) = bubble dof / 27); weights w = |T| at a centroid and
  (area of the vertex patch)/3 at a vertex; P_g = w-weighted least-squares affine fit.
  kind 'full': r_i = g_i - (P_g g)(x_i) for all nodes of the group;
  kind 'vert': r_v = g(v) - (P_g^c g)(v) at the vertices of the group only, with the
               affine fit P_g^c taken from the centroid values of the group.
  Groups: triangles are aggregated greedily (a seed triangle together with its edge
  neighbours; leftovers join an adjacent group); every vertex joins one group that contains
  a triangle of its star (vertices with the fewest choices first, then the group with the
  fewest vertices so far).

The residuals vanish on affine rotations, so the penalty is consistent of order h^2; the
kernel mode (1 at the vertices, -1/3 at the centroids) has residual 4/3 at every vertex.
K_gg is diagonal for P1+ with '2l', S_gg is block diagonal with one block per group, so the
rotation is still eliminated group by group.

Run:  /Users/radu/BDM1/cpp/venv/bin/python group_penalty.py gates|stab|rates|cost [Ns] [names]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
import spike as S

mu = S.mu

# ============================================================================
# groups
# ============================================================================
def tri_neighbours(MESH):
    t = MESH.t[:, :3]; nt = MESH.nt
    E = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
    owner = np.tile(np.arange(nt), 3)
    key = E[:, 0] * MESH.np + E[:, 1]
    o = np.argsort(key, kind='stable'); ks = key[o]
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    nb = [[] for _ in range(nt)]
    for i, j in zip(owner[o[same]], owner[o[same + 1]]):
        nb[i].append(j); nb[j].append(i)
    return nb

def boundary_distance(nb):
    nt = len(nb); d = np.full(nt, -1)
    front = [k for k in range(nt) if len(nb[k]) < 3]
    d[front] = 0
    while front:
        new = []
        for k in front:
            for j in nb[k]:
                if d[j] < 0:
                    d[j] = d[k] + 1; new.append(j)
        front = new
    return d

def make_groups(MESH, order='index'):
    nt, nP = MESH.nt, MESH.np; t = MESH.t[:, :3]
    nb = tri_neighbours(MESH)
    seq = np.argsort(-boundary_distance(nb), kind='stable') if order == 'insideout' else np.arange(nt)
    gid = np.full(nt, -1); groups = []
    for k in seq:
        if gid[k] < 0 and all(gid[j] < 0 for j in nb[k]):
            members = [k] + nb[k]; gid[members] = len(groups); groups.append(members)
    for k in seq:
        if gid[k] < 0:
            g = min((gid[j] for j in nb[k] if gid[j] >= 0), key=lambda c: (len(groups[c]), c))
            groups[g].append(k); gid[k] = g
    star = [[] for _ in range(nP)]
    for k in range(nt):
        for v in t[k]:
            star[v].append(k)
    cand = [sorted(set(gid[star[v]])) for v in range(nP)]
    vg = np.full(nP, -1); nv = np.zeros(len(groups), dtype=int)
    for v in sorted(range(nP), key=lambda v: (len(cand[v]), v)):
        g = min(cand[v], key=lambda c: (nv[c], c)); vg[v] = g; nv[g] += 1
    verts = [[] for _ in groups]
    for v in range(nP):
        verts[vg[v]].append(v)
    return [np.array(g) for g in groups], [np.array(v, dtype=int) for v in verts]

def group_penalty(MESH, groups, verts, delta, kind):
    nP, nt = MESH.np, MESH.nt; p = MESH.p; t = MESH.t[:, :3]
    area, _, _ = S.tri_geom(MESH)
    cen = p[t].mean(axis=1)
    wv = np.bincount(t.ravel(), weights=np.repeat(area / 3, 3), minlength=nP)
    R, C, V = [], [], []
    for tris, vs in zip(groups, verts):
        xs = np.r_[p[vs], cen[tris]]; w = np.r_[wv[vs], area[tris]]
        dof = np.r_[vs, nP + tris]; scale = np.r_[np.ones(len(vs)), np.full(len(tris), 1 / 27)]
        xc = xs.mean(axis=0); h = np.sqrt(area[tris].mean())
        Phi = np.c_[np.ones(len(xs)), (xs - xc) / h]
        nvg = len(vs)
        if kind == 'full':
            Wd = np.diag(w)
            Sg = Wd - Wd @ Phi @ np.linalg.solve(Phi.T @ Wd @ Phi, Phi.T @ Wd)
        else:
            Pc, wc = Phi[nvg:], w[nvg:]
            fit = Phi[:nvg] @ np.linalg.solve(Pc.T @ (wc[:, None] * Pc), (wc[:, None] * Pc).T)
            L = np.c_[np.eye(nvg), -fit]
            Sg = L.T @ (w[:nvg, None] * L)
        Sg = 2 * mu * delta * scale[:, None] * Sg * scale[None, :]
        R.append(np.repeat(dof, len(dof))); C.append(np.tile(dof, len(dof))); V.append(Sg.ravel())
    n = nP + nt
    return sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n, n))

# ============================================================================
# variants: spike.py's for reference, plus the grouped penalties
# ============================================================================
GV = {
    'G-full d=0.1': dict(kind='full', d=0.1, order='index'),
    'G-full d=1':   dict(kind='full', d=1.0, order='index'),
    'G-full d=10':  dict(kind='full', d=10.0, order='index'),
    'G-vert d=1':   dict(kind='vert', d=1.0, order='index'),
    'G-vert d=10':  dict(kind='vert', d=10.0, order='index'),
    'G-full io d=1': dict(kind='full', d=1.0, order='insideout'),
}

def variant(name):
    if name in GV:
        return dict(rot='P1+', asq='2l', R=None, d=GV[name]['d'], pin=False, **{k: GV[name][k] for k in ('kind', 'order')})
    return dict(S.VARIANTS[name])

def build(MESH, name):
    v = variant(name)
    if 'kind' not in v:
        return v, S.build(MESH, v)
    M, Cm, AS = S.assemble(MESH, 'P1+', '2l')
    Minv, nblk = S.block_inverse(M)
    B = sp.hstack([Cm, AS]).tocsc()
    K = (B.T @ Minv @ B).tocsc()
    groups, verts = make_groups(MESH, v['order'])
    Sg = group_penalty(MESH, groups, verts, v['d'], v['kind'])
    nu = Cm.shape[1]
    K = (K + sp.block_diag([sp.csc_matrix((nu, nu)), Sg])).tocsc()
    return v, dict(M=M, Minv=Minv, B=B, K=K, nblk=nblk, nu=nu, ng=AS.shape[1],
                   groups=groups, verts=verts, Sg=Sg)

def reduce_u(sys_):
    """Eliminate gamma block by block; returns S_u, number and largest size of gamma blocks."""
    K = sys_['K']; nu = sys_['nu']
    Kgg = K[nu:, nu:].tocsr(); Kug = K[:nu, nu:]
    A = Kgg.copy(); A.data[np.abs(A.data) < 1e-13 * np.abs(A.data).max()] = 0; A.eliminate_zeros()
    nc, lab = connected_components(A, directed=False)
    Ginv, _ = S.block_inverse(Kgg)
    Su = (K[:nu, :nu] - Kug @ Ginv @ Kug.T).tocsc()
    Su.data[np.abs(Su.data) < 1e-14 * np.abs(Su.data).max()] = 0; Su.eliminate_zeros()
    return Su, nc, np.bincount(lab).max()

# ============================================================================
# gates
# ============================================================================
def interp_P1plus(MESH, fn):
    p = MESH.p; t = MESH.t[:, :3]; cen = p[t].mean(axis=1)
    return np.r_[S.ev(fn, p[:, 0], p[:, 1]), 27 * S.ev(fn, cen[:, 0], cen[:, 1])]

def run_gates():
    print("GATE 1: groups (sizes), penalty zero on affine, O(h^2) on smooth, sees the kernel mode")
    for jit in (0.0, 0.25):
        for N in (4, 8, 16, 32):
            MESH = S.square_mesh(N, jitter=jit); nP, nt = MESH.np, MESH.nt
            groups, verts = make_groups(MESH)
            nts = np.array([len(g) for g in groups]); nvs = np.array([len(v) for v in verts])
            Sf = group_penalty(MESH, groups, verts, 1.0, 'full'); Sv = group_penalty(MESH, groups, verts, 1.0, 'vert')
            aff = interp_P1plus(MESH, lambda x, y: 1 + 2 * x - 3 * y)
            smo = interp_P1plus(MESH, lambda x, y: np.sin(np.pi * x) * np.cos(2 * np.pi * y))
            xi = np.r_[np.ones(nP), -27 / 3 * np.ones(nt)]
            q = lambda A, x: np.sqrt(max(x @ (A @ x), 0.0))
            print(f"  jit={jit} N={N:3d}: groups {len(groups):5d}  tri/group {nts.min()}-{nts.max()}"
                  f"  vert/group {nvs.min()}-{nvs.max()}  block {(nts + nvs).max()}"
                  f" | full: aff {q(Sf, aff):.1e} smooth {q(Sf, smo):.2e} xi {q(Sf, xi):.2e}"
                  f" | vert: aff {q(Sv, aff):.1e} smooth {q(Sv, smo):.2e} xi {q(Sv, xi):.2e}")
    print("GATE 2: kernel gone (lambda_1, lambda_2 of (K+S, N_uv)), gamma blocks, displacement-only == full")
    sol = S.make_solution(*S.SOLUTIONS['poly'])
    for jit in (0.0, 0.25):
        MESH = S.square_mesh(8, jitter=jit)
        for name in ('B   (P1+, pinned)', 'G-full d=1', 'G-vert d=1'):
            v, sy = build(MESH, name)
            e = S.low_eigs(sy['K'], S.mass_uv(MESH, 'P1+'), k=2)
            Su, nc, mx = reduce_u(sy)
            msg = ''
            if name != 'B   (P1+, pinned)':
                x, _ = S.solve(MESH, v, sy, sol)
                uu = spla.spsolve(Su, S.rhs(MESH, sol))
                msg = f"|u_disp-only - u_full|/|u| = {np.linalg.norm(uu - x[:sy['nu']]) / np.linalg.norm(x[:sy['nu']]):.1e}"
            print(f"  jit={jit} {name:20s} lambda = {e[0]:.2e} {e[1]:.2e}  gamma blocks {nc} (max {mx})  {msg}")

# ============================================================================
# experiments
# ============================================================================
def run_stab(names, Ns=(4, 8, 16, 32), jitters=(0.0, 0.25)):
    for jit in jitters:
        print(f"\n=== STABILITY jitter={jit}: sqrt(lambda_1), sqrt(lambda_2) of (K+S) x = lambda N x ===")
        print(f"{'variant':24s}" + "".join(f"  N={N:<14d}" for N in Ns))
        for name in names:
            row = []
            for N in Ns:
                MESH = S.square_mesh(N, jitter=jit)
                v, sy = build(MESH, name)
                e = S.low_eigs(sy['K'], S.mass_uv(MESH, v['rot']), k=2)
                row.append(np.sqrt(np.maximum(e, 0)))
            print(f"{name:24s}" + "".join(f"  {a[0]:.2e} {a[1]:.2e}" for a in row), flush=True)

def run_rates(names, Ns=(4, 8, 16, 32, 64), sols=('trig', 'poly'), jitters=(0.0, 0.25)):
    for jit in jitters:
        for sname in sols:
            sol = S.make_solution(*S.SOLUTIONS[sname])
            print(f"\n=== RATES solution={sname} jitter={jit}  [sigma u gamma(whole domain) | gi = gamma interior] ===")
            E = {n: [] for n in names}
            for N in Ns:
                MESH = S.square_mesh(N, jitter=jit)
                for n in names:
                    v, sy = build(MESH, n)
                    x, sig = S.solve(MESH, v, sy, sol)
                    E[n].append(S.errors(MESH, v, sol, x, sig, sy['nu']))
            for n in names:
                e = np.array(E[n]); r = np.log2(e[:-1] / e[1:])
                print(f"  {n:22s} err(fin) sig {e[-1, 0]:.2e} u {e[-1, 1]:.2e} g {e[-1, 2]:.2e} | rates "
                      + " ".join(f"[{a:4.2f} {b:4.2f} {c:4.2f} | gi {d:4.2f}]" for a, b, c, d in r), flush=True)

def run_cost(names, Ns=(16, 32, 64), jit=0.25):
    print(f"\n=== COST jitter={jit}: system that is actually solved ===")
    for N in Ns:
        MESH = S.square_mesh(N, jitter=jit)
        for name in names:
            v, sy = build(MESH, name)
            if name.startswith('C'):
                K = sy['K']; K = K.copy(); K.data[np.abs(K.data) < 1e-14 * np.abs(K.data).max()] = 0; K.eliminate_zeros()
                print(f"  N={N:3d} {name:22s} joint (u, gamma): n = {K.shape[0]:6d}  nnz = {K.nnz:8d}  nnz/row {K.nnz / K.shape[0]:5.1f}")
            else:
                Su, nc, mx = reduce_u(sy)
                print(f"  N={N:3d} {name:22s} displacement only: n = {Su.shape[0]:6d}  nnz = {Su.nnz:8d}  nnz/row {Su.nnz / Su.shape[0]:5.1f}"
                      f"   (gamma blocks: {nc}, largest {mx})", flush=True)

if __name__ == '__main__':
    t0 = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else 'gates'
    Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else None
    names = sys.argv[3].split(';') if len(sys.argv) > 3 else None
    if what == 'gates':
        run_gates()
    elif what == 'stab':
        run_stab(names or ['C   (P1c, ref)', 'B   (P1+, pinned)', 'G-full d=0.1', 'G-full d=1', 'G-full d=10',
                           'G-vert d=1', 'G-vert d=10'], Ns=Ns or (4, 8, 16, 32))
    elif what == 'rates':
        run_rates(names or ['C   (P1c, ref)', 'B+patch d=1', 'G-full d=1', 'G-vert d=1'], Ns=Ns or (4, 8, 16, 32, 64))
    elif what == 'cost':
        run_cost(names or ['C   (P1c, ref)', 'B+patch d=1', 'B+edge  d=1', 'G-full d=1', 'G-vert d=1'], Ns=Ns or (16, 32, 64))
    print(f"\n[{time.time() - t0:.1f}s]")
