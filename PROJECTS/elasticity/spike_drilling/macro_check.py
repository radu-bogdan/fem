#!/usr/bin/env python
"""
Local (macroelement) condition for the grouped rotation penalty (2026-12-06).

The weak inf-sup condition of the RT1^2 - P1d^2 - P1+ scheme with the grouped penalty follows,
by Stenberg's macroelement technique, from a condition on every group G (macroelement M_G =
union of the triangles of G):

  (M)  eta in P1+|_{M_G},  (div phi, eta)_{h,M_G} = 0 for all phi in P2c^2 cap H^1_0(M_G)
       and  s_G(eta, eta) = 0    ==>   eta is constant on M_G,

where (., .)_h is the '2l' rule (vertices |T|/12, centroid 3|T|/4) and the data of eta on M_G
are its values at the vertices of the triangles of G (owned and foreign) and at their
centroids.  The quantitative version is the local constant

  beta_G^2 = min_{eta perp 1}  [ sup_phi (div phi, eta)_{h,M_G}^2 / |phi|_{1,M_G}^2 + s_G(eta,eta)/(2 mu) ]
                               / ||eta||_{h,M_G}^2 ,

which is invariant under scaling of M_G.  The weak inf-sup constant of the scheme is bounded
below in terms of min_G beta_G, the shape regularity and the P2-P0 constant.

Reports per mesh: group sizes (triangles, owned vertices, foreign vertices, P2 test dofs),
the number of groups whose local kernel is larger than the constants, and min / quantiles of
beta_G for delta = 0.1, 1, 10.

Run:  ../.venv/bin/python macro_check.py [kinds] [Ns] [group|nbr]
"""
import sys, time
import numpy as np
import scipy.linalg as sla
import spike as S
import group_penalty as G
import meshes

FREE_ON_DOMAIN_BOUNDARY = True        # test fields need not vanish on the boundary of Omega (stress has no BC)
DOMAIN_BD = set()

def set_domain_boundary(MESH):
    global DOMAIN_BD
    DOMAIN_BD = set(tuple(sorted(e)) for e in MESH.e[:, :2].tolist())

BARY = np.r_[np.eye(3), np.full((1, 3), 1/3)]          # 2l points: vertices, centroid
QW = np.r_[1/12, 1/12, 1/12, 3/4]
LOC_EDGES = [(0, 1), (1, 2), (2, 0)]

def p2_grads(b, gl):
    """Gradients of the 6 scalar P2 basis functions (3 vertex, 3 edge) at barycentric b; gl: 3x2."""
    g = [(4*b[i] - 1) * gl[i] for i in range(3)]
    g += [4*(b[j]*gl[i] + b[i]*gl[j]) for i, j in LOC_EDGES]
    return np.array(g)                                   # 6 x 2

def group_matrices(MESH, tris, owned, wv, area, gx, gy, cen, inner=None):
    """Local matrices on the macroelement 'tris'; 'inner' = list of (group triangles, owned vertices)
    of the groups whose penalty is included (default: the single group (tris, owned))."""
    p = MESH.p; t = MESH.t[:, :3]
    tris = np.asarray(tris)
    lv = np.unique(t[tris]); nv = len(lv); ntg = len(tris)
    vpos = {v: i for i, v in enumerate(lv)}
    tpos = {k: i for i, k in enumerate(tris)}
    if inner is None:
        inner = [(tris, owned)]
    # local edges and their multiplicity within the group
    ecount = {}
    for k in tris:
        for i, j in LOC_EDGES:
            e = tuple(sorted((t[k, i], t[k, j]))); ecount[e] = ecount.get(e, 0) + 1
    bd_edges = [e for e, c in ecount.items() if c == 1 and not (FREE_ON_DOMAIN_BOUNDARY and e in DOMAIN_BD)]
    bd_verts = set(v for e in bd_edges for v in e)
    int_verts = [v for v in lv if v not in bd_verts]
    int_edges = [e for e, c in ecount.items() if c == 2 or (FREE_ON_DOMAIN_BOUNDARY and e in DOMAIN_BD)]
    sdof = {('v', v): i for i, v in enumerate(int_verts)}
    sdof.update({('e', e): len(int_verts) + i for i, e in enumerate(int_edges)})
    ns = len(sdof)
    nd = nv + ntg                                        # data: vertex values, centroid values
    P = np.zeros((2*ns, nd)); A = np.zeros((ns, ns)); W = np.zeros(nd)
    for c, k in enumerate(tris):
        gl = np.c_[gx[k], gy[k]]                          # 3 x 2, gradients of lambda
        loc = [sdof.get(('v', t[k, i])) for i in range(3)]
        loc += [sdof.get(('e', tuple(sorted((t[k, i], t[k, j]))))) for i, j in LOC_EDGES]
        for q in range(4):
            gq = p2_grads(BARY[q], gl); wq = QW[q] * area[k]
            col = vpos[t[k, q]] if q < 3 else nv + c
            W[col] += wq
            for a in range(6):
                if loc[a] is None:
                    continue
                P[loc[a], col] += wq * gq[a, 0]          # phi = psi e_x  -> div = d_x psi
                P[ns + loc[a], col] += wq * gq[a, 1]     # phi = psi e_y  -> div = d_y psi
                for b_ in range(6):
                    if loc[b_] is not None:
                        A[loc[a], loc[b_]] += wq * gq[a] @ gq[b_]
    # penalties of the inner groups on owned vertices + centroids (group_penalty 'full', without 2 mu delta)
    Sfull = np.zeros((nd, nd))
    for gt, gv in inner:
        xs = np.r_[p[gv], cen[gt]]; w = np.r_[wv[gv], area[gt]]
        xc = xs.mean(axis=0); h = np.sqrt(area[gt].mean())
        Phi = np.c_[np.ones(len(xs)), (xs - xc) / h]
        Wd = np.diag(w)
        Sg = Wd - Wd @ Phi @ np.linalg.solve(Phi.T @ Wd @ Phi, Phi.T @ Wd)
        idx = np.r_[[vpos[v] for v in gv], nv + np.array([tpos[k] for k in gt])].astype(int)
        Sfull[np.ix_(idx, idx)] += Sg
    nown = sum(len(gv) for _, gv in inner)
    # core = first inner group: 2l weights of its triangles only (seminorm on the core points)
    Wc = np.zeros(nd)
    for k in inner[0][0]:
        c = tpos[k]
        for q in range(3):
            Wc[vpos[t[k, q]]] += QW[q] * area[k]
        Wc[nv + c] += QW[3] * area[k]
    return dict(P=P, A=np.kron(np.eye(2), A), W=W, Wc=Wc, S=Sfull, nv=nv, nown=nown, ntg=ntg, ns=ns)

def local_constant(m, delta):
    P, A, W, Sm = m['P'], m['A'], m['W'], m['S']
    if m['ns'] > 0:
        L = P.T @ np.linalg.solve(A, P)
    else:
        L = np.zeros((len(W), len(W)))
    L = L + delta * Sm
    one = np.ones(len(W)) / np.sqrt(W.sum())
    # W-orthogonal complement of the constants
    Q = sla.null_space((W * one)[None, :])
    ev = sla.eigh(Q.T @ L @ Q, Q.T @ (W[:, None] * Q), eigvals_only=True)
    return np.sqrt(max(ev[0], 0.0))

def core_constant(m, delta):
    """beta^2 = inf_eta [sup_phi (div phi, eta)^2/|phi|_1^2 + delta s(eta,eta)] / |eta - mean_core|^2_core.
    Returns (beta, number of kernel vectors of the numerator that are not constant on the core)."""
    P, A, Wc, Sm = m['P'], m['A'], m['Wc'], m['S']
    R = (P.T @ np.linalg.solve(A, P) if m['ns'] > 0 else 0*Sm) + delta * Sm
    c = Wc > 0
    one = c.astype(float)
    D = np.diag(Wc) - np.outer(Wc * one, Wc * one) / (Wc @ one)      # core seminorm modulo constants
    lam, U = np.linalg.eigh((R + R.T) / 2)
    tol = 1e-10 * max(lam.max(), 1e-300)
    N0 = U[:, lam < tol]
    bad = 0
    if N0.shape[1]:
        dn = np.linalg.eigvalsh(N0.T @ D @ N0)
        bad = int(np.sum(dn > 1e-10 * Wc.max()))
    if bad:
        return 0.0, bad
    Ur = U[:, lam >= tol] / np.sqrt(lam[lam >= tol])
    mu_max = np.linalg.eigvalsh(Ur.T @ D @ Ur).max()
    return 1/np.sqrt(mu_max), 0

def kernel_dim(m):
    K = np.r_[m['P'], m['S']]
    s = np.linalg.svd(K, compute_uv=False)
    tol = 1e-10 * max(s.max(), 1e-300)
    return int(np.sum(s < tol)) + (K.shape[1] - len(s))

def macros(MESH, groups, verts, kind):
    """Yield (triangles, inner groups) per macroelement.  'group': the group itself;
    'nbr': the group and every group having a triangle that shares a vertex with it."""
    t = MESH.t[:, :3]
    gid = np.empty(MESH.nt, dtype=int)
    for g, tris in enumerate(groups):
        gid[tris] = g
    vstar = [[] for _ in range(MESH.np)]
    for k in range(MESH.nt):
        for v in t[k]:
            vstar[v].append(k)
    for g, tris in enumerate(groups):
        if kind == 'group':
            yield tris, [(tris, verts[g])]
            continue
        nb = sorted(set(gid[k] for v in np.unique(t[tris]) for k in vstar[v]))
        yield np.concatenate([groups[c] for c in nb]), [(groups[c], verts[c]) for c in nb]

def run(kinds, Ns, deltas=(0.1, 1.0, 10.0), mkind='nbr'):
    for kind in kinds:
        print(f"\n=== {kind}, macroelement = {mkind} ===")
        for N in Ns:
            t0 = time.time()
            MESH = meshes.mesh(kind, N)
            groups, verts = G.make_groups(MESH)
            set_domain_boundary(MESH)
            area, gx, gy = S.tri_geom(MESH)
            p = MESH.p; t = MESH.t[:, :3]; cen = p[t].mean(axis=1)
            wv = np.bincount(t.ravel(), weights=np.repeat(area/3, 3), minlength=MESH.np)
            stats, bad, betas, where = [], 0, {d: [] for d in deltas}, []
            for tris, inner in macros(MESH, groups, verts, mkind):
                m = group_matrices(MESH, tris, None, wv, area, gx, gy, cen, inner=inner)
                stats.append((m['ntg'], m['nown'], m['nv'] - m['nown'], 2*m['ns']))
                for d in deltas:
                    b, nb = core_constant(m, d)
                    betas[d].append(b)
                    if d == deltas[0] and nb:
                        bad += 1; core = groups[len(stats) - 1]
                        where.append(np.round(cen[core].mean(axis=0), 3).tolist())
            st = np.array(stats)
            def rng(c): return f"{st[:, c].min()}-{st[:, c].max()}"
            hist = np.bincount(st[:, 0])
            print(f"  N={N:3d} nt={MESH.nt:6d} groups={len(groups):5d}  triangles/macro {rng(0)} "
                  f"(counts {dict((i, int(c)) for i, c in enumerate(hist) if c) if mkind == 'group' else ''}),  owned vertices {rng(1)}, "
                  f"foreign {rng(2)}, P2 test dofs {rng(3)};  macros whose kernel is not constant on the core: {bad}", flush=True)
            if where:
                print(f"        failing cores at {where[:12]}{' ...' if len(where) > 12 else ''}")
            for d in deltas:
                b = np.array(betas[d])
                print(f"        delta={d:5.1f}: beta_G min {b.min():.4f}  1% {np.quantile(b, 0.01):.4f}  "
                      f"median {np.median(b):.4f}  [{time.time()-t0:.1f}s]", flush=True)

if __name__ == '__main__':
    kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['grid', 'jit', 'gmsh']
    Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else (8, 16, 32, 64)
    mk = sys.argv[3] if len(sys.argv) > 3 else 'nbr'
    run(kinds, Ns, mkind=mk)
