#!/usr/bin/env python
"""
The two ingredients of the weak inf-sup proof for the P1+ rotation with the grouped penalty
(2026-12-06).

Identity: for phi in P2c^2 and eta in P1+, with the '2l' rule (exact for P2, centroid value of
a linear function = its mean),

    (div phi, eta)_h = (div phi, q(eta)),   q(eta) = eta_1 + (3/4) beta,

eta_1 = P1c interpolant of the vertex values, beta|_T = eta(c_T) - mean of eta over the vertices
of T (piecewise constant).  q ranges over P1c + P0 (enriched Taylor-Hood pressures); the map
eta -> q has the one-dimensional kernel eta* (1 at the vertices, -1/3 at the centroids).

 (I)  enriched Taylor-Hood:  beta_ETH ||q|| <= sup_phi (div phi, q) / ||phi||_1   (global check)
 (II) group-wise:  ||eta||_{h,G}^2 <= C_G ( ||q(eta)||_{omega_G}^2 + s_G(eta,eta)/(2 mu delta) )
      the local kernel of the right-hand side is {c eta*} restricted to G, which s_G sees as
      soon as eta* is not affine on the owned vertices and centroids of G.

Reports: identity check, beta_ETH (two smallest), gamma_G = C_G^{-1/2} (min, 1 %, median),
s_G(eta*)/(2 mu delta ||eta*||_{h,G}^2) (min), group sizes.

Run:  ../.venv/bin/python stability_split.py [kinds] [Ns]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
import spike as S
import group_penalty as G
import meshes
import global_stokes as GS
from macro_check import BARY, QW

def q_map(MESH):
    """Matrix of eta (vertex values, centroid values) -> q at the 2l points (element-major, 4 per T)
    and the 2l weights; q is P1 + P0 on T, so the 2l rule integrates q^2 exactly."""
    t = MESH.t[:, :3]; nt, nP = MESH.nt, MESH.np
    area, _, _ = S.tri_geom(MESH)
    R, C, V = [], [], []
    for q in range(4):
        b = BARY[q]
        rows = 4*np.arange(nt) + q
        for i in range(3):            # eta_1 part: sum_i eta_i b_i ; beta part: -(3/4)(1/3) eta_i
            R.append(rows); C.append(t[:, i]); V.append(np.full(nt, b[i] - 0.25))
        R.append(rows); C.append(nP + np.arange(nt)); V.append(np.full(nt, 0.75))
    Qm = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(4*nt, nP + nt))
    w = (QW[None, :] * area[:, None]).ravel()
    return Qm, w

def check_identity(MESH, rng):
    """(div phi, eta)_h against (div phi, q(eta)) for random phi in P2c^2, eta in P1+ (data)."""
    from macro_check import p2_grads
    P, A, W = GS.assemble(MESH)
    Qm, w = q_map(MESH)
    p = MESH.p; t = MESH.t[:, :3]; nt, nP = MESH.nt, MESH.np
    area, gx, gy = S.tri_geom(MESH)
    E = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
    ukey, inv = np.unique(E[:, 0]*nP + E[:, 1], return_inverse=True); ns = nP + len(ukey)
    tedge = inv.reshape(3, nt).T
    phi = rng.standard_normal(2*ns); eta = rng.standard_normal(nP + nt)
    lhs = phi @ (P @ eta)
    qv = Qm @ eta; rhs = 0.0
    for k in range(nt):
        dofs = np.r_[t[k], nP + tedge[k]]; gl = np.c_[gx[k], gy[k]]
        for q in range(4):
            g = p2_grads(BARY[q], gl)
            div = phi[dofs] @ g[:, 0] + phi[ns + dofs] @ g[:, 1]
            rhs += QW[q]*area[k]*div*qv[4*k + q]
    return abs(lhs - rhs) / abs(lhs)

def beta_eth(MESH):
    P, A, W = GS.assemble(MESH)
    Qm, w = q_map(MESH)
    lu = spla.splu(A)
    R = P.T @ lu.solve(P.toarray())
    Qg = (Qm.T @ sp.diags(w) @ Qm).toarray()
    nP, nt = MESH.np, MESH.nt
    estar = np.r_[np.ones(nP), -np.ones(nt)/3]
    Z = sla.null_space((W*estar)[None, :])            # complement of eta* (in the 2l inner product)
    ev = sla.eigh(Z.T @ R @ Z, Z.T @ Qg @ Z, eigvals_only=True, subset_by_index=[0, 1])
    return np.sqrt(np.maximum(ev, 0)), np.linalg.norm(Qm @ estar)

def local_constants(MESH, delta=1.0):
    t = MESH.t[:, :3]; p = MESH.p; nP = MESH.np
    area, _, _ = S.tri_geom(MESH)
    cen = p[t].mean(axis=1)
    wv = np.bincount(t.ravel(), weights=np.repeat(area/3, 3), minlength=nP)
    groups, verts = G.make_groups(MESH)
    gam, sig, sizes = [], [], []
    for tris, own in zip(groups, verts):
        lv = np.unique(t[tris]); nv = len(lv); ntg = len(tris)
        vpos = {v: i for i, v in enumerate(lv)}
        nd = nv + ntg
        Qg = np.zeros((nd, nd)); Wg = np.zeros(nd)
        for c, k in enumerate(tris):
            idx = np.r_[[vpos[v] for v in t[k]], nv + c]
            for q in range(4):
                b = BARY[q]; wq = QW[q]*area[k]
                row = np.r_[b - 0.25, 0.75]               # q at this point in terms of (3 vertex, centroid) values
                Qg[np.ix_(idx, idx)] += wq*np.outer(row, row)
                Wg[idx[q]] += wq
        xs = np.r_[p[own], cen[tris]]; w = np.r_[wv[own], area[tris]]
        xc = xs.mean(axis=0); h = np.sqrt(area[tris].mean())
        Phi = np.c_[np.ones(len(xs)), (xs - xc)/h]; Wd = np.diag(w)
        Sg = Wd - Wd @ Phi @ np.linalg.solve(Phi.T @ Wd @ Phi, Phi.T @ Wd)
        sidx = np.r_[[vpos[v] for v in own], nv + np.arange(ntg)].astype(int)
        Sm = np.zeros((nd, nd)); Sm[np.ix_(sidx, sidx)] = Sg
        lam = sla.eigh(Qg + delta*Sm, np.diag(Wg), eigvals_only=True, subset_by_index=[0, 0])[0]
        gam.append(np.sqrt(max(lam, 0)))
        estar = np.r_[np.ones(nv), -np.ones(ntg)/3]
        sig.append((estar @ Sm @ estar) / (estar @ (Wg*estar)))
        sizes.append((ntg, len(own)))
    return np.array(gam), np.array(sig), np.array(sizes)

if __name__ == '__main__':
    kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['grid', 'jit', 'gmsh']
    Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else (4, 8, 16, 32)
    rng = np.random.default_rng(0)
    for kind in kinds:
        print(f"\n=== {kind} ===")
        for N in Ns:
            t0 = time.time(); MESH = meshes.mesh(kind, N)
            idr = check_identity(MESH, rng) if N <= 16 else float('nan')
            be, qstar = beta_eth(MESH)
            out = [f"N={N:3d} nt={MESH.nt:5d}  identity rel.err {idr:.1e}  |q(eta*)| {qstar:.1e}  beta_ETH {be[0]:.4f} {be[1]:.4f}"]
            for d in (0.1, 1.0, 10.0):
                gam, sig, sz = local_constants(MESH, d)
                out.append(f"d={d:g}: gamma_G min {gam.min():.4f} 1% {np.quantile(gam, .01):.4f} med {np.median(gam):.4f}")
            out.append(f"s_G(eta*)/|eta*|^2 min {sig.min():.3f}; tris/group {sz[:, 0].min()}-{sz[:, 0].max()}, owned {sz[:, 1].min()}-{sz[:, 1].max()}")
            print("  " + "\n      ".join(out) + f"  [{time.time()-t0:.1f}s]", flush=True)
