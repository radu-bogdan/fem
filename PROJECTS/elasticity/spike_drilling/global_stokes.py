#!/usr/bin/env python
"""
Global Stokes-type inf-sup constant behind the weak inf-sup of the P1+ scheme (2026-12-06).

Divergence-free stresses are tau = curl phi (row-wise), phi in P2c^2, and as(curl phi) = -div phi,
so the rotation part of the inf-sup condition is

  beta_S^2 = min_eta [ sup_{phi in P2c^2} (div phi, eta)_h^2 / ||phi||_1^2 + delta s(eta, eta)/(2 mu) ] / ||eta||_h^2

over eta in P1+ (data: vertex and centroid values), (.,.)_h the '2l' rule, s the grouped
penalty, ||phi||_1 the full H1 norm (no boundary condition on phi: the stress has none).
Variants: 'P1+' with the grouped penalty (delta), 'P1+ nopen' (delta = 0: the kernel
eta* = 1 at vertices, -1/3 at centroids is invisible to every phi), 'P1c' (Method C rotation,
Taylor-Hood pairing, for reference).

Run:  ../.venv/bin/python global_stokes.py [kinds] [Ns]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
import spike as S
import group_penalty as G
import meshes
from macro_check import p2_grads, BARY, QW, LOC_EDGES

def assemble(MESH):
    p = MESH.p; t = MESH.t[:, :3]; nt, nP = MESH.nt, MESH.np
    area, gx, gy = S.tri_geom(MESH)
    E = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
    key = E[:, 0]*nP + E[:, 1]
    ukey, inv = np.unique(key, return_inverse=True); ne = len(ukey)
    tedge = inv.reshape(3, nt).T                         # local edge order (0,1),(1,2),(2,0)
    ns = nP + ne
    PR, PC, PV, AR, AC, AV, LV = [], [], [], [], [], [], []
    W = np.zeros(nP + nt)
    for k in range(nt):
        gl = np.c_[gx[k], gy[k]]
        dofs = np.r_[t[k], nP + tedge[k]]
        for q in range(4):
            b = BARY[q]; wq = QW[q]*area[k]; gq = p2_grads(b, gl)
            val = np.r_[[b[i]*(2*b[i]-1) for i in range(3)], [4*b[i]*b[j] for i, j in LOC_EDGES]]
            col = t[k, q] if q < 3 else nP + k
            W[col] += wq
            PR += list(dofs) + list(ns + dofs); PC += [col]*12; PV += list(wq*gq[:, 0]) + list(wq*gq[:, 1])
            AR += list(np.repeat(dofs, 6)); AC += list(np.tile(dofs, 6))
            AV += list(wq*(gq @ gq.T + np.outer(val, val)).ravel())
    P = sp.csc_matrix((PV, (PR, PC)), shape=(2*ns, nP + nt))
    A1 = sp.csc_matrix((AV, (AR, AC)), shape=(ns, ns))
    return P, sp.block_diag([A1, A1]).tocsc(), W

def penalty_values(MESH, delta):
    """grouped penalty in terms of point VALUES (vertex, centroid), without 2 mu."""
    groups, verts = G.make_groups(MESH)
    Sg = G.group_penalty(MESH, groups, verts, delta, 'full') / (2*G.mu)    # acts on (vertex, bubble dof)
    D = sp.diags(np.r_[np.ones(MESH.np), 27*np.ones(MESH.nt)])              # bubble dof = 27 * centroid value
    return (D @ Sg @ D).tocsc()

def beta(MESH, variant, delta=1.0):
    P, A, W = assemble(MESH)
    nP, nt = MESH.np, MESH.nt
    if variant == 'P1c':                                  # data = vertex values; centroid = mean
        t = MESH.t[:, :3]
        Z = sp.vstack([sp.eye(nP), sp.csc_matrix((np.full(3*nt, 1/3), (np.repeat(np.arange(nt), 3), t.ravel())), shape=(nt, nP))]).tocsc()
    else:
        Z = sp.eye(nP + nt, format='csc')
    PZ = (P @ Z).tocsc()
    lu = spla.splu(A)
    R = PZ.T @ lu.solve(PZ.toarray())
    if variant == 'P1+':
        R = R + (Z.T @ penalty_values(MESH, delta) @ Z).toarray()
    Wz = (Z.T @ sp.diags(W) @ Z).toarray()
    ev = sla.eigh((R + R.T)/2, Wz, eigvals_only=True, subset_by_index=[0, 2])
    return np.sqrt(np.maximum(ev, 0))

if __name__ == '__main__':
    kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['jit', 'gmsh']
    Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else (4, 8, 16, 32)
    for kind in kinds:
        print(f"\n=== {kind}: three smallest beta_S (generalised eigenvalues, square roots) ===")
        for N in Ns:
            t0 = time.time(); MESH = meshes.mesh(kind, N)
            out = []
            for v, d in (('P1c', 0), ('P1+', 0.0), ('P1+', 0.1), ('P1+', 1.0), ('P1+', 10.0)):
                b = beta(MESH, v, d)
                out.append(f"{v}{'' if v == 'P1c' else f' d={d:g}'}: " + " ".join(f"{x:.3e}" for x in b))
            print(f"  N={N:3d} nt={MESH.nt:5d}  " + "  |  ".join(out) + f"  [{time.time()-t0:.1f}s]", flush=True)
