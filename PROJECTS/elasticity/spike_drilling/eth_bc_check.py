#!/usr/bin/env python
"""
Enriched Taylor-Hood (P2c^2 - (P1c + P0)) inf-sup constant with and without boundary conditions,
and the mesh condition of Boffi-Cavallini-Gardini-Gastaldi (J. Sci. Comput. 52, 2012) (2026-12-07).

BCGG12 prove inf-sup for velocities in H^1_0 and mean-free pressures if every element has at
least one vertex in the interior of Omega (stated in Boffi's 2010 slides: "Minimal restriction on
the mesh: each element has at least one internal vertex").  The paper's assumption (A5) is the
version WITHOUT boundary conditions (phi in P2c^2, q in P1c + P0, no mean constraint).

For each mesh: number of triangles with all three vertices on the boundary ("bad"), and
  beta_free : (A5), phi without boundary condition, all q            (as in stability_split.py)
  beta_0    : phi in H^1_0, q with zero mean                          (the setting of BCGG12)
both on the mesh as generated and after flipping the interior edge of every bad triangle
('fixed': then every triangle has an interior vertex).

Run:  ../.venv/bin/python eth_bc_check.py [kinds] [Ns]
"""
import sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
import spike as S
import meshes
import global_stokes as GS
from stability_split import q_map

def boundary_vertices(MESH):
    return np.unique(MESH.e[:, :2])

def bad_triangles(MESH):
    onb = np.zeros(MESH.np, bool); onb[boundary_vertices(MESH)] = True
    return np.where(onb[MESH.t[:, :3]].all(axis=1))[0]

def flip_bad(MESH):
    """Flip the (unique) interior edge of every triangle with three boundary vertices."""
    t = MESH.t[:, :3].copy(); p = MESH.p
    onb = np.zeros(MESH.np, bool); onb[boundary_vertices(MESH)] = True
    bkey = {tuple(sorted(e)) for e in MESH.e[:, :2].tolist()}
    for k in bad_triangles(MESH):
        tri = t[k]
        inner = [(tri[i], tri[(i+1) % 3]) for i in range(3) if tuple(sorted((tri[i], tri[(i+1) % 3]))) not in bkey]
        if len(inner) != 1:
            raise RuntimeError(f"bad triangle {k} has {len(inner)} interior edges")
        a, b = inner[0]
        c = [v for v in tri if v not in (a, b)][0]
        nb = [j for j in range(len(t)) if j != k and a in t[j] and b in t[j]][0]
        d = [v for v in t[nb] if v not in (a, b)][0]
        t[k] = [c, a, d]; t[nb] = [c, d, b]              # orientation fixed in from_arrays
    return meshes.from_arrays(p.copy(), t)

def betas(MESH):
    P, A, W = GS.assemble(MESH)                          # P: (2 ns) x (nP + nt), A: H1 Gram of P2c^2
    Qm, w = q_map(MESH)
    nP, nt = MESH.np, MESH.nt
    Qg = (Qm.T @ sp.diags(w) @ Qm).toarray()
    estar = np.r_[np.ones(nP), -np.ones(nt)/3]
    out = {}
    # (A5): no boundary condition
    R = P.T @ spla.splu(A).solve(P.toarray())
    Z = sla.null_space((W*estar)[None, :])
    ev = sla.eigh(Z.T @ R @ Z, Z.T @ Qg @ Z, eigvals_only=True, subset_by_index=[0, 1])
    out['free'] = np.sqrt(np.maximum(ev, 0))
    # BCGG12 setting: phi in H^1_0 (drop boundary vertex and boundary edge dofs), mean-free q
    t = MESH.t[:, :3]
    E = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
    ukey = np.unique(E[:, 0]*nP + E[:, 1]); ns = nP + len(ukey)
    bE = np.sort(MESH.e[:, :2], axis=1); bkey = bE[:, 0]*nP + bE[:, 1]
    bnd = np.zeros(ns, bool); bnd[boundary_vertices(MESH)] = True; bnd[nP + np.searchsorted(ukey, bkey)] = True
    keep = np.where(~np.r_[bnd, bnd])[0]
    P0 = P[keep]; A0 = A[keep][:, keep].tocsc()
    R0 = P0.T @ spla.splu(A0).solve(P0.toarray())
    mean = (Qm.T @ w)                                   # eta -> integral of q(eta)
    Z0 = sla.null_space(np.vstack([(W*estar)[None, :], mean[None, :]]))
    ev0 = sla.eigh(Z0.T @ R0 @ Z0, Z0.T @ Qg @ Z0, eigvals_only=True, subset_by_index=[0, 1])
    out['zero'] = np.sqrt(np.maximum(ev0, 0))
    return out

if __name__ == '__main__':
    kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['jit', 'gmsh']
    Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else (4, 8, 16, 32)
    print("beta_free = (A5) (no boundary condition); beta_0 = H^1_0 velocity, mean-free pressure (BCGG12);"
          " two smallest values each")
    for kind in kinds:
        print(f"\n=== {kind} ===")
        for N in Ns:
            t0 = time.time()
            M = meshes.mesh(kind, N)
            for label, MM in (('as generated', M), ('bad flipped', None)):
                if MM is None:
                    if len(bad_triangles(M)) == 0:
                        continue
                    MM = flip_bad(M)
                nb = len(bad_triangles(MM)); b = betas(MM)
                print(f"  N={N:3d} nt={MM.nt:5d} {label:12s} bad={nb}  beta_free {b['free'][0]:.4f} {b['free'][1]:.4f}"
                      f"   beta_0 {b['zero'][0]:.3e} {b['zero'][1]:.4f}  [{time.time()-t0:.1f}s]", flush=True)
