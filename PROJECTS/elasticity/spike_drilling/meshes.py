#!/usr/bin/env python
"""
Unstructured meshes of the unit square for the weak-symmetry tests (2026-12-06).

gmsh_square(N): gmsh Frontal-Delaunay mesh, target edge length 1/N, returned as a pde.mesh
with counter-clockwise triangles and the boundary edges labelled 1 (as spike.square_mesh).
mesh(kind, N): 'grid' (spike.square_mesh, jitter 0), 'jit' (jitter 0.25), 'gmsh'.
"""
import numpy as np
import spike as S          # puts ~/Documents/fem on sys.path
import pde

def from_arrays(p, t):
    t = np.asarray(t, dtype=np.int64).copy()
    x0, y0 = p[t[:, 0]].T; x1, y1 = p[t[:, 1]].T; x2, y2 = p[t[:, 2]].T
    det = (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0)
    t[det < 0] = t[det < 0][:, [0, 2, 1]]
    E = np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]            # oriented ccw per triangle
    key = np.sort(E, axis=1); key = key[:, 0]*len(p) + key[:, 1]
    u, cnt = np.unique(key, return_counts=True)
    bd = np.isin(key, u[cnt == 1])
    e = E[bd]
    t4 = np.c_[t, np.ones(len(t), dtype=np.int64)]
    e3 = np.c_[e, np.ones(len(e), dtype=np.int64)]
    return pde.mesh(np.ascontiguousarray(p, dtype=float), e3, t4, np.empty((0, 5), dtype=np.int64))

def gmsh_square(N, algorithm=6):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("square")
        gmsh.model.occ.addRectangle(0, 0, 0, 1, 1); gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 1.0 / N)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 1.0 / N)
        gmsh.option.setNumber("Mesh.Algorithm", algorithm)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        types, _, nodes = gmsh.model.mesh.getElements(2)
        tri = np.asarray(nodes[list(types).index(2)], dtype=np.int64).reshape(-1, 3)
    finally:
        gmsh.finalize()
    p_all = np.asarray(xyz).reshape(-1, 3)[:, :2]
    idx = np.full(int(np.max(tags)) + 1, -1); idx[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
    t = idx[tri]
    used = np.unique(t); remap = np.full(len(p_all), -1); remap[used] = np.arange(len(used))
    return from_arrays(p_all[used], remap[t])

def mesh(kind, N):
    if kind == 'grid':
        return S.square_mesh(N, jitter=0.0)
    if kind == 'jit':
        return S.square_mesh(N, jitter=0.25)
    if kind == 'gmsh':
        return gmsh_square(N)
    raise ValueError(kind)

def quality(MESH):
    """h_max, h_min (longest / shortest edge), largest angle in degrees, smallest inradius ratio."""
    p = MESH.p; t = MESH.t[:, :3]
    L = np.c_[np.linalg.norm(p[t[:, 1]] - p[t[:, 2]], axis=1), np.linalg.norm(p[t[:, 2]] - p[t[:, 0]], axis=1),
              np.linalg.norm(p[t[:, 0]] - p[t[:, 1]], axis=1)]
    area, _, _ = S.tri_geom(MESH)
    r_in = 2*area / L.sum(axis=1)
    cosmax = np.max([(L[:, (i+1) % 3]**2 + L[:, (i+2) % 3]**2 - L[:, i]**2) / (2*L[:, (i+1) % 3]*L[:, (i+2) % 3])
                     for i in range(3)], axis=0)
    ang = np.degrees(np.arccos(np.clip(np.min([(L[:, (i+1) % 3]**2 + L[:, (i+2) % 3]**2 - L[:, i]**2)
                                                / (2*L[:, (i+1) % 3]*L[:, (i+2) % 3]) for i in range(3)], axis=0), -1, 1)))
    return L.max(), L.min(), ang.max(), (r_in / L.max(axis=1)).min()

if __name__ == '__main__':
    for N in (8, 16, 32, 64):
        M = gmsh_square(N)
        hmax, hmin, amax, rho = quality(M)
        print(f"gmsh N={N:3d}: np={M.np:6d} nt={M.nt:6d}  h_max={hmax:.4f} h_min={hmin:.4f}  max angle {amax:.1f}  min r_in/h_T {rho:.3f}")
