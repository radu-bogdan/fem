#!/usr/bin/env python
"""
Figure of the groups for the elastic-wave paper (2026-12-06): left, the groups of a gmsh mesh of
the unit square (shades by a greedy coloring of the group adjacency, owned vertices as dots);
right, one interior group with its points X_G (owned vertices: squares, barycenters: dots) and the
vertices of its triangles owned by other groups (circles).

Run:  ../.venv/bin/python fig_groups.py OUTPUT.pdf
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
import group_penalty as G
import meshes

SHADES = ['#f2f2f2', '#d0d0d0', '#a8a8a8', '#e0e0e0', '#bcbcbc', '#909090']

def group_edges(t, gid):
    """edges between triangles of different groups and boundary edges"""
    E = {}
    for k, tri in enumerate(t):
        for i in range(3):
            e = tuple(sorted((tri[i], tri[(i+1) % 3])))
            E.setdefault(e, []).append(k)
    return [e for e, ks in E.items() if len(ks) == 1 or gid[ks[0]] != gid[ks[1]]], E

def main(out):
    MESH = meshes.gmsh_square(6)
    p = MESH.p; t = MESH.t[:, :3]
    groups, verts = G.make_groups(MESH)
    gid = np.empty(MESH.nt, dtype=int)
    for g, tris in enumerate(groups):
        gid[tris] = g
    bedges, E = group_edges(t, gid)
    # group adjacency and greedy coloring
    adj = [set() for _ in groups]
    for e, ks in E.items():
        if len(ks) == 2 and gid[ks[0]] != gid[ks[1]]:
            adj[gid[ks[0]]].add(gid[ks[1]]); adj[gid[ks[1]]].add(gid[ks[0]])
    for v in range(MESH.np):                      # also separate groups meeting at a vertex
        gs = set(gid[np.any(t == v, axis=1)])
        for a in gs:
            adj[a] |= gs - {a}
    col = -np.ones(len(groups), dtype=int)
    for g in np.argsort([-len(a) for a in adj], kind='stable'):
        used = {col[h] for h in adj[g] if col[h] >= 0}
        col[g] = min(c for c in range(len(SHADES)) if c not in used)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.0))
    # left
    a = ax[0]
    a.add_collection(PolyCollection(p[t], facecolors=[SHADES[col[gid[k]]] for k in range(MESH.nt)],
                                    edgecolors='#606060', linewidths=0.4))
    a.add_collection(LineCollection([p[list(e)] for e in bedges], colors='k', linewidths=1.6))
    own = np.concatenate(verts)
    a.plot(p[own, 0], p[own, 1], 'o', color='k', ms=3.2)
    a.set_aspect('equal'); a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02); a.axis('off')
    # right: the group whose triangles are closest to the center
    cen = p[t].mean(axis=1)
    g0 = int(np.argmin([np.linalg.norm(cen[tris].mean(axis=0) - 0.5) for tris in groups]))
    tris = groups[g0]; ov = verts[g0]
    lv = np.unique(t[tris]); fv = np.setdiff1d(lv, ov)
    nb = np.unique(np.concatenate([np.nonzero(np.any(np.isin(t, lv), axis=1))[0]]))
    b = ax[1]
    b.add_collection(PolyCollection(p[t[nb]], facecolors='white', edgecolors='#909090', linewidths=0.6))
    b.add_collection(PolyCollection(p[t[tris]], facecolors=SHADES[2], edgecolors='#404040', linewidths=0.8))
    bd = [e for e in bedges if gid[E[e][0]] == g0 or (len(E[e]) == 2 and gid[E[e][1]] == g0)]
    b.add_collection(LineCollection([p[list(e)] for e in bd], colors='k', linewidths=1.8))
    b.plot(p[ov, 0], p[ov, 1], 's', color='k', ms=8, zorder=5)
    b.plot(cen[tris, 0], cen[tris, 1], 'o', color='k', ms=6, zorder=5)
    b.plot(p[fv, 0], p[fv, 1], 'o', mfc='white', mec='k', mew=1.4, ms=8, zorder=5)
    xy = p[t[nb]].reshape(-1, 2); lo, hi = xy.min(axis=0), xy.max(axis=0); pad = 0.02
    b.set_xlim(lo[0]-pad, hi[0]+pad); b.set_ylim(lo[1]-pad, hi[1]+pad); b.set_aspect('equal'); b.axis('off')
    fig.tight_layout()
    fig.savefig(out, bbox_inches='tight')
    print(f"groups {len(groups)}, chosen group {g0}: {len(tris)} triangles, {len(ov)} owned, {len(fv)} foreign vertices")

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'fig_groups.pdf')
