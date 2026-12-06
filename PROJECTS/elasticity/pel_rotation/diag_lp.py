import sys, numpy as np
sys.path.insert(0, '/Users/radu/Documents/fem/PROJECTS/elasticity/pel_rotation')
import pel_asym as P
from scipy.optimize import linprog
def maxpos(A, nt):
    keep = np.abs(A).max(axis=1) > 1e-14; A = A[keep]
    if len(A): A = A/np.abs(A).max(axis=1, keepdims=True)
    r = linprog(-np.ones(nt), A_eq=A if len(A) else None, b_eq=np.zeros(len(A)) if len(A) else None, bounds=[(0, 1/3)]*nt, method='highs')
    return r.x
for name, (p, t) in [('right grid 8', P.square_mesh(8)), ('jitter grid 8', P.square_mesh(8, 0.25)), ('Delaunay 60', P.delaunay_mesh(60))]:
    t, D, ng = P.mesh_data(p, t, 0.5); bm = P.boundary_merge(D, ng)
    print(name)
    print("  no equations: max t =", P.lp_feasible(np.zeros((0, len(D))))[0])
    for size in (1, 4, 8, 16, 32):
        if size == 1: cmap = bm
        else:
            base = np.unique(bm, return_inverse=True)[1]
            agg = P.aggregate([dict(d, g_own=base[d['g_own']], g_single=base[d['g_single']]) for d in D], base.max()+1, size); cmap = agg[base]
        A = P.balance_matrix(D, lambda g: cmap[g], cmap.max()+1)
        const = np.zeros(A.shape[0], bool); const[0::6] = True; const[3::6] = True     # rows of the constant condition
        crossing = np.abs(A).max(axis=0) > 0
        tc = P.lp_feasible(A[const])[0]; tf = P.lp_feasible(A)[0]
        w = maxpos(A, len(D)); wc = maxpos(A[const], len(D))
        print(f"  groups/cluster<={size:2d}: crossing arcs {crossing.sum():4d}/{len(D)}  max t: constants only {tc:+.4f}, constants+moments {tf:+.4f}"
              f" | max sum w>=0: crossing arcs that can be >0: const {np.sum(wc[crossing] > 1e-9)}, full {np.sum(w[crossing] > 1e-9)}")
