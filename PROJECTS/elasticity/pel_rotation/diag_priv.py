import sys, numpy as np
sys.path.insert(0, '/Users/radu/Documents/fem/PROJECTS/elasticity/pel_rotation')
import pel_asym as P
def violation(D, cmap, nc, rule, rng):
    L = np.zeros((nc, 9))
    for d in D:
        Lc = P.local_float(np.array(d['P'], float), d['lam']); Psi, I, F = Lc['Psi'], Lc['I'], Lc['F']
        own, sing = cmap[d['g_own']], cmap[d['g_single']]
        priv_to = sing if (rule == 'single' or (rule == 'random' and rng.random() < .5)) else own
        for iq, q in enumerate(P.SYMQ):
            cs = [P.lin_coeffs(lambda x, y, q=q, c=c: q(x, y)[c], Lc['m0']) for c in range(3)]
            y1 = F @ np.array([*cs[0], *cs[1], 0, 0]); y2 = F @ np.array([*cs[1], *cs[2], 0, 0])
            con = y1*(I[1] @ Psi) - y2*(I[0] @ Psi)
            L[own, iq] += con[:4].sum(); L[sing, iq] += con[4:6].sum(); L[priv_to, iq] += con[6:].sum()
    return L
rng = np.random.default_rng(0)
for name, (p, t) in [('jitter grid 8', P.square_mesh(8, 0.25)), ('Delaunay 60', P.delaunay_mesh(60))]:
    for lam in (0.1, 0.3, 0.5, 0.7, 0.9):
        t2, D, ng = P.mesh_data(p, t, lam); bm = np.unique(P.boundary_merge(D, ng), return_inverse=True)[1]
        out = []
        for rule in ('own', 'single', 'random'):
            L = violation(D, bm, bm.max()+1, rule, rng)
            out.append(f"{rule}: {(np.abs(L).max(axis=1) > 1e-12).sum():3d}/{bm.max()+1} clusters violate, max {np.abs(L).max()*len(D):.2f}|T|")
        print(f"{name:14s} lambda={lam}:  " + "   ".join(out))
