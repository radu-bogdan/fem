"""Verify the kernel direction's NODAL VALUES (not basis coefficients).
Uses the prototype's basis where bubble = λ0·λ1·λ2 (value 1/27 at centroid).
"""
import sys
sys.path.insert(0, '/Users/catalinradu/Documents/fem')
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import importlib.util
spec = importlib.util.spec_from_file_location("RT1_proto",
    "/Users/catalinradu/Documents/fem/PROJECTS/elasticity/RT1_P1plus_P1d.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for h in [0.5, 0.25, 0.125, 0.0625]:
    print(f"\n=== h = {h} ===")
    MESH = mod.make_mesh(h)
    M, C, nb, _, _, _ = mod.assemble_common(MESH)
    AS = mod.assemble_AS(MESH, gamma_space='P1+', quad_order='2l')
    lu = spla.splu(M.tocsc())
    def Mi(X):
        return lu.solve(X.toarray() if sp.issparse(X) else X)
    MiC = Mi(C); MiAS = Mi(AS)
    K_uu = sp.csc_matrix(C.T @ MiC)
    K_gu = sp.csc_matrix(AS.T @ MiC)
    K_gg = sp.csc_matrix(AS.T @ MiAS)
    K_ug = sp.csc_matrix(C.T @ MiAS)
    d = K_gg.diagonal(); d_inv = np.where(np.abs(d)>1e-14, 1.0/d, 0.0)
    S_u = K_uu - K_ug @ sp.diags(d_inv) @ K_gu
    S_sym = 0.5*(S_u + S_u.T)
    vals, vecs = spla.eigsh(S_sym, k=2, sigma=0.0, which='LM', maxiter=2000)
    order = np.argsort(np.abs(vals))
    u_kernel = vecs[:, order[0]]
    gamma_0 = -d_inv * (K_gu @ u_kernel)
    nP, nT = MESH.np, MESH.nt
    cv = gamma_0[:nP]
    dT = gamma_0[nP:]
    cv_mean, dT_mean = cv.mean(), dT.mean()
    # NODAL values: vertex value = cv (modified hat = 1 at v, bubble = 0 at v).
    #               centroid value = cv*ξ̃_v(m) + dT*φ_3(m) = 0 + dT/27.
    nodal_v = cv_mean
    nodal_m = dT_mean / 27.0
    ratio_nodal = nodal_m / nodal_v if abs(nodal_v) > 1e-12 else float('inf')
    print(f"  basis coefs:  cv_mean={cv_mean:+.6f}, dT_mean={dT_mean:+.6f}")
    print(f"  NODAL VALUES: γ(v)={nodal_v:+.6f}, γ(m_T)={nodal_m:+.6f}")
    print(f"  NODAL RATIO:  γ(m_T)/γ(v) = {ratio_nodal:+.6f}   (ξ⋆ = -1/3 ≈ -0.333)")
