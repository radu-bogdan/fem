"""
Second-order MSMFE-1 prototype: RT1^2 - P1d^2 - gamma, with full mass lumping.

Three variants of the rotation/asym treatment, all eliminating sigma per vertex
(MFMFE block-diagonal mass) and then gamma locally, ending in a SPD system on
u alone, size 6*nt (P1d^2 displacement).

  A. gamma in P1c, AS via PURE VERTEX rule
     - Bubble sigma DOFs decouple from gamma -> rank deficiency expected.
  B. gamma in P1+ (P1c + per-triangle bubble), AS via '2l' rule (vertex+centroid)
     - The P1+ modified vertex basis vanishes at the centroid, the P1+ bubble
       vanishes at vertices -> AS is BLOCK-STRUCTURED at quadrature points.
       (gamma,gamma) Schur is DIAGONAL: n_v + n_t scalar reciprocals.
  C. gamma in P1c, AS via '2l' rule (vertex+centroid)
     - AS not vertex-local, but the (gamma,gamma) Schur is sparse SPD.
       Still solvable but no local elimination of gamma (no full lumping).

Test problem: manufactured solution on the unit square with homogeneous
displacement BC (natural in mixed formulation -> just zero g_sigma).

Run from /Users/catalinradu/Documents/fem/PROJECTS/elasticity with the
BDM1 venv:
  /Users/catalinradu/BDM1/cpp/venv/bin/python RT1_P1plus_P1d.py
"""
import sys
sys.path.insert(0, '../../')  # parent dir = .../fem, where the pde pkg lives

import numpy as np
import gmsh
import pde
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import numpy.linalg as la
from scipy.sparse import hstack as sph, vstack as spv, csc_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

np.set_printoptions(precision=4, linewidth=160)

# ============================================================================
# Material + manufactured solution
# ============================================================================
mu  = 1.0
lam = 1.0  # avoid lambda compliance bug by using small/moderate lam

# u(x,y) = (sin(pi x) sin(pi y), sin(2pi x) sin(2pi y))
PI = np.pi
def u1_e(x, y): return np.sin(PI*x) * np.sin(PI*y)
def u2_e(x, y): return np.sin(2*PI*x) * np.sin(2*PI*y)
def u1x_e(x, y): return PI * np.cos(PI*x) * np.sin(PI*y)
def u1y_e(x, y): return PI * np.sin(PI*x) * np.cos(PI*y)
def u2x_e(x, y): return 2*PI * np.cos(2*PI*x) * np.sin(2*PI*y)
def u2y_e(x, y): return 2*PI * np.sin(2*PI*x) * np.cos(2*PI*y)
def u1xx_e(x, y): return -PI**2 * np.sin(PI*x) * np.sin(PI*y)
def u1yy_e(x, y): return -PI**2 * np.sin(PI*x) * np.sin(PI*y)
def u2xx_e(x, y): return -4*PI**2 * np.sin(2*PI*x) * np.sin(2*PI*y)
def u2yy_e(x, y): return -4*PI**2 * np.sin(2*PI*x) * np.sin(2*PI*y)
def u1xy_e(x, y): return PI**2 * np.cos(PI*x) * np.cos(PI*y)
def u2xy_e(x, y): return 4*PI**2 * np.cos(2*PI*x) * np.cos(2*PI*y)

# Linear elasticity div(sigma) = -f, sigma = lambda tr(eps) I + 2 mu eps
def f1(x, y):
    # f1 = -div(sigma_1) = -(d/dx (sigma_11) + d/dy (sigma_12))
    # sigma_11 = (lam+2mu) u1x + lam u2y
    # sigma_12 = mu (u1y + u2x)
    return -((lam + 2*mu) * u1xx_e(x, y) + lam * u2xy_e(x, y)
             + mu * (u1yy_e(x, y) + u2xy_e(x, y)))
def f2(x, y):
    return -(mu * (u1xy_e(x, y) + u2xx_e(x, y))
             + (lam + 2*mu) * u2yy_e(x, y) + lam * u1xy_e(x, y))

# Stress field for comparison
def s11_e(x, y): return (lam + 2*mu) * u1x_e(x, y) + lam * u2y_e(x, y)
def s12_e(x, y): return mu * (u1y_e(x, y) + u2x_e(x, y))
def s21_e(x, y): return mu * (u1y_e(x, y) + u2x_e(x, y))
def s22_e(x, y): return (lam + 2*mu) * u2y_e(x, y) + lam * u1x_e(x, y)
def rho_e(x, y): return 0.5 * (u1y_e(x, y) - u2x_e(x, y))


# ============================================================================
# Mesh
# ============================================================================
def make_mesh(h):
    gmsh.initialize()
    gmsh.open('squareg.geo')
    gmsh.option.setNumber("Mesh.Algorithm", 1)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    p, e, t, q = pde.petq_generate()
    gmsh.finalize()
    return pde.mesh(p, e, t, q)


# ============================================================================
# Assemble the saddle-point pieces shared by all variants
# ============================================================================
def assemble_common(MESH):
    """Stress mass (lumped via '2l') and div coupling. Returns sparse matrices.

    M block: 2*nb x 2*nb where nb = 2*nE + 2*nT (RT1 dim per scalar component).
    C block: 2*nb x 6*nT (P1d^2 displacement: 3 per triangle per component).
    """
    nE = MESH.NoEdges
    nT = MESH.nt
    nb = 2*nE + 2*nT  # RT1 dim per component

    # RT1 basis values, two flavours of quadrature
    phix_RT1_2l, phiy_RT1_2l = pde.hdiv.assemble(MESH, space='RT1', matrix='M', order='2l')
    divphi_RT1 = pde.hdiv.assemble(MESH, space='RT1', matrix='K', order=2)

    # Force L2 P1 (discontinuous, 3 per triangle) — namespace fix.
    from pde.l2.spaces import spaceInfo as l2_spaceInfo
    l2_spaceInfo(MESH, 'P1')
    phi_P1d_2 = pde.l2.assemble(MESH, space='P1', matrix='M', order=2)  # discontinuous P1

    D_2l = pde.int.assemble(MESH, order='2l')
    D_2  = pde.int.assemble(MESH, order=2)

    # RT1 mass via '2l' (degree-2 exact for RT1 vectors AND block-diagonal)
    Mh_x = phix_RT1_2l @ D_2l @ phix_RT1_2l.T  # nb x nb
    Mh_y = phiy_RT1_2l @ D_2l @ phiy_RT1_2l.T  # nb x nb
    Mh   = Mh_x + Mh_y                          # full vector mass

    # 2D compliance:  A sigma = 1/(2mu)(sigma - lam/(2mu+2lam) tr(sigma) I)
    # Bilinear form (A sigma, tau) on (sigma_1, sigma_2) with sigma_1 = (s11, s12),
    # sigma_2 = (s21, s22) reads
    #   = 1/(2mu)[ <sigma_1, tau_1> + <sigma_2, tau_2> ]
    #     - lam/(2mu(2mu+2lam)) ( s11 + s22 )( t11 + t22 )
    # The trace term couples sigma_1's x-component with sigma_2's y-component.
    # Build M as the 2x2 block matrix on [sigma_1; sigma_2] DOFs.
    zero_nb = csc_matrix((nb, nb))
    M_full = spv([
        sph([Mh, zero_nb]),
        sph([zero_nb, Mh]),
    ]).tocsc()
    # Cross-terms in trace: Mh_x couples sigma_1's x-component to itself; Mh_y
    # couples sigma_2's y-component to itself; M_xy_cross couples sigma_1's
    # x-component to sigma_2's y-component:
    M_xy_cross = phix_RT1_2l @ D_2l @ phiy_RT1_2l.T  # sigma_1_x mass tested against sigma_2_y
    T_full = spv([
        sph([Mh_x, M_xy_cross]),
        sph([M_xy_cross.T, Mh_y]),
    ]).tocsc()
    M = (1.0/(2*mu)) * (M_full - (lam/(2*mu + 2*lam)) * T_full)

    # Divergence coupling: C[sigma_dof, u_dof] = int (div phi_sigma) * phi_u
    # u_h in P1d^2: layout [u1; u2] each of size 3*nT.
    C_blk = divphi_RT1 @ D_2 @ phi_P1d_2.T  # nb x 3*nT
    zero_C = csc_matrix(C_blk.shape)
    C = spv([
        sph([C_blk, zero_C]),
        sph([zero_C, C_blk]),
    ]).tocsc()

    return M.tocsc(), C.tocsc(), nb, nT, nE, (phix_RT1_2l, phiy_RT1_2l)


def assemble_AS(MESH, gamma_space, quad_order):
    """Asymmetry coupling AS: (gamma_h, asym(sigma_h)) = int gamma (sigma_12 - sigma_21).

    Layout: sigma DOFs = [sigma_1 DOFs (nb), sigma_2 DOFs (nb)].
    AS rows = 2*nb. AS cols = dim(gamma_space).

    gamma_space:  'P1'   -> continuous P1, vertex nodal, dim = nP
                  'P1+'  -> continuous P1 + bubble per triangle, dim = nP + nT
    quad_order:   string or int passed to pde.hdiv.assemble for the RT1 basis
                  AND to pde.h1.assemble for the gamma basis.
    """
    # NAMESPACE COLLISION FIX: pde.h1 and pde.l2 both use 'P1' as a name with
    # different sizeM (np vs 3*nt). Force re-init of the H1 P1 entry so that
    # gamma actually uses the H1 P1 (continuous, vertex-nodal), not the L2 P1
    # (discontinuous, 3 per triangle) that was set up earlier by assemble_rhs.
    from pde.h1.spaces import spaceInfo as h1_spaceInfo
    h1_spaceInfo(MESH, gamma_space)

    phix_RT1, phiy_RT1 = pde.hdiv.assemble(MESH, space='RT1', matrix='M', order=quad_order)
    phi_gam = pde.h1.assemble(MESH, space=gamma_space, matrix='M', order=quad_order)
    D = pde.int.assemble(MESH, order=quad_order)

    # AS1 couples sigma_1's y-component (=sigma_12) to gamma   --> sign +
    # AS2 couples sigma_2's x-component (=sigma_21) to gamma   --> sign -
    AS1 = phiy_RT1 @ D @ phi_gam.T   # nb x dim(gamma)
    AS2 = phix_RT1 @ D @ phi_gam.T   # nb x dim(gamma)

    AS = spv([AS1, -AS2]).tocsc()  # (2*nb) x dim(gamma)
    return AS


def assemble_rhs(MESH, nb, nT):
    """Right-hand side: load vector for P1d^2 displacement.

    rhs_u = (f, v) with v in P1d^2.
    """
    # Same namespace fix: force L2 P1 (discontinuous, 3 per triangle).
    from pde.l2.spaces import spaceInfo as l2_spaceInfo
    l2_spaceInfo(MESH, 'P1')
    phi_P1d_4 = pde.l2.assemble(MESH, space='P1', matrix='M', order=4)
    D4 = pde.int.assemble(MESH, order=4)
    f1_eval = pde.int.evaluate(MESH, order=4, coeff=f1)
    f2_eval = pde.int.evaluate(MESH, order=4, coeff=f2)
    rhs1 = phi_P1d_4 @ D4 @ f1_eval.diagonal()   # length 3*nT
    rhs2 = phi_P1d_4 @ D4 @ f2_eval.diagonal()
    return rhs1, rhs2  # for u1, u2 blocks


# ============================================================================
# Schur reduction to u-only system
# ============================================================================
def reduce_to_u(M, C, AS, rhs_u_full, regularize_gg=False, eps_gg=0.0):
    """Eliminate sigma then gamma. Returns (S_u, rhs, gamma_schur_info).

    S_u: (6*nT, 6*nT) supposed-SPD operator on u (P1d^2).
    """
    print(f"  M: {M.shape}  C: {C.shape}  AS: {AS.shape}")

    # 1. Factor M once via sparse LU. We then build M^-1 X = (LU.solve(X)) for
    #    each of X = C and X = AS treated as a batch of dense columns.
    lu = spla.splu(M.tocsc())
    def Mi_apply(X):
        # X dense or sparse, treated as dense for the solve.
        Xd = X.toarray() if sp.issparse(X) else X
        return lu.solve(Xd)
    MiC  = Mi_apply(C)                       # (2nb, 6nT)
    MiAS = Mi_apply(AS)                      # (2nb, n_g)

    K_uu = csc_matrix(C.T @ MiC)             # (6nT, 6nT)
    K_ug = csc_matrix(C.T @ MiAS)            # (6nT, n_g)
    K_gg = csc_matrix(AS.T @ MiAS)           # (n_g, n_g)
    K_gu = csc_matrix(AS.T @ MiC)            # (n_g, 6nT)

    if regularize_gg and eps_gg > 0:
        K_gg = K_gg + eps_gg * sp.eye(K_gg.shape[0], format='csc')

    # 3. Eliminate gamma. Solve K_gg X = K_gu for X (n_g x 6nT).
    n_g = K_gg.shape[0]
    print(f"  K_gg dim: {n_g}, nnz: {K_gg.nnz}", end='')
    diag = K_gg.diagonal()
    off_max = (K_gg - sp.diags(diag)).max() if K_gg.nnz > 0 else 0.0
    is_diag = abs((K_gg - sp.diags(diag)).max()) < 1e-12 if K_gg.nnz > 0 else True
    print(f"   diag-only? {is_diag}   max-off-diag: {off_max:.2e}")

    # rank/spectrum of K_gg
    if n_g < 400:
        K_gg_dense = K_gg.toarray()
        evs = la.eigvalsh(0.5*(K_gg_dense + K_gg_dense.T))
        zero_count = int(np.sum(np.abs(evs) < max(1e-10, 1e-10*abs(evs).max())))
        print(f"  K_gg eigenvalues: min={evs.min():.3e}, max={evs.max():.3e}, "
              f"#zero={zero_count}")
    return K_uu, K_ug, K_gg, K_gu, rhs_u_full


def final_solve(K_uu, K_ug, K_gg, K_gu, rhs):
    """Form S = K_uu - K_ug K_gg^-1 K_gu and solve S u = rhs. Returns u, S."""
    n_u, n_g = K_uu.shape[0], K_gg.shape[0]
    # If K_gg is diagonal -> trivial; else sparse solve.
    if n_g == 0:
        u = spla.spsolve(K_uu.tocsc(), rhs)
        return u, K_uu

    # check diagonality
    diag = K_gg.diagonal()
    off_max = abs((K_gg - sp.diags(diag)).max())
    if off_max < 1e-12:
        Kgg_inv_diag = np.where(np.abs(diag) > 1e-14, 1.0/np.where(diag != 0, diag, 1), 0.0)
        # column-scale K_gu by Kgg_inv_diag
        Kgg_inv = sp.diags(Kgg_inv_diag)
        S = K_uu - K_ug @ Kgg_inv @ K_gu
    else:
        # solve K_gg X = K_gu  (n_g, n_u)
        # only practical for moderate n_g
        X = spla.spsolve(K_gg.tocsc(), K_gu.toarray())
        S = K_uu - K_ug @ X
    S = csc_matrix(S)
    return spla.spsolve(S.tocsc(), rhs), S


# ============================================================================
# Main: run all variants, all mesh sizes, report
# ============================================================================
def run_variant(name, MESH, M, C, AS, rhs):
    print(f"\n--- variant {name} ---")
    K_uu, K_ug, K_gg, K_gu, rhs_u = reduce_to_u(M, C, AS, rhs)
    K_gg_for_probe = K_gg
    K_gu_for_probe = K_gu
    u, S = final_solve(K_uu, K_ug, K_gg, K_gu, rhs_u)

    # Report SPD-ness of the reduced operator on u + characterise the
    # lowest-eigenvalue mode if rank-deficient. Use dense eig for small
    # matrices, sparse shift-invert eigsh for larger ones, so we always
    # get the structural kernel diagnostic.
    n_u = S.shape[0]
    if n_u <= 600:
        S_dense = S.toarray()
        S_sym_dense = 0.5*(S_dense + S_dense.T)
        evs, evecs = la.eigh(S_sym_dense)
        ev_min = evs[0]; ev_max = evs[-1]
        ev_next = evs[1] if len(evs) > 1 else ev_min
        zero_count = int(np.sum(np.abs(evs) < max(1e-10, 1e-10*abs(evs).max())))
        eigvec_min = evecs[:, 0]
    else:
        S_sym = 0.5*(S + S.T)
        try:
            vals, vecs = spla.eigsh(S_sym, k=2, sigma=0.0, which='LM', maxiter=2000)
            order = np.argsort(np.abs(vals))
            vals = vals[order]; vecs = vecs[:, order]
            ev_min = vals[0]; ev_next = vals[1]
            # rough max via Lanczos
            ev_max = spla.eigsh(S_sym, k=1, which='LA', return_eigenvectors=False)[0]
            zero_count = 1 if abs(ev_min) < max(1e-10, 1e-10*abs(ev_max)) else 0
            eigvec_min = vecs[:, 0]
        except Exception as exc:
            print(f"  sparse eigsh failed: {exc}")
            return u, S
    print(f"  S_u  ({n_u}x{n_u})  min(eig)={ev_min:.3e}  next={ev_next:.3e}  "
          f"max(eig)={ev_max:.3e}  gap-ratio={abs(ev_next)/max(abs(ev_min),1e-30):.2e}")
    if zero_count >= 1:
        nT_local = n_u // 6
        probe_rigid_rotation(MESH, eigvec_min, nT_local,
                             K_gg=K_gg_for_probe, K_gu=K_gu_for_probe,
                             n_g=K_gg_for_probe.shape[0] if K_gg_for_probe is not None else None)
    return u, S


def probe_rigid_rotation(MESH, null_vec, nT, K_gg=None, K_gu=None, n_g=None):
    """Test whether the given null vector of S_u is the rigid-rotation mode.

    Build the discrete rigid rotation u_RR = (y, -x) and various candidate
    modes, then project the null_vec onto a small subspace and report the
    best decomposition.
    """
    p = MESH.p
    t = MESH.t[:, 0:3]

    u_RR = np.zeros(6*nT)
    u_T1 = np.zeros(6*nT); u_T1[:3*nT] = 1.0
    u_T2 = np.zeros(6*nT); u_T2[3*nT:] = 1.0
    # cross-pattern (xy, -xy) — degree-2 mode, NOT in u_RR
    u_XY = np.zeros(6*nT)
    for tri in range(nT):
        for k in range(3):
            v = t[tri, k]
            x, y = p[v, 0], p[v, 1]
            u_RR[3*tri + k]        =  y
            u_RR[3*nT + 3*tri + k] = -x
            u_XY[3*tri + k]        =  x*y
            u_XY[3*nT + 3*tri + k] = -x*y

    def cos(a, b):
        na, nb = la.norm(a), la.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0

    print(f"  null-vec alignment with rigid rotation (y, -x):     {cos(null_vec, u_RR):+.4f}")
    print(f"  null-vec alignment with translation  (1, 0):        {cos(null_vec, u_T1):+.4f}")
    print(f"  null-vec alignment with translation  (0, 1):        {cos(null_vec, u_T2):+.4f}")
    print(f"  null-vec alignment with (xy, -xy):                   {cos(null_vec, u_XY):+.4f}")

    # Combined (rigid + the two translations): least-squares decomposition.
    A_combo = np.column_stack([u_RR, u_T1, u_T2])
    coeffs, _, _, _ = la.lstsq(A_combo, null_vec, rcond=None)
    proj = A_combo @ coeffs
    resid_frac = la.norm(null_vec - proj) / la.norm(null_vec)
    print(f"  LSQ decomp into [u_RR, u_T1, u_T2]: coeffs = {coeffs}")
    print(f"     residual fraction  = {resid_frac:.4f}  (smaller is better)")

    # Reconstruct the gamma part of the saddle kernel for this u-mode:
    # gamma_0 = -K_gg^-1 K_gu u_0  (since min eig of S_u ~ 0 -> joint kernel)
    if K_gg is not None and K_gu is not None:
        # K_gg is diagonal here (variant B/D);  invert by reciprocals.
        d = K_gg.diagonal()
        d_inv = np.where(np.abs(d) > 1e-14, 1.0/d, 0.0)
        rhs_g = -K_gu @ null_vec
        gamma_0 = d_inv * rhs_g
        # Is gamma_0 the constant function?  Constant in P1+ has all DOFs = 1.
        ones_g = np.ones_like(gamma_0)
        c = cos(gamma_0, ones_g)
        print(f"  gamma part of joint kernel: cos(gamma_0, constant) = {c:+.4f}")
        # Also split into vertex part vs bubble part if we know np
        nP = MESH.np
        if n_g == nP + nT:
            gamma_v   = gamma_0[:nP]
            gamma_b   = gamma_0[nP:]
            v_mean    = gamma_v.mean()
            b_mean    = gamma_b.mean()
            v_std     = gamma_v.std()
            b_std     = gamma_b.std()
            print(f"     vertex part: mean={v_mean:+.4f}, std={v_std:.4e} (small std -> constant)")
            print(f"     bubble part: mean={b_mean:+.4f}, std={b_std:.4e} (small std -> constant)")
            print(f"     ratio vertex_mean/bubble_mean = {v_mean/b_mean if b_mean!=0 else float('inf'):.4f}")
            print(f"     (expected = 1.0  if gamma_0 is exactly the constant function)")


def compute_errors(MESH, u, nT):
    """L2 error of u against the manufactured solution.

    u is concatenated [u1 (3*nT), u2 (3*nT)] in P1d ordering (vertex values
    per triangle).  Quick centroid-based L2 norm:
        err_T^2 = |T| * (u_h(centroid) - u_e(centroid))^2.
    """
    u1 = u[:3*nT]
    u2 = u[3*nT:]
    p = MESH.p
    t = MESH.t[:, 0:3]

    e1_sq = 0.0
    e2_sq = 0.0
    for tri in range(nT):
        v0, v1, v2 = t[tri, 0], t[tri, 1], t[tri, 2]
        x0, y0 = p[v0, 0], p[v0, 1]
        x1, y1 = p[v1, 0], p[v1, 1]
        x2, y2 = p[v2, 0], p[v2, 1]
        cx = (x0 + x1 + x2) / 3.0
        cy = (y0 + y1 + y2) / 3.0
        area = 0.5 * abs((x1 - x0)*(y2 - y0) - (x2 - x0)*(y1 - y0))
        u1h_c = (u1[3*tri] + u1[3*tri+1] + u1[3*tri+2]) / 3.0
        u2h_c = (u2[3*tri] + u2[3*tri+1] + u2[3*tri+2]) / 3.0
        e1_sq += area * (u1h_c - u1_e(cx, cy))**2
        e2_sq += area * (u2h_c - u2_e(cx, cy))**2
    return np.sqrt(e1_sq), np.sqrt(e2_sq)


def main():
    sizes = [0.5, 0.25, 0.125, 0.0625]
    errs = {'A': [], 'B': [], 'C': []}
    rates = {'A': [], 'B': [], 'C': []}

    for h in sizes:
        print("="*78)
        print(f"  Mesh size h = {h}")
        print("="*78)
        MESH = make_mesh(h)
        nT = MESH.nt
        nE = MESH.NoEdges
        nP = MESH.np
        print(f"  np = {nP}, nE = {nE}, nT = {nT}")

        M, C, nb, _, _, _ = assemble_common(MESH)
        rhs1, rhs2 = assemble_rhs(MESH, nb, nT)
        rhs_u_full = np.r_[rhs1, rhs2]

        # Variant A: vertex rule (order=1) on AS, P1c gamma
        AS_A = assemble_AS(MESH, gamma_space='P1', quad_order=1)
        try:
            u_A, S_A = run_variant("A: AS vertex-rule, gamma P1c", MESH, M, C, AS_A, rhs_u_full)
            e1, e2 = compute_errors(MESH, u_A, nT)
            print(f"  errors: |u1-u1_e|={e1:.4e}  |u2-u2_e|={e2:.4e}")
            errs['A'].append(e1 + e2)
        except Exception as exc:
            print(f"  variant A FAILED: {exc}")
            errs['A'].append(np.nan)

        # Variant B: '2l' rule on AS, P1+ gamma (=P1c+bubble with mod basis)
        AS_B = assemble_AS(MESH, gamma_space='P1+', quad_order='2l')
        try:
            u_B, S_B = run_variant("B: AS '2l'-rule, gamma P1+ (DIAGONAL K_gg)", MESH, M, C, AS_B, rhs_u_full)
            e1, e2 = compute_errors(MESH, u_B, nT)
            print(f"  errors: |u1-u1_e|={e1:.4e}  |u2-u2_e|={e2:.4e}")
            errs['B'].append(e1 + e2)
        except Exception as exc:
            print(f"  variant B FAILED: {exc}")
            errs['B'].append(np.nan)

        # Variant D = variant B with one gamma DOF pinned to zero (e.g. the
        # first vertex), to kill the single global compatibility mode.
        try:
            # drop the first column of AS_B (== pinning gamma_0 = 0)
            n_g = AS_B.shape[1]
            keep = list(range(1, n_g))
            AS_D = AS_B[:, keep].tocsc()
            u_D, S_D = run_variant("D: variant B + pin gamma_0 = 0", MESH, M, C, AS_D, rhs_u_full)
            e1, e2 = compute_errors(MESH, u_D, nT)
            print(f"  errors: |u1-u1_e|={e1:.4e}  |u2-u2_e|={e2:.4e}")
            if 'D' not in errs:
                errs['D'] = []
                rates['D'] = []
            errs['D'].append(e1 + e2)
        except Exception as exc:
            print(f"  variant D FAILED: {exc}")
            if 'D' not in errs:
                errs['D'] = []
            errs['D'].append(np.nan)

        # Variant E = variant B with the *paper's* constraint: pin along xi^*
        # in the lumped inner product, i.e. enforce (gamma, xi^*)_h = 0.
        # In the prototype's basis (modified vertex hat + un-normalised bubble
        # phi_3 with phi_3(m_T)=1/27), xi^* has nodal values (1, -1/3) and
        # basis coordinates (1,...,1, -9,...,-9). We project AS column-space
        # orthogonal to this vector in the Euclidean sense. By Remark 4.7,
        # any 1-codim restriction works -- this lets us check that the
        # specific paper choice gives the same numerical solution as
        # variant D (different basis DOF pinning).
        try:
            n_g = AS_B.shape[1]
            v = np.zeros(n_g)
            v[:nP] = 1.0           # modified-hat coefficients (vertex DOFs)
            v[nP:] = -9.0          # bubble coefficients (un-normalised basis)
            v = v / la.norm(v)
            # build a basis Q of v^perp (n_g x (n_g-1)) via Householder reflection
            # Q maps reduced coords to full coords; the constraint AS_E = AS_B @ Q
            # enforces gamma = Q gamma_reduced, gamma in v^perp.
            # Use scipy null_space for clarity, but it's expensive; do Householder.
            e1 = np.zeros(n_g); e1[0] = 1.0
            u_h = v - e1; nrm = la.norm(u_h)
            if nrm > 1e-12:
                u_h = u_h / nrm
                # Q = I - 2 u u^T, restricted to columns 1..n_g-1 (drop col 0)
                # Equivalent: any vector in v^perp written as Q[:, 1:] @ alpha
                Q = np.eye(n_g) - 2.0 * np.outer(u_h, u_h)
                Q_perp = Q[:, 1:]   # n_g x (n_g - 1)
            else:
                Q_perp = np.eye(n_g)[:, 1:]
            # AS_B (sparse) @ Q_perp (dense) -> dense; wrap as csc.
            AS_E = sp.csc_matrix(AS_B.toarray() @ Q_perp)
            u_E, S_E = run_variant("E: variant B + pin xi* (paper's W_h^*)",
                                   MESH, M, C, AS_E, rhs_u_full)
            e1e, e2e = compute_errors(MESH, u_E, nT)
            print(f"  errors: |u1-u1_e|={e1e:.4e}  |u2-u2_e|={e2e:.4e}")
            if 'E' not in errs:
                errs['E'] = []
            errs['E'].append(e1e + e2e)
            # cross-check: compare u to u_D
            if 'u_D' in dir():
                rel_diff = la.norm(u_E - u_D) / max(la.norm(u_D), 1e-30)
                print(f"  ||u_E - u_D|| / ||u_D|| = {rel_diff:.3e}  (expect ~0)")
        except Exception as exc:
            print(f"  variant E FAILED: {exc}")
            if 'E' not in errs:
                errs['E'] = []
            errs['E'].append(np.nan)

        # Variant C: '2l' rule on AS, P1c gamma (no full lumping, sparse K_gg)
        AS_C = assemble_AS(MESH, gamma_space='P1', quad_order='2l')
        try:
            u_C, S_C = run_variant("C: AS '2l'-rule, gamma P1c (sparse K_gg, pinning?)", MESH, M, C, AS_C, rhs_u_full)
            e1, e2 = compute_errors(MESH, u_C, nT)
            print(f"  errors: |u1-u1_e|={e1:.4e}  |u2-u2_e|={e2:.4e}")
            errs['C'].append(e1 + e2)
        except Exception as exc:
            print(f"  variant C FAILED: {exc}")
            errs['C'].append(np.nan)

    # convergence rates
    print()
    print("="*78)
    print("  CONVERGENCE SUMMARY")
    print("="*78)
    for v in ['A', 'B', 'C', 'D', 'E']:
        if v not in errs:
            continue
        e = errs[v]
        print(f"\n  variant {v}: errors = {[f'{x:.3e}' if not np.isnan(x) else 'FAIL' for x in e]}")
        for i in range(1, len(e)):
            if not (np.isnan(e[i]) or np.isnan(e[i-1])):
                r = np.log2(e[i-1] / e[i])
                print(f"    rate(h: {sizes[i-1]} -> {sizes[i]})  =  {r:.3f}")


if __name__ == '__main__':
    main()
