#!/usr/bin/env python
"""
SPIKE (throwaway, 2026-11-14): drilling-type (u, gamma) stabilization for the
RT1^2 - P1d^2 - P1+ weak-symmetry elasticity scheme with '2l' lumping.

Penalty (Hughes-Brezzi drilling-rotation style, applied to the multiplier):

    s((u,g),(v,e)) = 2 mu delta * sum_T |T| (g(m_T) - R_T u) (e(m_T) - R_T v)

  g(m_T) = centroid nodal value of the P1+ rotation (= bubble dof / 27, since the
           modified P1+ vertex functions vanish at the centroid)  -> ONE gamma dof
           per term -> K_gg + S_gg stays DIAGONAL -> gamma still eliminates locally.
  R_T u  = a rotation 1/2(d_y u1 - d_x u2) recovered from u_h:
           'loc'   : from u_h|_T itself (P1 -> constant, O(h))
           'patch' : quadratic L2-fit of u_h over the vertex patch of T, rot at m_T

Exact solution satisfies g = 1/2(d_y u1 - d_x u2) pointwise -> s(exact, .) = 0.

Run:  /Users/radu/BDM1/cpp/venv/bin/python spike.py gates|stab|rates
"""
import sys, time
sys.path.insert(0, '/Users/radu/Documents/fem')
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
from scipy.sparse.csgraph import connected_components
import sympy as sy
import pde
from pde import quadrature

np.set_printoptions(precision=4, linewidth=160)
mu, lam = 1.0, 1.0
kappa = lam / (2*mu + 2*lam)

# ============================================================================
# exact solutions (u = 0 on boundary -> natural BC, no boundary term)
# ============================================================================
X, Y = sy.symbols('x y')

def make_solution(u1, u2):
    e11 = sy.diff(u1, X); e22 = sy.diff(u2, Y)
    e12 = (sy.diff(u1, Y) + sy.diff(u2, X)) / 2
    tr = e11 + e22
    s11 = lam*tr + 2*mu*e11; s22 = lam*tr + 2*mu*e22; s12 = 2*mu*e12
    f1 = -(sy.diff(s11, X) + sy.diff(s12, Y))
    f2 = -(sy.diff(s12, X) + sy.diff(s22, Y))
    g = (sy.diff(u1, Y) - sy.diff(u2, X)) / 2
    L = lambda e: sy.lambdify((X, Y), sy.simplify(e), 'numpy')
    return dict(u1=L(u1), u2=L(u2), s11=L(s11), s12=L(s12), s22=L(s22),
                f1=L(f1), f2=L(f2), g=L(g))

def ev(fn, x, y):
    return np.asarray(fn(x, y), dtype=float) + 0*x

SOLUTIONS = {
    'trig': (sy.sin(sy.pi*X)*sy.sin(sy.pi*Y), sy.sin(2*sy.pi*X)*sy.sin(2*sy.pi*Y)),
    'poly': (X*(1-X)*Y*(1-Y)*(1 + 2*X - Y + 3*X*Y),
             X*(1-X)*Y*(1-Y)*(X - 2*Y + 3*X**2)),
}

# ============================================================================
# deterministic meshes
# ============================================================================
def square_mesh(N, jitter=0.0, seed=1):
    xs = np.linspace(0, 1, N+1)
    XX, YY = np.meshgrid(xs, xs)
    p = np.c_[XX.ravel(), YY.ravel()]
    idx = lambda i, j: j*(N+1) + i
    T = []
    for j in range(N):
        for i in range(N):
            a, b, c, d = idx(i, j), idx(i+1, j), idx(i+1, j+1), idx(i, j+1)
            T += [[a, b, c], [a, c, d]]
    t = np.array(T, dtype=np.int64)
    E = []
    for i in range(N):
        E += [[idx(i, 0), idx(i+1, 0)], [idx(N, i), idx(N, i+1)],
              [idx(i+1, N), idx(i, N)], [idx(0, i+1), idx(0, i)]]
    e = np.array(E, dtype=np.int64)
    if jitter > 0:
        rng = np.random.default_rng(seed)
        h = 1.0 / N
        inner = (p[:, 0] > 1e-12) & (p[:, 0] < 1-1e-12) & (p[:, 1] > 1e-12) & (p[:, 1] < 1-1e-12)
        p[inner] += jitter * h * rng.uniform(-1, 1, (inner.sum(), 2))
    x0, y0 = p[t[:, 0]].T; x1, y1 = p[t[:, 1]].T; x2, y2 = p[t[:, 2]].T
    det = (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0)
    assert det.min() > 0, "inverted triangle"
    t4 = np.c_[t, np.ones(len(t), dtype=np.int64)]
    e3 = np.c_[e, np.ones(len(e), dtype=np.int64)]
    return pde.mesh(p, e3, t4, np.empty((0, 5), dtype=np.int64))

def tri_geom(MESH):
    p = MESH.p; t = MESH.t[:, :3]
    x0, y0 = p[t[:, 0]].T; x1, y1 = p[t[:, 1]].T; x2, y2 = p[t[:, 2]].T
    det = (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0)
    gx = np.c_[y1-y2, y2-y0, y0-y1] / det[:, None]   # d lambda_j/dx
    gy = np.c_[x2-x1, x0-x2, x1-x0] / det[:, None]   # d lambda_j/dy
    return det/2, gx, gy

# ============================================================================
# own scalar evaluation matrices (column layout = pde: ELEMENT-major, col = k*nqp + i)
# ============================================================================
def scalar_eval(MESH, space, order):
    qp, we = quadrature.dunavant(order); nq = len(we); nt = MESH.nt
    t = MESH.t[:, :3]; ar = np.arange(nt)
    rows, cols, vals = [], [], []
    for i in range(nq):
        x, y = qp[0, i], qp[1, i]
        l = [1-x-y, x, y]; b = x*y*(1-x-y)
        col = ar*nq + i
        for j in range(3):
            if space == 'P1d':
                rows.append(3*ar + j); vals.append(np.full(nt, l[j]))
            elif space == 'P1c':
                rows.append(t[:, j]); vals.append(np.full(nt, l[j]))
            elif space == 'P1+':
                rows.append(t[:, j]); vals.append(np.full(nt, l[j] - 9*b))
            cols.append(col)
        if space == 'P1+':
            rows.append(MESH.np + ar); cols.append(col); vals.append(np.full(nt, b))
    size = {'P1d': 3*nt, 'P1c': MESH.np, 'P1+': MESH.np + nt}[space]
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(size, nq*nt))

def qp_coords(MESH, order):
    qp, we = quadrature.dunavant(order); p = MESH.p; t = MESH.t[:, :3]
    P0, P1, P2 = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    nq = len(we)
    xs = np.zeros((len(t), nq)); ys = np.zeros((len(t), nq))
    for i in range(nq):
        x, y = qp[0, i], qp[1, i]
        pt = P0*(1-x-y) + P1*x + P2*y
        xs[:, i] = pt[:, 0]; ys[:, i] = pt[:, 1]
    return xs.ravel(), ys.ravel()       # element-major, matches pde

# ============================================================================
# assembly
# ============================================================================
def compliance(Bx, By, D):
    Mxx = Bx @ D @ Bx.T; Myy = By @ D @ By.T; Mxy = Bx @ D @ By.T
    Mh = Mxx + Myy
    full = sp.bmat([[Mh, None], [None, Mh]])
    T = sp.bmat([[Mxx, Mxy], [Mxy.T, Myy]])
    return ((full - kappa*T) / (2*mu)).tocsc()

def assemble(MESH, rot_space, as_order):
    Bx, By = pde.hdiv.assemble(MESH, 'RT1', 'M', order='2l')
    M = compliance(Bx, By, pde.int.assemble(MESH, order='2l'))
    Kdiv = pde.hdiv.assemble(MESH, 'RT1', 'K', order=2)
    Cb = Kdiv @ pde.int.assemble(MESH, order=2) @ scalar_eval(MESH, 'P1d', 2).T
    C = sp.bmat([[Cb, None], [None, Cb]]).tocsc()
    BxA, ByA = pde.hdiv.assemble(MESH, 'RT1', 'M', order=as_order)
    DA = pde.int.assemble(MESH, order=as_order)
    W = scalar_eval(MESH, rot_space, as_order)
    AS = sp.vstack([ByA @ DA @ W.T, -(BxA @ DA @ W.T)]).tocsc()   # (gamma, s12 - s21)
    return M, C, AS

def rhs(MESH, sol):
    Pd = scalar_eval(MESH, 'P1d', 5); D = pde.int.assemble(MESH, order=5)
    x, y = qp_coords(MESH, 5)
    return np.r_[Pd @ (D @ ev(sol['f1'], x, y)), Pd @ (D @ ev(sol['f2'], x, y))]

def block_inverse(M):
    A = M.tocsr().copy()
    A.data[np.abs(A.data) < 1e-13*np.abs(A.data).max()] = 0; A.eliminate_zeros()
    ncomp, lab = connected_components(A, directed=False)
    order = np.argsort(lab, kind='stable'); starts = np.r_[0, np.cumsum(np.bincount(lab))]
    R, Cc, V = [], [], []
    for c in range(ncomp):
        idx = order[starts[c]:starts[c+1]]
        inv = np.linalg.inv(A[idx][:, idx].toarray())
        R.append(np.repeat(idx, len(idx))); Cc.append(np.tile(idx, len(idx))); V.append(inv.ravel())
    Minv = sp.csc_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), shape=M.shape)
    return Minv, ncomp

def mass_uv(MESH, rot_space):
    D = pde.int.assemble(MESH, order=5)
    Pd = scalar_eval(MESH, 'P1d', 5); Mu = Pd @ D @ Pd.T
    W = scalar_eval(MESH, rot_space, 5); Mg = W @ D @ W.T
    return sp.block_diag([Mu, Mu, Mg]).tocsc()

# ============================================================================
# rotation recovery R : u_h (6 nt) -> nt values
# ============================================================================
def R_local(MESH):
    nt = MESH.nt; _, gx, gy = tri_geom(MESH)
    rows = np.repeat(np.arange(nt), 3)
    c1 = (3*np.arange(nt)[:, None] + np.arange(3)).ravel()
    return sp.csr_matrix((np.r_[0.5*gy.ravel(), -0.5*gx.ravel()],
                          (np.r_[rows, rows], np.r_[c1, 3*nt + c1])), shape=(nt, 6*nt))

def R_patch(MESH, kind='vertex'):
    """Quadratic fit q minimising sum_{T' in patch} ||Pi_{T'} q - u_h||^2_{T'} (exact for
    quadratics when u_h = L2 projection), rot q at m_T.
    kind='vertex': patch = elements sharing a vertex with T.
    kind='edge'  : patch = T + edge neighbours (falls back to vertex patch if < 4 elements)."""
    p = MESH.p; t = MESH.t[:, :3]; nt = MESH.nt; nP = MESH.np
    area, _, _ = tri_geom(MESH)
    v2t = sp.csr_matrix((np.ones(3*nt), (t.ravel(), np.repeat(np.arange(nt), 3))), shape=(nP, nt))
    t2t_v = (v2t.T @ v2t).tocsr()
    t2t_e = t2t_v.copy(); t2t_e.data = (t2t_e.data >= 2).astype(float); t2t_e.eliminate_zeros()
    t2t = t2t_v if kind == 'vertex' else t2t_e
    qp, we = quadrature.dunavant(4)
    lq = np.array([1-qp[0]-qp[1], qp[0], qp[1]])                 # 3 x nq
    P0, P1, P2 = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    Q = (P0[:, None, :]*lq[0][None, :, None] + P1[:, None, :]*lq[1][None, :, None]
         + P2[:, None, :]*lq[2][None, :, None])                  # nt x nq x 2
    Wq = area[:, None] * we[None, :]
    Minv_ref = np.linalg.inv(np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 12.0)
    mp = (P0 + P1 + P2) / 3
    rows, cols, vals = [], [], []
    for k in range(nt):
        patch = t2t.indices[t2t.indptr[k]:t2t.indptr[k+1]]
        if len(patch) < 4:
            patch = t2t_v.indices[t2t_v.indptr[k]:t2t_v.indptr[k+1]]
        h = np.sqrt(area[k])
        s = (Q[patch, :, 0] - mp[k, 0]) / h; r = (Q[patch, :, 1] - mp[k, 1]) / h
        mono = np.stack([np.ones_like(s), s, r, s*s, s*r, r*r], axis=-1)   # np x nq x 6
        G = np.einsum('jq,pq,pqm->pjm', lq, Wq[patch], mono)             # np x 3 x 6
        A = np.einsum('pjm,jl,pln,p->mn', G, Minv_ref, G, 1/area[patch])
        Gt = G.transpose(2, 0, 1).reshape(6, -1)                         # 6 x (np*3)
        Xs = np.linalg.solve(A, Gt)
        dofs = (3*patch[:, None] + np.arange(3)).ravel()
        rows.append(np.full(2*len(dofs), k)); cols.append(np.r_[dofs, 3*nt + dofs])
        vals.append(np.r_[0.5*Xs[2]/h, -0.5*Xs[1]/h])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(nt, 6*nt))

def penalty(MESH, R, delta):
    nt, nP = MESH.nt, MESH.np
    area, _, _ = tri_geom(MESH)
    G = sp.csr_matrix((np.full(nt, 1/27), (np.arange(nt), nP + np.arange(nt))), shape=(nt, nP + nt))
    L = sp.hstack([-R, G]).tocsr()
    return (L.T @ sp.diags(2*mu*delta*area) @ L).tocsc()

# ============================================================================
# a "variant" = (rotation space, AS rule, recovery, delta, pin)
# ============================================================================
VARIANTS = {
    'C   (P1c, ref)':        dict(rot='P1c', asq='2l', R=None,    d=0.0, pin=False),
    'B   (P1+, pinned)':     dict(rot='P1+', asq='2l', R=None,    d=0.0, pin=True),
    'B+loc   d=1':           dict(rot='P1+', asq='2l', R='loc',   d=1.0, pin=False),
    'B+patch d=0.1':         dict(rot='P1+', asq='2l', R='patch', d=0.1, pin=False),
    'B+patch d=1':           dict(rot='P1+', asq='2l', R='patch', d=1.0, pin=False),
    'B+patch d=10':          dict(rot='P1+', asq='2l', R='patch', d=10.0, pin=False),
    'B+edge  d=1':           dict(rot='P1+', asq='2l', R='patch', d=1.0, pin=False, patch='edge'),
    'B+edge  d=10':          dict(rot='P1+', asq='2l', R='patch', d=10.0, pin=False, patch='edge'),
}

def build(MESH, v):
    M, C, AS = assemble(MESH, v['rot'], v['asq'])
    Minv, nblk = block_inverse(M)
    B = sp.hstack([C, AS]).tocsc()
    K = (B.T @ Minv @ B).tocsc()
    if v['R'] is not None:
        R = R_local(MESH) if v['R'] == 'loc' else R_patch(MESH, kind=v.get('patch', 'vertex'))
        K = (K + penalty(MESH, R, v['d'])).tocsc()
    return dict(M=M, Minv=Minv, B=B, K=K, nblk=nblk, nu=C.shape[1], ng=AS.shape[1])

def solve(MESH, v, sys_, sol):
    F = np.r_[rhs(MESH, sol), np.zeros(sys_['ng'])]
    K = sys_['K']; n = K.shape[0]
    keep = np.arange(n)
    if v['pin']:
        keep = np.delete(keep, sys_['nu'])            # pin first gamma (vertex) dof
    x = np.zeros(n)
    x[keep] = spla.spsolve(K[keep][:, keep].tocsc(), F[keep])
    sig = -(sys_['Minv'] @ (sys_['B'] @ x))
    return x, sig

def errors(MESH, v, sol, x, sig, nu):
    nt = MESH.nt
    D = pde.int.assemble(MESH, order=5); w = D.diagonal()
    xq, yq = qp_coords(MESH, 5)
    Bx, By = pde.hdiv.assemble(MESH, 'RT1', 'M', order=5)
    nb = Bx.shape[0]; s1, s2 = sig[:nb], sig[nb:]
    es = (Bx.T@s1 - ev(sol['s11'], xq, yq))**2 + (By.T@s1 - ev(sol['s12'], xq, yq))**2 \
       + (Bx.T@s2 - ev(sol['s12'], xq, yq))**2 + (By.T@s2 - ev(sol['s22'], xq, yq))**2
    Pd = scalar_eval(MESH, 'P1d', 5)
    eu = (Pd.T@x[:3*nt] - ev(sol['u1'], xq, yq))**2 + (Pd.T@x[3*nt:6*nt] - ev(sol['u2'], xq, yq))**2
    W = scalar_eval(MESH, v['rot'], 5)
    eg = (W.T@x[nu:] - ev(sol['g'], xq, yq))**2
    # gamma error on elements at least 2 layers away from the boundary
    p = MESH.p; t = MESH.t[:, :3]; h = 1.0/np.sqrt(nt/2)
    bd = (p[:, 0] < 2.01*h) | (p[:, 0] > 1-2.01*h) | (p[:, 1] < 2.01*h) | (p[:, 1] > 1-2.01*h)
    inner = ~bd[t].any(axis=1); nq = len(w)//nt
    mask = np.repeat(inner, nq)
    return np.sqrt(w@es), np.sqrt(w@eu), np.sqrt(w@eg), np.sqrt(w[mask]@eg[mask])

# ============================================================================
# experiments
# ============================================================================
def low_eigs(K, N, k=3):
    if K.shape[0] <= 4500:
        ev_ = sla.eigh(K.toarray(), N.toarray(), eigvals_only=True, subset_by_index=[0, k-1])
    else:
        ev_ = spla.eigsh(K, k=k, M=N, sigma=-1e-6, which='LM', return_eigenvectors=False)
    return np.sort(ev_)

def run_gates():
    print("GATE 1: patch recovery exact on quadratics (u_h = L2 projection)")
    MESH = square_mesh(6, jitter=0.25)
    nt = MESH.nt
    Pd = scalar_eval(MESH, 'P1d', 5); D = pde.int.assemble(MESH, order=5); xq, yq = qp_coords(MESH, 5)
    Mu = (Pd @ D @ Pd.T).tocsc()
    q1 = lambda x, y: 1 + 2*x - 3*y + 4*x*x - 5*x*y + 6*y*y
    q2 = lambda x, y: -1 + x + 7*y - 2*x*x + 3*x*y - 4*y*y
    u = np.r_[spla.spsolve(Mu, Pd @ (D @ q1(xq, yq))), spla.spsolve(Mu, Pd @ (D @ q2(xq, yq)))]
    mp = MESH.mp[:nt]
    rot_ex = 0.5*((-3 - 5*mp[:, 0] + 12*mp[:, 1]) - (1 - 4*mp[:, 0] + 3*mp[:, 1]))
    print(f"   max |R_patch u - rot(m_T)| = {np.abs(R_patch(MESH)@u - rot_ex).max():.2e}   "
          f"(R_loc: {np.abs(R_local(MESH)@u - rot_ex).max():.2e})")

    print("GATE 2: lumped stress mass block count, K_gg diagonality (P1+/2l), +S still diagonal")
    MESH = square_mesh(6, jitter=0.25)
    for name in ['B   (P1+, pinned)', 'B+patch d=1']:
        v = VARIANTS[name]; S = build(MESH, v)
        Kgg = S['K'][S['nu']:, S['nu']:]
        off = abs(Kgg - sp.diags(Kgg.diagonal())).max()
        print(f"   {name:22s} blocks={S['nblk']} (nP+nT={MESH.np+MESH.nt})  max|offdiag K_gg|={off:.2e}")

    print("GATE 3: monolithic saddle == reduced (u,g) solve == displacement-only (diag gamma elim)")
    sol = make_solution(*SOLUTIONS['poly'])
    v = VARIANTS['B+patch d=1']; S = build(MESH, v)
    x, sig = solve(MESH, v, S, sol)
    nu, ng = S['nu'], S['ng']
    Ssad = sp.bmat([[S['M'], S['B']], [S['B'].T, -(S['K'] - S['B'].T @ S['Minv'] @ S['B'])]]).tocsc()
    Fu = rhs(MESH, sol)
    z = spla.spsolve(Ssad, np.r_[np.zeros(S['M'].shape[0]), -Fu, np.zeros(ng)])
    print(f"   |x_saddle - x_reduced|/|x| = {np.linalg.norm(z[S['M'].shape[0]:] - x)/np.linalg.norm(x):.2e}")
    K = S['K']; Kuu = K[:nu, :nu]; Kug = K[:nu, nu:]; dg = K[nu:, nu:].diagonal()
    Su = (Kuu - Kug @ sp.diags(1/dg) @ Kug.T).tocsc()
    uu = spla.spsolve(Su, Fu)
    print(f"   |u_disp-only - u_full|/|u| = {np.linalg.norm(uu - x[:nu])/np.linalg.norm(x[:nu]):.2e}"
          f"   (S_u size {Su.shape[0]} = 6 nT, nnz/row {Su.nnz/Su.shape[0]:.1f})")

def run_stab(jitters=(0.0, 0.25), Ns=(4, 8, 16, 32)):
    names = ['C   (P1c, ref)', 'B   (P1+, pinned)', 'B+loc   d=1', 'B+patch d=0.1', 'B+patch d=1', 'B+patch d=10']
    for jit in jitters:
        print(f"\n=== STABILITY  jitter={jit}:  sqrt(lambda_1), sqrt(lambda_2) of (K+S) x = lambda N x ===")
        print(f"{'variant':24s}" + "".join(f"  N={N:<14d}" for N in Ns))
        res = {n: [] for n in names}
        for N in Ns:
            MESH = square_mesh(N, jitter=jit)
            for n in names:
                v = dict(VARIANTS[n]); v['pin'] = False   # look at raw spectrum, no pin
                S = build(MESH, v); Nm = mass_uv(MESH, v['rot'])
                e = low_eigs(S['K'], Nm, k=2)
                res[n].append(np.sqrt(np.maximum(e, 0)))
        for n in names:
            print(f"{n:24s}" + "".join(f"  {a[0]:.2e} {a[1]:.2e}" for a in res[n]))
        sys.stdout.flush()

def probe_kernel():
    """For the UNSTABILISED P1+ scheme: is the kernel (u0, xi*) visible to the penalty?"""
    print("\n=== KERNEL PROBE (P1+, 2l, no penalty) ===")
    for jit in (0.0, 0.25):
        MESH = square_mesh(8, jitter=jit); nt, nP = MESH.nt, MESH.np
        v = VARIANTS['B   (P1+, pinned)']; S = build(MESH, v); Nm = mass_uv(MESH, 'P1+')
        w, V = sla.eigh(S['K'].toarray(), Nm.toarray(), subset_by_index=[0, 1])
        x0 = V[:, 0]; nu = S['nu']; g = x0[nu:]
        gv = g[:nP].mean(); gm = (g[nP:]/27).mean()
        x0 = x0 / gv; g = g / gv
        Rl = R_local(MESH) @ x0[:nu]; Rp = R_patch(MESH) @ x0[:nu]; gmT = g[nP:]/27
        print(f" jitter={jit}: lambda_1={w[0]:.1e}  gamma(v): mean 1, std {g[:nP].std():.1e};  "
              f"gamma(m_T)/gamma(v) = {gm/gv:+.4f}")
        print(f"   R_loc u0 : mean {Rl.mean():+.4f} std {Rl.std():.2e}  -> penalty residual rms "
              f"{np.sqrt(np.mean((gmT-Rl)**2)):.3f}")
        print(f"   R_patch u0: mean {Rp.mean():+.4f} std {Rp.std():.2e}  -> penalty residual rms "
              f"{np.sqrt(np.mean((gmT-Rp)**2)):.3f}")
    # exact-integration pairing: does a kernel exist there too (Stokes argument)?
    MESH = square_mesh(8)
    for asq in ('2l', 4):
        v = dict(rot='P1+', asq=asq, R=None, d=0.0, pin=False); S = build(MESH, v)
        e = low_eigs(S['K'], mass_uv(MESH, 'P1+'), k=2)
        print(f"   P1+ with AS rule {asq!s:3s}: lambda_1={e[0]:.2e}  lambda_2={e[1]:.2e}")

def run_rates(names=None, Ns=(4, 8, 16, 32, 64), sols=('trig', 'poly'), jitters=(0.0, 0.25)):
    names = names or list(VARIANTS)
    for jit in jitters:
        for sname in sols:
            sol = make_solution(*SOLUTIONS[sname])
            print(f"\n=== RATES  solution={sname}  jitter={jit} ===")
            E = {n: [] for n in names}
            for N in Ns:
                MESH = square_mesh(N, jitter=jit)
                for n in names:
                    v = VARIANTS[n]; S = build(MESH, v)
                    x, sig = solve(MESH, v, S, sol)
                    E[n].append(errors(MESH, v, sol, x, sig, S['nu']))
            for n in names:
                e = np.array(E[n])
                r = np.log2(e[:-1]/e[1:])
                print(f"  {n:22s} err(fin) sig {e[-1,0]:.2e} u {e[-1,1]:.2e} g {e[-1,2]:.2e} | rates "
                      + " ".join(f"[{a:4.2f} {b:4.2f} {c:4.2f} | gi {d:4.2f}]" for a, b, c, d in r))
            sys.stdout.flush()

if __name__ == '__main__':
    t0 = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else 'gates'
    if what == 'gates': run_gates()
    if what == 'stab': probe_kernel(); run_stab()
    if what == 'rates':
        Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else (4, 8, 16, 32)
        names = sys.argv[3].split(';') if len(sys.argv) > 3 else \
            ['C   (P1c, ref)', 'B   (P1+, pinned)', 'B+patch d=0.1', 'B+patch d=1', 'B+patch d=10']
        run_rates(names=names, Ns=Ns)
    print(f"\n[{time.time()-t0:.1f}s]")
