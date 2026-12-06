#!/usr/bin/env python
"""
Can paired-edge lumping (PEL) of the RT1 stress be combined with an asymmetry pairing whose
rotation unknowns each read only ONE stress block?  (2026-12-06)

Setting: stress rows in RT1, the PEL moment mass of paper2d (Sec. 4.2, K = I per row, so the
rows decouple), a rotation unknown attached to a cluster of stress blocks (an edge group of
the PEL partition, together with the private blocks of the triangles whose paired edges lie
in it).  If every rotation unknown reads only the blocks of its cluster, the rotation
matrix ASᵀ M⁻¹ AS is block diagonal with one block per cluster.

Two necessary conditions for second order:
  (E0) the pairing is exact for constant rotations and every stress:
       sum_a l_a(tau) = int as(tau) dx.  Since different clusters read disjoint dual
       variables, this FORCES the cluster functional: sum_{a in C} l_a = L_C(.; 1), the part
       of int as(tau) dx that belongs to the dual variables of the cluster.
  (C1) symmetric stresses are paired to zero, l_a(q) = 0 for symmetric q in P1 (patch test;
       the constraint b_h(I sigma, eta) = O(h^2)).  With (E0): L_C(q; 1) = 0.
Analysis (checked below): on every triangle, the single-edge part of int_T as(q) dx for
symmetric linear q equals
    s_T(q) = c_T Im( e^{2 i theta} (a - i b)(m_s) ),  c_T = (1 - lambda_T) |T| / 3,
with theta the angle of the normal of the single edge, m_s its midpoint, a = (q11 - q22)/2,
b = q12.  The paired+private part is -s_T(q).  Hence for every cluster C
    L_C(q; 1) = sum_{T: single edge in C, paired edges not} s_T(q)
              - sum_{T: paired edges in C, single edge not} s_T(q),
and (C1) is the complex 'flow balance'
    sum_in z_T (1, x_s, y_s) = sum_out z_T (1, x_s, y_s),  z_T = c_T e^{2 i theta_T},
six real equations per cluster for the positive unknowns c_T in (0, |T|/3).

Run:  <PEL venv>/bin/python pel_asym.py exact|mesh|lp
"""
import sys
import numpy as np
import sympy as sy

sys.path.insert(0, '/Users/radu/Documents/MATLAB/TeX/PAPERS/paired.edge.lumping.rt0/implementation')
from paired_edges import pair_triangle_edges  # noqa: E402

# ============================================================================
# Part A: exact local construction (sympy), checks against paper2d
# ============================================================================
X, Y, S, T_ = sy.symbols('x y s t')
BASIS = [(1, 0), (X, 0), (Y, 0), (0, 1), (0, X), (0, Y), (X**2, X*Y), (X*Y, Y**2)]   # RT1, U_T = first 6

def tri_int(f, P):
    A, B, C = [sy.Matrix(p) for p in P]
    xs = A + S*(B - A) + T_*(C - A)
    J = abs((B - A)[0]*(C - A)[1] - (B - A)[1]*(C - A)[0])
    g = sy.expand(sy.sympify(f).subs({X: xs[0], Y: xs[1]}, simultaneous=True)) * J
    return sy.integrate(sy.integrate(g, (T_, 0, 1 - S)), (S, 0, 1))

def edge_mom(v, P0, P1, j):
    P0, P1 = sy.Matrix(P0), sy.Matrix(P1)
    d = P1 - P0; L = sy.sqrt(d.dot(d)); n = sy.Matrix([d[1], -d[0]]) / L   # right normal
    xs = P0 + S*d
    Lj = 1 if j == 0 else 2*S - 1
    g = sy.sympify(v[0]*n[0] + v[1]*n[1]).subs({X: xs[0], Y: xs[1]}, simultaneous=True) * Lj * L
    return sy.integrate(sy.expand(g), (S, 0, 1)), n

def local_exact(P, lam):
    """P = (A, B, C) counterclockwise, A = apex (paired edges AB, AC), single edge BC."""
    A, B, C = P
    area = sy.Rational(1, 2)*abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0]))
    nb = len(BASIS)
    Mass = sy.Matrix(nb, nb, lambda i, j: tri_int(BASIS[i][0]*BASIS[j][0] + BASIS[i][1]*BASIS[j][1], P))
    # outward normals for CCW: edge P0->P1 has outward normal = right normal
    def moms(P0, P1):
        return sy.Matrix([[edge_mom(BASIS[k], P0, P1, j)[0] for k in range(nb)] for j in (0, 1)])
    Tp = sy.Matrix.vstack(moms(A, B), moms(C, A))            # paired: AB, CA (outward)
    Ts = moms(B, C)                                           # single: BC
    sl = sy.sqrt((C[0]-B[0])**2 + (C[1]-B[1])**2)
    om = [area/(3*sl**2), 3*area/(2*sl**2)]                  # k = 1, K = I
    Es = Ts.T * sy.diag(*om) * Ts                             # e^s on RT1
    U = list(range(6))
    Alam = (Mass - (1 - lam)*Es)[U, U]
    Cp = Tp[:, U]
    E = (Cp * Alam.inv() * Cp.T).inv()
    eT = Tp.T * E * Tp + (1 - lam)*Es                         # e_T on RT1
    Q = [0, 3]                                                # constants e1, e2
    Z = (Mass - eT)[Q, :]                                     # zeta_i(v) = a(q_i,v) - e(q_i,v)
    N = (Mass - eT)[Q, Q]
    m = eT + Z.T * N.inv() * Z                                # moment mass on RT1
    F = sy.Matrix.vstack(Tp, Ts, Z)                           # functionals: 4 paired, 2 single, 2 private
    Psi = F.inv()                                             # columns: dual basis
    return dict(Mass=Mass, m=sy.simplify(m), F=F, Psi=Psi, area=area, sl=sl)

def run_exact():
    print("Part A (exact): moment mass for RT1, K = I")
    P = [(0, 0), (1, 0), (0, 1)]; L = local_exact(P, sy.Rational(1, 2)); m = L['m']
    d = m[6, 2] - m[7, 1]
    print(f"  paper Remark rem:rtk_k0: m(f1,g1) - m(f2,g2) = {d}   (paper: 1/576 in absolute value)")
    for P, lam in (([(0, 0), (3, 1), (1, 2)], sy.Rational(1, 3)), ([(sy.Rational(1, 2), 1), (0, 0), (2, 0)], sy.Rational(2, 5))):
        L = local_exact(P, lam); m, Mass, Psi, area, sl = L['m'], L['Mass'], L['Psi'], L['area'], L['sl']
        # Q3: exact for constants (basis 0, 3) against all;  Q1: exact on U_T x Z_T
        q3 = max(abs(sy.nsimplify(m[i, j] - Mass[i, j])) for i in (0, 3) for j in range(8))
        Zt = [sy.Matrix([1, 0, 0, 0, 0, 0, 0, 0]), sy.Matrix([0, 0, 0, 1, 0, 0, 0, 0]),
              sy.Matrix([0, 1, 0, 0, 0, -1, 0, 0]), sy.Matrix([0, 0, 1, 0, 0, 0, 0, 0]),
              sy.Matrix([0, 0, 0, 0, 1, 0, 0, 0])]                     # div-free P1 fields
        q1 = max(abs(sy.simplify((sy.eye(8)[:, i].T * (m - Mass) * z)[0])) for i in range(6) for z in Zt)
        pos = bool(np.linalg.eigvalsh(np.array(m.evalf(30), dtype=float)).min() > 0)
        # integrals of the single-edge dual functions
        I = sy.Matrix([[tri_int(sy.sympify(BASIS[k][c]), P) for k in range(8)] for c in (0, 1)])
        W0 = sy.simplify(I * Psi[:, 4]); W1 = sy.simplify(I * Psi[:, 5])
        A, B, C = P
        n = sy.Matrix([C[1]-B[1], -(C[0]-B[0])]) / sl
        pred = sy.simplify((1 - lam)*area/(3*sl) * n)
        print(f"  triangle {P}, lambda={lam}: Q3 defect {q3}, Q1 defect {q1}, SPD {pos}")
        print(f"     int psi_(s,0) = {list(W0)}  predicted (1-lambda)|T|/(3|s|) n = {list(pred)}   int psi_(s,1) = {list(W1)}")
        # private part of int_T as(q) for symmetric linear q, single-edge part and the identity
        q11, q12, q22 = sy.symbols('q11 q12 q22', cls=sy.Function)
        a0, a1, a2, b0, b1, b2, c0, c1, c2 = sy.symbols('a0 a1 a2 b0 b1 b2 c0 c1 c2')
        Q11 = a0 + a1*X + a2*Y; Q12 = b0 + b1*X + b2*Y; Q22 = c0 + c1*X + c2*Y
        row1 = sy.Matrix([Q11.coeff(X, 0).coeff(Y, 0), a1, a2, Q12.coeff(X, 0).coeff(Y, 0), b1, b2, 0, 0])
        row2 = sy.Matrix([b0, b1, b2, c0, c1, c2, 0, 0])
        y1 = L['F'] * row1; y2 = L['F'] * row2
        contrib = [sy.expand(y1[k]*(I[1, :]*Psi[:, k])[0] - y2[k]*(I[0, :]*Psi[:, k])[0]) for k in range(8)]
        paired, single, private = sum(contrib[:4]), sum(contrib[4:6]), sum(contrib[6:])
        ms = ((B[0]+C[0])/sy.Integer(2), (B[1]+C[1])/sy.Integer(2))
        aa = ((Q11 - Q22)/2).subs({X: ms[0], Y: ms[1]}); bb = Q12.subs({X: ms[0], Y: ms[1]})
        th2c, th2s = n[0]**2 - n[1]**2, 2*n[0]*n[1]
        s_pred = (1 - lam)*area/3 * (aa*th2s - bb*th2c)
        print(f"     single part - s_T(q) = {sy.simplify(single - s_pred)};  paired+private+single = {sy.simplify(paired + private + single)}")
        print(f"     private part P_T(q) = {sy.factor(sy.simplify(private))}")

# ============================================================================
# Part B: meshes, the split of int as(q) over the clusters (floating point)
# ============================================================================
QW = np.array([0.225] + [0.132394152788506]*3 + [0.125939180544827]*3)
a1, b1, a2, b2 = 0.059715871789770, 0.470142064105115, 0.797426985353087, 0.101286507323456
QL = np.array([[1/3, 1/3, 1/3], [a1, b1, b1], [b1, a1, b1], [b1, b1, a1], [a2, b2, b2], [b2, a2, b2], [b2, b2, a2]])
GL = np.array([0.5 - np.sqrt(15)/10, 0.5, 0.5 + np.sqrt(15)/10]); GW = np.array([5, 8, 5]) / 18

def basis_vals(x, y):
    o, z = np.ones_like(x), np.zeros_like(x)
    return np.array([[o, z], [x, z], [y, z], [z, o], [z, x], [z, y], [x*x, x*y], [x*y, y*y]])   # 8 x 2 x npts

def local_float(P, lam):
    A, B, C = P; m0 = (A + B + C) / 3
    A, B, C = A - m0, B - m0, C - m0
    area = 0.5*abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0]))
    pts = QL @ np.array([A, B, C]); bv = basis_vals(pts[:, 0], pts[:, 1])
    Mass = np.einsum('icq,jcq,q->ij', bv, bv, QW*area)
    I = np.einsum('icq,q->ci', bv, QW*area)                           # 2 x 8
    def moms(P0, P1):
        d = P1 - P0; Ln = np.hypot(*d); n = np.array([d[1], -d[0]]) / Ln
        xs = P0[None, :] + GL[:, None]*d[None, :]; bv_ = basis_vals(xs[:, 0], xs[:, 1])
        vn = np.einsum('icq,c->iq', bv_, n)
        return np.array([vn @ (GW*Ln), vn @ (GW*Ln*(2*GL - 1))]), n, Ln
    m_ab, _, _ = moms(A, B); m_ca, _, _ = moms(C, A); Ts, n, sl = moms(B, C)
    Tp = np.vstack([m_ab, m_ca])
    om = np.array([area/(3*sl**2), 3*area/(2*sl**2)])
    Es = Ts.T @ np.diag(om) @ Ts
    U = slice(0, 6)
    Alam = (Mass - (1 - lam)*Es)[U, U]; Cp = Tp[:, U]
    E = np.linalg.inv(Cp @ np.linalg.solve(Alam, Cp.T))
    eT = Tp.T @ E @ Tp + (1 - lam)*Es
    Z = (Mass - eT)[[0, 3], :]; N = (Mass - eT)[np.ix_([0, 3], [0, 3])]
    m = eT + Z.T @ np.linalg.solve(N, Z)
    F = np.vstack([Tp, Ts, Z]); Psi = np.linalg.inv(F)
    return dict(m=m, Mass=Mass, F=F, Psi=Psi, I=I, area=area, n=n, sl=sl, m0=m0)

def square_mesh(N, jitter=0.0, seed=1, diag='right'):
    xs = np.linspace(0, 1, N+1); XX, YY = np.meshgrid(xs, xs); p = np.c_[XX.ravel(), YY.ravel()]
    idx = lambda i, j: j*(N+1) + i; t = []
    for j in range(N):
        for i in range(N):
            a, b, c, d = idx(i, j), idx(i+1, j), idx(i+1, j+1), idx(i, j+1)
            if diag == 'right' or (diag == 'alt' and (i + j) % 2 == 0):
                t += [[a, b, c], [a, c, d]]
            else:
                t += [[a, b, d], [b, c, d]]
    if jitter > 0:
        rng = np.random.default_rng(seed); h = 1.0/N
        inner = (p[:, 0] > 1e-12) & (p[:, 0] < 1-1e-12) & (p[:, 1] > 1e-12) & (p[:, 1] < 1-1e-12)
        p[inner] += jitter*h*rng.uniform(-1, 1, (inner.sum(), 2))
    return p, np.array(t)

def delaunay_mesh(n_int, seed=1):
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(seed); nb = int(np.sqrt(n_int)) + 1
    s = np.linspace(0, 1, nb + 1)[:-1]
    bd = np.r_[np.c_[s, 0*s], np.c_[1 + 0*s, s], np.c_[1 - s, 1 + 0*s], np.c_[0*s, 1 - s]]
    p = np.r_[bd, 0.02 + 0.96*rng.random((n_int, 2))]
    t = Delaunay(p).simplices
    return p, t

def ccw(p, t):
    t = t.copy(); A, B, C = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    det = (B[:, 0]-A[:, 0])*(C[:, 1]-A[:, 1]) - (B[:, 1]-A[:, 1])*(C[:, 0]-A[:, 0])
    t[det < 0] = t[det < 0][:, [0, 2, 1]]
    return t

def mesh_data(p, t, lam):
    t = ccw(p, t)
    pivot, group = pair_triangle_edges(t)
    # edge numbering of pair_triangle_edges: lexicographically sorted endpoint pairs
    edges = np.unique(np.sort(t[:, [[1, 2], [2, 0], [0, 1]]], axis=2).reshape(-1, 2), axis=0)
    eid = {tuple(e): k for k, e in enumerate(edges)}
    nt = len(t); lam = np.broadcast_to(lam, (nt,)).astype(float)
    D = []
    for k in range(nt):
        a = pivot[k]; A, B, C = t[k, a], t[k, (a+1) % 3], t[k, (a+2) % 3]   # CCW, apex A
        g_single = group[eid[tuple(sorted((B, C)))]]
        g_ab, g_ca = group[eid[tuple(sorted((A, B)))]], group[eid[tuple(sorted((C, A)))]]
        assert g_ab == g_ca, "paired edges in different groups"
        D.append(dict(P=(p[A], p[B], p[C]), g_own=g_ab, g_single=g_single, lam=lam[k]))
    return t, D, group.max() + 1

SYMQ = [(lambda x, y: (1 + 0*x, 0*x, 0*x)), (lambda x, y: (0*x, 1 + 0*x, 0*x)), (lambda x, y: (0*x, 0*x, 1 + 0*x)),
        (lambda x, y: (x, 0*x, 0*x)), (lambda x, y: (0*x, x, 0*x)), (lambda x, y: (0*x, 0*x, x)),
        (lambda x, y: (y, 0*x, 0*x)), (lambda x, y: (0*x, y, 0*x)), (lambda x, y: (0*x, 0*x, y))]   # (q11, q12, q22)

def lin_coeffs(f, m0):
    """coefficients of the linear function f in the local monomials 1, x, y (origin at m0)."""
    c0 = f(np.array(m0[0]), np.array(m0[1]))
    cx = f(np.array(m0[0] + 1.0), np.array(m0[1])) - c0; cy = f(np.array(m0[0]), np.array(m0[1] + 1.0)) - c0
    return float(c0), float(cx), float(cy)

def split_L(D, ng, merge=None):
    """L_C(q;1) for the 9 symmetric linear q, computed from the dual basis (definition),
    and the prediction from the flow-balance formula.  merge: group -> cluster map."""
    cl = (lambda g: g) if merge is None else (lambda g: merge[g])
    nc = (ng if merge is None else merge.max() + 1)
    Ldef = np.zeros((nc, 9)); Lpred = np.zeros((nc, 9)); priv = []
    for d in D:
        L = local_float(np.array(d['P'], float), d['lam']); Psi, I, F = L['Psi'], L['I'], L['F']
        own, sing = cl(d['g_own']), cl(d['g_single'])
        A, B, C = np.array(d['P'], float); msx, msy = (B + C) / 2
        n = L['n']; s2, c2 = 2*n[0]*n[1], n[0]**2 - n[1]**2; cT = (1 - d['lam'])*L['area']/3
        pr = []
        for iq, q in enumerate(SYMQ):
            f11 = lambda x, y, q=q: q(x, y)[0]; f12 = lambda x, y, q=q: q(x, y)[1]; f22 = lambda x, y, q=q: q(x, y)[2]
            c11, c12, c22 = lin_coeffs(f11, L['m0']), lin_coeffs(f12, L['m0']), lin_coeffs(f22, L['m0'])
            r1 = np.array([*c11, *c12, 0, 0]); r2 = np.array([*c12, *c22, 0, 0])
            y1, y2 = F @ r1, F @ r2
            contrib = y1*(I[1] @ Psi) - y2*(I[0] @ Psi)                   # per dual variable
            Ldef[own, iq] += contrib[:4].sum() + contrib[6:].sum()
            Ldef[sing, iq] += contrib[4:6].sum()
            aa = 0.5*(f11(msx, msy) - f22(msx, msy)); bb = f12(msx, msy)
            sT = cT*(aa*s2 - bb*c2)
            Lpred[sing, iq] += sT; Lpred[own, iq] -= sT
            pr.append(contrib[6:].sum())
        priv.append(pr)
    return Ldef, Lpred, np.array(priv)

def run_mesh():
    print("Part B: split of int as(q) dx over the clusters (groups), symmetric linear q, p = 1")
    cases = [('right grid 8', square_mesh(8), 0.5), ('jitter grid 8', square_mesh(8, 0.25), 0.5),
             ('alt grid 8', square_mesh(8, diag='alt'), 0.3), ('Delaunay 60', delaunay_mesh(60), 0.5)]
    for name, (p, t), lam in cases:
        t, D, ng = mesh_data(p, t, lam)
        bm = np.unique(boundary_merge(D, ng), return_inverse=True)[1]
        Ldef, Lpred, priv = split_L(D, ng, merge=bm)
        h2 = 1.0 / len(t)
        print(f"  {name:14s} nt={len(t):4d} clusters={bm.max()+1:4d}:  max|L_def - L_pred| = {np.abs(Ldef - Lpred).max():.1e}"
              f"   sum over groups {np.abs(Ldef.sum(axis=0)).max():.1e}"
              f"   max|L_g(q;1)|/|T| = {np.abs(Ldef).max()/h2:.3f}   groups violating C1: {(np.abs(Ldef).max(axis=1) > 1e-12).sum()}"
              f"   max|private part|/|T| = {np.abs(priv).max()/h2:.2e}")

# ============================================================================
# Part C: can (C1) be satisfied by choosing lambda_T (i.e. c_T), per group or per cluster?
# ============================================================================
def balance_matrix(D, cluster_of, nc):
    """rows: 6 per cluster (Re/Im of sum z_T (1, x_s, y_s)); columns: c_T / |T|."""
    nt = len(D); Arows = np.zeros((6*nc, nt))
    for k, d in enumerate(D):
        A, B, C = [np.array(v, float) for v in d['P']]
        e = C - B; n = np.array([e[1], -e[0]]) / np.hypot(*e); z = complex(n[0], n[1])**2
        area = 0.5*abs((B[0]-A[0])*(C[1]-A[1]) - (B[1]-A[1])*(C[0]-A[0])); ms = (B + C)/2
        vec = z*np.array([1, ms[0], ms[1]])*area
        cin, cout = cluster_of(d['g_single']), cluster_of(d['g_own'])
        if cin == cout:
            continue
        for c, sgn in ((cin, 1), (cout, -1)):
            Arows[6*c:6*c+3, k] += sgn*vec.real; Arows[6*c+3:6*c+6, k] += sgn*vec.imag
    return Arows

def lp_feasible(Aeq):
    """max t s.t. Aeq w = 0, t <= w_k <= 1/3 - t  (w_k = c_T/|T| = (1 - lambda_T)/3)."""
    from scipy.optimize import linprog
    nt = Aeq.shape[1]
    keep = np.abs(Aeq).max(axis=1) > 1e-14
    A = Aeq[keep]; A = A / np.abs(A).max(axis=1, keepdims=True)
    # variables (w, t): minimize -t
    Aub = np.zeros((2*nt, nt + 1)); bub = np.zeros(2*nt)
    Aub[:nt, :nt] = -np.eye(nt); Aub[:nt, nt] = 1                          # t - w <= 0
    Aub[nt:, :nt] = np.eye(nt); Aub[nt:, nt] = 1; bub[nt:] = 1/3           # w + t <= 1/3
    res = linprog(np.r_[np.zeros(nt), -1], A_ub=Aub, b_ub=bub,
                  A_eq=np.c_[A, np.zeros(len(A))], b_eq=np.zeros(len(A)),
                  bounds=[(None, None)]*nt + [(None, 1/6)], method='highs')
    rank = np.linalg.matrix_rank(A, tol=1e-10) if len(A) else 0
    return (res.x[-1] if res.success else np.nan), rank, nt, len(A)

def aggregate(D, ng, size, seed=0):
    """greedy clusters of up to `size` groups, connected through triangles (arcs)."""
    adj = [set() for _ in range(ng)]
    for d in D:
        if d['g_own'] != d['g_single']:
            adj[d['g_own']].add(d['g_single']); adj[d['g_single']].add(d['g_own'])
    cl = np.full(ng, -1); c = 0
    for g in range(ng):
        if cl[g] >= 0:
            continue
        members = [g]; cl[g] = c; front = [g]
        while front and len(members) < size:
            nxt = []
            for h in front:
                for j in sorted(adj[h]):
                    if cl[j] < 0 and len(members) < size:
                        cl[j] = c; members.append(j); nxt.append(j)
            front = nxt
        c += 1
    return cl

def boundary_merge(D, ng):
    """boundary single edges form singleton groups without owner: join them to the owner's group."""
    owners = {d['g_own'] for d in D}
    merge = np.arange(ng)
    for d in D:
        if d['g_single'] not in owners:
            merge[d['g_single']] = d['g_own']
    return merge

def run_lp():
    print("Part C: max t with (C1) for all clusters and t <= (1 - lambda_T)/3 <= 1/3 - t  (t > 0: feasible)")
    cases = [('right grid 8', square_mesh(8)), ('right grid 16', square_mesh(16)), ('alt grid 8', square_mesh(8, diag='alt')),
             ('jitter grid 8', square_mesh(8, 0.25)), ('jitter grid 16', square_mesh(16, 0.25)),
             ('Delaunay 60', delaunay_mesh(60)), ('Delaunay 200', delaunay_mesh(200))]
    for name, (p, t) in cases:
        t, D, ng = mesh_data(p, t, 0.5)
        bm = boundary_merge(D, ng)
        for size in (1, 2, 3, 4, 6, 8):
            if size == 1:
                cmap = bm
            else:
                base = np.unique(bm, return_inverse=True)[1]
                agg = aggregate([dict(d, g_own=base[d['g_own']], g_single=base[d['g_single']]) for d in D], base.max() + 1, size)
                cmap = agg[base]
            ncl = cmap.max() + 1
            tmax, rank, nt, neq = lp_feasible(balance_matrix(D, lambda g: cmap[g], ncl))
            sizes = np.bincount(np.unique(bm, return_inverse=True)[1]) if size == 1 else None
            print(f"  {name:15s} groups/cluster <= {size}: clusters {ncl:4d}, equations {neq:5d} (rank {rank:5d}), "
                  f"unknowns c_T {nt:5d}:  max t = {tmax:+.4f}" + ("" if tmax > 1e-9 else "   -> infeasible"), flush=True)

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'exact'
    {'exact': run_exact, 'mesh': run_mesh, 'lp': run_lp}[what]()
