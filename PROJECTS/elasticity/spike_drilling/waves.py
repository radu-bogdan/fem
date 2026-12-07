#!/usr/bin/env python
"""
Explicit elastodynamics with the lumped weak-symmetry schemes (2026-12-06).

Semi-discrete displacement form, rho = 1:   M_u u'' + S u = F(t),
M_u = P1d mass (3x3 blocks per element and component, inverted locally), S = reduced stiffness
after eliminating the stress (lumped, block by block) and the rotation:
  'G-full d=..' : P1+ rotation with the grouped penalty; rotation eliminated group by group,
                  S u = K_uu u - K_ug (K_gg + S_g)^{-1} K_gu u  with a block-diagonal inverse;
  'C'           : Method C (continuous P1 rotation); K_gg is a global vertex-sized SPD matrix,
                  solved in every application of S (sparse LU once, or Jacobi-CG).
Leapfrog: u^{n+1} = 2u^n - u^{n-1} + dt^2 M_u^{-1} (F^n - S u^n).

Experiments
  cfl    : lambda_max(M_u^{-1} S), dt_max = 2/sqrt(lambda_max), dt_max/h
  energy : F = 0, discrete energy 1/2 v^T M_u v + 1/2 u^{n+1}T S u^n over many steps
  rates  : u(x,t) = cos(2 pi t) U(x) with spike.py's trig / poly fields, T = 1, dt = 0.5 dt_max;
           L2 errors of sigma, u, gamma at T (sigma, gamma recovered locally / by the solve);
           u(0) = Ritz (elliptic) projection [default] or L2 projection ('l2'): the L2 start puts an
           O(h) error into the discrete energy, which the scheme conserves, so sigma is then O(h)
  cost   : time per application of S (assembled / factored / CG), nonzeros, K_gg conditioning

Run:  ../.venv/bin/python waves.py   (NOT the BDM1 venv: numpy 1.26 on Python 3.14 corrupts locals >= 32768 entries) cfl|energy|rates|cost [Ns] [names] [ritz|l2]
"""
import sys, time, resource
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import spike as S
import group_penalty as G

OMEGA, TEND = 2*np.pi, 1.0

def scheme(MESH, name, cg=False):
    if name == 'C':
        v = dict(rot='P1c', asq='2l', R=None, d=0.0, pin=False)
        sy = S.build(MESH, v); rot = 'P1c'
    else:
        v, sy = G.build(MESH, name); rot = 'P1+'
    K = sy['K'].tocsc(); nu = sy['nu']
    Kuu = K[:nu, :nu].tocsr(); Kug = K[:nu, nu:].tocsr(); Kgu = K[nu:, :nu].tocsr(); Kgg = K[nu:, nu:].tocsc()
    info = dict(nu=nu, ng=Kgg.shape[0], nnz_uu=Kuu.nnz, nnz_ug=Kug.nnz)
    if name == 'C':
        if cg:
            dinv = 1.0 / Kgg.diagonal(); Pre = spla.LinearOperator(Kgg.shape, matvec=lambda r: dinv*r)
            state = dict(x0=np.zeros(Kgg.shape[0]), its=[])
            def gsolve(r):
                cnt = [0]
                g, _ = spla.cg(Kgg, r, x0=state['x0'], rtol=1e-10, M=Pre, callback=lambda xk: cnt.__setitem__(0, cnt[0]+1))
                state['x0'] = g; state['its'].append(cnt[0]); return g
            info['cg_state'] = state
        else:
            lu = spla.splu(Kgg); gsolve = lu.solve
            info['nnz_LU'] = lu.L.nnz + lu.U.nnz
    else:
        Ginv, _ = S.block_inverse(Kgg); gsolve = lambda r: Ginv @ r
        info['nnz_Ginv'] = Ginv.nnz
    apply_fact = lambda u: Kuu @ u - Kug @ gsolve(Kgu @ u)
    def recover(u):
        g = -gsolve(Kgu @ u); x = np.r_[u, g]
        return x, -(sy['Minv'] @ (sy['B'] @ x))
    Mu = S.mass_uv(MESH, rot)[:nu, :nu].tocsc()
    Muinv, _ = S.block_inverse(Mu)
    return dict(sy=sy, rot=rot, Kuu=Kuu, Kug=Kug, Kgu=Kgu, Kgg=Kgg, apply=apply_fact, recover=recover,
                Mu=Mu, Muinv=Muinv.tocsr(), info=info)

def lam_max(sc):
    n = sc['Mu'].shape[0]
    A = spla.LinearOperator((n, n), matvec=sc['apply'], dtype=float)
    Mi = spla.LinearOperator((n, n), matvec=lambda r: sc['Muinv'] @ r, dtype=float)
    return spla.eigsh(A, k=1, M=sc['Mu'], Minv=Mi, which='LA', tol=1e-8, return_eigenvectors=False)[0]

def h_of(N):
    return 1.0 / N

def load(MESH, f1, f2):
    Pd = S.scalar_eval(MESH, 'P1d', 5); D = S.pde.int.assemble(MESH, order=5)
    x, y = S.qp_coords(MESH, 5)
    return np.r_[Pd @ (D @ S.ev(f1, x, y)), Pd @ (D @ S.ev(f2, x, y))]

def run_cfl(Ns, names, jit=0.25):
    print(f"\n=== CFL (jitter {jit}): dt_max = 2/sqrt(lambda_max(M_u^-1 S)) ===")
    for N in Ns:
        MESH = S.square_mesh(N, jitter=jit)
        for name in names:
            sc = scheme(MESH, name); lm = lam_max(sc); dt = 2/np.sqrt(lm)
            print(f"  N={N:3d} {name:14s} lambda_max = {lm:10.4e}  dt_max = {dt:.4e}  dt_max/h = {dt/h_of(N):.4f}", flush=True)

def run_energy(N, names, nsteps=4000, frac=0.95, jit=0.25):
    print(f"\n=== ENERGY (N={N}, jitter {jit}, F = 0, {nsteps} steps at {frac} dt_max) ===")
    MESH = S.square_mesh(N, jitter=jit); sol = S.make_solution(*S.SOLUTIONS['trig'])
    for name in names:
        sc = scheme(MESH, name); dt = frac*2/np.sqrt(lam_max(sc))
        Sop, Mu, Mi = sc['apply'], sc['Mu'], sc['Muinv']
        u0 = Mi @ load(MESH, sol['u1'], sol['u2']); um = u0.copy()
        u = u0 - 0.5*dt**2*(Mi @ Sop(u0))
        Su_prev = Sop(um); E = []
        for n in range(nsteps):
            Su = Sop(u)
            up = 2*u - um - dt**2*(Mi @ Su)
            vh = (up - u)/dt
            E.append(0.5*vh @ (Mu @ vh) + 0.5*up @ Su)   # 1/2 v^T M v + 1/2 u^{n+1}T S u^n
            um, u = u, up
        E = np.array(E)
        print(f"  {name:14s} dt = {dt:.3e}  E0 = {E[0]:.6e}  max |E - E0|/E0 = {np.abs(E-E[0]).max()/E[0]:.2e}"
              f"  (max |u| at end {np.abs(u).max():.2e})", flush=True)

def run_rates(Ns, names, sols=('trig', 'poly'), jit=0.25, frac=0.5, init='ritz'):
    for sname in sols:
        sol = S.make_solution(*S.SOLUTIONS[sname])
        print(f"\n=== RATES u = cos(2 pi t) U, U = {sname}, jitter {jit}, T = {TEND}, dt = {frac} dt_max, u(0) = {init} projection ===")
        E = {n: [] for n in names}
        for N in Ns:
            MESH = S.square_mesh(N, jitter=jit)
            Fs = S.rhs(MESH, sol); LU = load(MESH, sol['u1'], sol['u2'])
            for name in names:
                sc = scheme(MESH, name); Sop, Mi = sc['apply'], sc['Muinv']
                dtm = 2/np.sqrt(lam_max(sc)); nst = int(np.ceil(TEND/(frac*dtm))); dt = TEND/nst
                F = lambda t: np.cos(OMEGA*t)*(Fs - OMEGA**2*LU)
                if init == 'ritz':      # elliptic projection: S u0 = Fs (static solve with the full (u, gamma) matrix)
                    nu, ng = sc['info']['nu'], sc['info']['ng']
                    u0 = spla.spsolve(sc['sy']['K'].tocsc(), np.r_[Fs, np.zeros(ng)])[:nu]
                else:                   # L2 projection
                    u0 = Mi @ LU
                um = u0
                u = u0 + 0.5*dt**2*(Mi @ (F(0.0) - Sop(u0)))
                t0 = time.time()
                for n in range(1, nst):
                    up = 2*u - um + dt**2*(Mi @ (F(n*dt) - Sop(u)))
                    um, u = u, up
                x, sig = sc['recover'](u)
                e = S.errors(MESH, dict(rot=sc['rot']), sol, x, sig, sc['info']['nu'])
                E[name].append(e[:3])
                print(f"  N={N:3d} {name:14s} steps {nst:5d}  err sigma {e[0]:.3e}  u {e[1]:.3e}  gamma {e[2]:.3e}"
                      f"  [{time.time()-t0:.1f}s]", flush=True)
        for name in names:
            e = np.array(E[name]); r = np.log2(e[:-1]/e[1:])
            print(f"  {name:14s} rates " + "  ".join(f"[{a:4.2f} {b:4.2f} {c:4.2f}]" for a, b, c in r))

def tmin(f, reps=30):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return np.median(ts)

def run_cost(Ns, names, jit=0.25):
    print(f"\n=== COST per application of S (median of 30, single process), jitter {jit} ===")
    for N in Ns:
        MESH = S.square_mesh(N, jitter=jit)
        u = np.random.default_rng(0).standard_normal(6*MESH.nt)
        for name in names:
            sc = scheme(MESH, name); inf = sc['info']
            t_f = tmin(lambda: sc['apply'](u)); t_m = tmin(lambda: sc['Muinv'] @ u)
            extra = ''
            if name == 'C':
                Kgg = sc['Kgg']
                ev = spla.eigsh(Kgg, k=1, which='LA', return_eigenvectors=False)[0]
                ev0 = spla.eigsh(Kgg, k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
                D = sp.diags(1/np.sqrt(Kgg.diagonal())); Kd = (D @ Kgg @ D).tocsc()
                evd = spla.eigsh(Kd, k=1, which='LA', return_eigenvectors=False)[0]
                evd0 = spla.eigsh(Kd, k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
                cgsc = scheme(MESH, 'C', cg=True)
                for _ in range(5): cgsc['apply'](u + 0.01*np.random.default_rng(_).standard_normal(len(u)))
                t_cg = tmin(lambda: cgsc['apply'](u))
                its = cgsc['info']['cg_state']['its']
                extra = (f"  | K_gg: n {Kgg.shape[0]}, cond {ev/ev0:.1f}, Jacobi-scaled cond {evd/evd0:.1f};"
                         f" LU nnz {inf['nnz_LU']};  with Jacobi-CG (tol 1e-10, cold/warm start its {its[0]}/{its[-1]}): {t_cg*1e3:.2f} ms")
            else:
                Su, nc, mx = G.reduce_u(sc['sy'])
                t_a = tmin(lambda: Su @ u)
                extra = f"  | assembled S_u: nnz {Su.nnz}, {t_a*1e3:.2f} ms; rotation blocks {nc}, largest {mx}"
            print(f"  N={N:3d} {name:14s} factored S: {t_f*1e3:6.2f} ms  (K_uu nnz {inf['nnz_uu']}, K_ug nnz {inf['nnz_ug']})"
                  f"  M_u^-1: {t_m*1e3:.2f} ms" + extra, flush=True)
    print(f"  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GiB")

if __name__ == '__main__':
    t0 = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else 'cfl'
    Ns = tuple(int(a) for a in sys.argv[2].split(',')) if len(sys.argv) > 2 else (8, 16, 32)
    names = sys.argv[3].split(';') if len(sys.argv) > 3 else ['C', 'G-full d=0.1', 'G-full d=1', 'G-full d=10']
    if what == 'cfl':
        run_cfl(Ns, names)
    elif what == 'energy':
        run_energy(Ns[0], names)
    elif what == 'rates':
        run_rates(Ns, names, init=sys.argv[4] if len(sys.argv) > 4 else 'ritz')
    elif what == 'cost':
        run_cost(Ns, names)
    print(f"\n[{time.time()-t0:.1f}s]")
