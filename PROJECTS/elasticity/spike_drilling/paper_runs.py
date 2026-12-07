#!/usr/bin/env python
"""
Data for the tables of the elastic-wave paper (P1+ rotation with grouped penalty), 2026-12-06.

  static : L2 errors / rates of sigma, u, gamma (static problem), Method C and P1+ (delta = 0.1, 1, 10)
  waves  : same at T = 1 for u(x,t) = cos(2 pi t) U(x), leapfrog, dt = 0.5 dt_max, Ritz initial data
           (and L2 initial data for P1+ delta = 1)
  cfl    : lambda_max(M_u^-1 S) for C and P1+ (delta = 0.1, 1, 10) and the bound lambda_max(M_u^-1 K_uu)
  cost   : time per leapfrog step (median over 200 steps, one process), nonzeros per row,
           Jacobi-CG iterations of Method C inside the time loop
Meshes: 'jit' (uniform grid, interior vertices perturbed by 25 % of h), 'gmsh' (Frontal-Delaunay,
target edge length 1/N).  mu = lambda = 1, rho = 1, u = 0 on the boundary.

Run:  ../.venv/bin/python paper_runs.py static|waves|cfl|cost [kinds] [Ns]
"""
import sys, time, resource
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import spike as S
import group_penalty as G
import waves as W
import meshes

NAMES = {'C': 'C   (P1c, ref)', 'P1+ d=0.1': 'G-full d=0.1', 'P1+ d=1': 'G-full d=1', 'P1+ d=10': 'G-full d=10'}

def rates(E):
    e = np.array(E); return np.log2(e[:-1]/e[1:])

def drop(A, tol=1e-14):
    A = A.tocsr().copy(); A.data[np.abs(A.data) < tol*np.abs(A.data).max()] = 0; A.eliminate_zeros(); return A

def hmax(MESH):
    return meshes.quality(MESH)[0]

def run_static(kinds, Ns, sols=('trig', 'poly')):
    for kind in kinds:
        for sname in sols:
            sol = S.make_solution(*S.SOLUTIONS[sname])
            print(f"\n=== STATIC {kind} {sname}: errors sigma u gamma (rates) ===")
            E = {k: [] for k in NAMES}; H = []
            for N in Ns:
                MESH = meshes.mesh(kind, N); H.append(hmax(MESH))
                for k, name in NAMES.items():
                    v, sy = G.build(MESH, name)
                    x, sig = S.solve(MESH, v, sy, sol)
                    E[k].append(S.errors(MESH, v, sol, x, sig, sy['nu'])[:3])
                print(f"  N={N:3d} nt={MESH.nt:6d} h={H[-1]:.4f}  " + "  ".join(
                    f"{k}: {E[k][-1][0]:.3e} {E[k][-1][1]:.3e} {E[k][-1][2]:.3e}" for k in NAMES), flush=True)
            for k in NAMES:
                r = rates(E[k])
                print(f"  {k:10s} rates " + "  ".join(f"[{a:4.2f} {b:4.2f} {c:4.2f}]" for a, b, c in r))

def leapfrog(MESH, sc, sol, init, frac=0.5, T=1.0):
    Fs = S.rhs(MESH, sol); LU = W.load(MESH, sol['u1'], sol['u2'])
    Sop, Mi = sc['apply'], sc['Muinv']
    dtm = 2/np.sqrt(W.lam_max(sc)); nst = int(np.ceil(T/(frac*dtm))); dt = T/nst
    F = lambda t: np.cos(W.OMEGA*t)*(Fs - W.OMEGA**2*LU)
    nu, ng = sc['info']['nu'], sc['info']['ng']
    if init == 'ritz':
        u0 = spla.spsolve(sc['sy']['K'].tocsc(), np.r_[Fs, np.zeros(ng)])[:nu]
    else:
        u0 = Mi @ LU
    um = u0
    u = u0 + 0.5*dt**2*(Mi @ (F(0.0) - Sop(u0)))
    for n in range(1, nst):
        up = 2*u - um + dt**2*(Mi @ (F(n*dt) - Sop(u)))
        um, u = u, up
    x, sig = sc['recover'](u)
    return S.errors(MESH, dict(rot=sc['rot']), sol, x, sig, nu)[:3], nst

def wave_name(k):
    return 'C' if k == 'C' else NAMES[k]

def run_waves(kinds, Ns, sols=('trig',)):
    cases = [('C', 'ritz'), ('P1+ d=1', 'ritz'), ('P1+ d=0.1', 'ritz'), ('P1+ d=10', 'ritz'), ('P1+ d=1', 'l2')]
    for kind in kinds:
        for sname in sols:
            sol = S.make_solution(*S.SOLUTIONS[sname])
            print(f"\n=== WAVES {kind} {sname}: T = 1, dt = 0.5 dt_max; errors sigma u gamma at T (rates) ===")
            E = {c: [] for c in cases}
            for N in Ns:
                MESH = meshes.mesh(kind, N); out = []
                for c in cases:
                    sc = W.scheme(MESH, wave_name(c[0]))
                    e, nst = leapfrog(MESH, sc, sol, c[1]); E[c].append(e)
                    out.append(f"{c[0]}/{c[1]}: {e[0]:.3e} {e[1]:.3e} {e[2]:.3e}")
                print(f"  N={N:3d} nt={MESH.nt:6d} steps={nst:5d}  " + "  ".join(out), flush=True)
            for c in cases:
                r = rates(E[c])
                print(f"  {c[0]+'/'+c[1]:16s} rates " + "  ".join(f"[{a:4.2f} {b:4.2f} {c_:4.2f}]" for a, b, c_ in r))

def run_cfl(kinds, Ns):
    for kind in kinds:
        print(f"\n=== CFL {kind}: dt_max = 2/sqrt(lambda_max(M_u^-1 S)); bound from K_uu; dt_max/h_min ===")
        for N in Ns:
            MESH = meshes.mesh(kind, N); hmx, hmn, _, _ = meshes.quality(MESH)
            out = []
            for k in NAMES:
                sc = W.scheme(MESH, wave_name(k)); lm = W.lam_max(sc)
                out.append(f"{k}: {2/np.sqrt(lm)/hmn:.5f}")
            Kuu = sc['Kuu']; Mu = sc['Mu']
            lk = spla.eigsh(Kuu, k=1, M=Mu, Minv=spla.LinearOperator(Mu.shape, matvec=lambda r: sc['Muinv'] @ r),
                            which='LA', tol=1e-8, return_eigenvectors=False)[0]
            out.append(f"K_uu bound: {2/np.sqrt(lk)/hmn:.5f}")
            print(f"  N={N:3d} nt={MESH.nt:6d} h_min={hmn:.4f}  dt_max/h_min  " + "  ".join(out), flush=True)

def run_cost(kinds, Ns, nsteps=200):
    print(f"\n=== COST per leapfrog step (median of {nsteps} steps), single process ===")
    for kind in kinds:
        for N in Ns:
            MESH = meshes.mesh(kind, N); sol = S.make_solution(*S.SOLUTIONS['trig'])
            Fs = S.rhs(MESH, sol)
            out = []
            for variant in ('P1+ d=1', 'C-LU', 'C-CG'):
                if variant == 'P1+ d=1':
                    sc = W.scheme(MESH, NAMES['P1+ d=1']); Su, nc, mx = G.reduce_u(sc['sy'])
                    Sop = lambda u: Su @ u; extra = f"S_u nnz/row {Su.nnz/Su.shape[0]:.1f}, rotation blocks <= {mx}"
                else:
                    sc = W.scheme(MESH, 'C', cg=(variant == 'C-CG')); Sop = sc['apply']
                    K = drop(sc['sy']['K']); Kgg = drop(sc['Kgg'])
                    extra = f"(u,gamma) nnz/row {K.nnz/K.shape[0]:.1f}, K_gg nnz/row {Kgg.nnz/Kgg.shape[0]:.1f}"
                Mi = sc['Muinv']; dt = 0.5*2/np.sqrt(W.lam_max(sc))
                u = spla.spsolve(sc['sy']['K'].tocsc(), np.r_[Fs, np.zeros(sc['info']['ng'])])[:sc['info']['nu']]
                um = u.copy(); ts = []
                if variant == 'C-CG':
                    sc['info']['cg_state']['its'].clear()
                for n in range(nsteps):
                    t0 = time.perf_counter()
                    up = 2*u - um - dt**2*(Mi @ Sop(u))
                    um, u = u, up
                    ts.append(time.perf_counter() - t0)
                if variant == 'C-CG':
                    its = np.array(sc['info']['cg_state']['its'][2:])
                    extra += f", CG its median {np.median(its):.0f} (max {its.max()})"
                out.append(f"{variant}: {np.median(ts)*1e3:7.2f} ms  [{extra}]")
            print(f"  {kind} N={N:3d} nt={MESH.nt:6d} nu={6*MESH.nt}\n      " + "\n      ".join(out), flush=True)
    print(f"  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GiB")

def run_cost2(kinds, Ns, nsteps=200):
    """time per step and nonzeros applied per step and per displacement unknown for
    P1+ assembled S_u, P1+ factored (K_uu, K_gu, block inverse of K_gg + P), C with LU, C with CG"""
    print(f"\n=== COST per leapfrog step (median of {nsteps} steps), single process; "
          f"work = nonzeros applied per step / number of displacement unknowns ===")
    for kind in kinds:
        for N in Ns:
            MESH = meshes.mesh(kind, N); sol = S.make_solution(*S.SOLUTIONS['trig'])
            Fs = S.rhs(MESH, sol)
            out = []
            for variant in ('P1+ assembled', 'P1+ factored', 'C-LU', 'C-CG'):
                if variant.startswith('P1+'):
                    sc = W.scheme(MESH, NAMES['P1+ d=1'])
                else:
                    sc = W.scheme(MESH, 'C', cg=(variant == 'C-CG'))
                nu = sc['info']['nu']
                base = sc['Kuu'].nnz + sc['Kug'].nnz + sc['Kgu'].nnz
                if variant == 'P1+ assembled':
                    Su, nc, mx = G.reduce_u(sc['sy']); Sop = lambda u: Su @ u
                    work = Su.nnz/nu; extra = f"rotation blocks <= {mx}"
                elif variant == 'P1+ factored':
                    Sop = sc['apply']; work = (base + sc['info']['nnz_Ginv'])/nu; extra = ''
                elif variant == 'C-LU':
                    Sop = sc['apply']; work = (base + sc['info']['nnz_LU'])/nu; extra = ''
                else:
                    Sop = sc['apply']; extra = ''
                Mi = sc['Muinv']; dt = 0.5*2/np.sqrt(W.lam_max(sc))
                u = spla.spsolve(sc['sy']['K'].tocsc(), np.r_[Fs, np.zeros(sc['info']['ng'])])[:nu]
                um = u.copy(); ts = []
                if variant == 'C-CG':
                    sc['info']['cg_state']['its'].clear()
                for n in range(nsteps):
                    t0 = time.perf_counter()
                    up = 2*u - um - dt**2*(Mi @ Sop(u))
                    um, u = u, up
                    ts.append(time.perf_counter() - t0)
                if variant == 'C-CG':
                    its = np.array(sc['info']['cg_state']['its'][2:]); m = np.median(its)
                    work = (base + m*(sc['Kgg'].nnz + 4*sc['Kgg'].shape[0]))/nu   # matvec + vector ops per iteration
                    extra = f"CG its median {m:.0f} (max {its.max()})"
                out.append(f"{variant:14s}: {np.median(ts)*1e3:7.2f} ms  work {work:6.1f}  {extra}")
            print(f"  {kind} N={N:3d} nt={MESH.nt:6d} nu={6*MESH.nt}\n      " + "\n      ".join(out), flush=True)
    print(f"  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.2f} GiB")

if __name__ == '__main__':
    t0 = time.time()
    what = sys.argv[1]
    kinds = sys.argv[2].split(',') if len(sys.argv) > 2 else ['jit', 'gmsh']
    Ns = tuple(int(a) for a in sys.argv[3].split(',')) if len(sys.argv) > 3 else (8, 16, 32, 64)
    {'static': run_static, 'waves': run_waves, 'cfl': run_cfl, 'cost': run_cost, 'cost2': run_cost2}[what](kinds, Ns)
    print(f"\n[{time.time()-t0:.1f}s]")
