"""Where does the gamma error of the penalized P1+ scheme come from?"""
import sys
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import spike as S

def run(names, Ns, sname='poly', jit=0.0):
    sol = S.make_solution(*S.SOLUTIONS[sname])
    print(f"\n=== gamma diagnostics, solution={sname}, jitter={jit} ===")
    for n in names:
        rows = []
        for N in Ns:
            MESH = S.square_mesh(N, jitter=jit); nt, nP = MESH.nt, MESH.np
            v = S.VARIANTS[n]; B = S.build(MESH, v)
            x, sig = S.solve(MESH, v, B, sol); nu = B['nu']; g = x[nu:]
            area, _, _ = S.tri_geom(MESH); mp = MESH.mp[:nt]; p = MESH.p; t = MESH.t[:, :3]
            gv_ex = S.ev(sol['g'], p[:, 0], p[:, 1]); gm_ex = S.ev(sol['g'], mp[:, 0], mp[:, 1])
            # vertex nodal error (weighted by patch area / 3)
            wv = np.bincount(t.ravel(), weights=np.repeat(area/3, 3), minlength=nP)
            e_v = np.sqrt(wv @ (g[:nP] - gv_ex)**2)
            # L2 projection of u, superclose distance
            Pd = S.scalar_eval(MESH, 'P1d', 5); D = S.pde.int.assemble(MESH, order=5)
            xq, yq = S.qp_coords(MESH, 5); Mu = (Pd@D@Pd.T).tocsc()
            Pu = np.r_[spla.spsolve(Mu, Pd@(D@S.ev(sol['u1'], xq, yq))),
                       spla.spsolve(Mu, Pd@(D@S.ev(sol['u2'], xq, yq)))]
            du = x[:nu] - Pu; e_sc = np.sqrt(du @ (sp.block_diag([Mu, Mu]) @ du))
            if v['rot'] == 'P1+':
                e_m = np.sqrt(area @ (g[nP:]/27 - gm_ex)**2)
                R = S.R_patch(MESH, kind=v.get('patch', 'vertex'))
                e_R = np.sqrt(area @ (R@x[:nu] - gm_ex)**2)
                e_RP = np.sqrt(area @ (R@Pu - gm_ex)**2)
            else:
                e_m = np.sqrt(area @ (W := (g[t].mean(axis=1)) - gm_ex)**2)
                R = S.R_patch(MESH, kind='edge')
                e_R = np.sqrt(area @ (R@x[:nu] - gm_ex)**2); e_RP = np.sqrt(area @ (R@Pu - gm_ex)**2)
            rows.append((e_v, e_m, e_R, e_RP, e_sc))
        r = np.array(rows); rt = np.log2(r[:-1]/r[1:])
        print(f"  {n}")
        lab = ['gamma(v) err', 'gamma(m) err', '|R u_h - g(m)|', '|R Pi u - g(m)|', '|Pi u - u_h|']
        for j, l in enumerate(lab):
            print(f"     {l:17s} " + " ".join(f"{a:.2e}" for a in r[:, j]) + "   rates " + " ".join(f"{a:5.2f}" for a in rt[:, j]))
        sys.stdout.flush()

if __name__ == '__main__':
    Ns = tuple(int(a) for a in sys.argv[1].split(',')) if len(sys.argv) > 1 else (8, 16, 32)
    run(['C   (P1c, ref)', 'B+patch d=1', 'B+edge  d=1'], Ns)
