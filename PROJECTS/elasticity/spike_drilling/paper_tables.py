#!/usr/bin/env python
"""
LaTeX rows for the tables of the elastic-wave paper, read from the outputs of paper_runs.py
(_paper_static.txt, _paper_waves.txt, _paper_cfl.txt).  Orders of convergence are computed with
respect to h ~ (number of triangles)^(-1/2).

Run:  ../.venv/bin/python paper_tables.py
"""
import re
import numpy as np

NUM = r'([0-9.]+e[+-][0-9]+)'
ENTRY = re.compile(r'((?:C|P1\+ d=[0-9.]+)(?:/\w+)?): ' + NUM + ' ' + NUM + ' ' + NUM)

def blocks(fname):
    """{(kind, header): [(nt, {name: (es, eu, eg)})]}"""
    out, key = {}, None
    for line in open(fname):
        m = re.match(r'=== (\w+) (\w+) (\w+)', line)
        if m:
            key = (m.group(2), m.group(3)); out[key] = []; continue
        m = re.match(r'\s+N=\s*(\d+) nt=\s*(\d+)', line)
        if m and key is not None:
            out[key].append((int(m.group(2)), {e[0]: tuple(float(x) for x in e[1:]) for e in ENTRY.findall(line)}))
    return out

def tex(x):
    m, e = f"{x:.2e}".split('e')
    return f"${m} \\cdot 10^{{{int(e)}}}$"

def eoc(nt, e):
    nt, e = np.array(nt, float), np.array(e)
    return np.log(e[:-1]/e[1:]) / (0.5*np.log(nt[1:]/nt[:-1]))

def rows(data, name, label):
    nt = [r[0] for r in data]
    E = np.array([r[1][name] for r in data])
    R = [eoc(nt, E[:, j]) for j in range(3)]
    lines = []
    for i, n in enumerate(nt):
        cells = [label if i == 0 else '', f"${n}$"]
        for j in range(3):
            cells += [tex(E[i, j]), f"${R[j][i-1]:.2f}$" if i > 0 else '---']
        lines.append(' & '.join(cells) + r' \\')
    return lines

if __name__ == '__main__':
    W = blocks('_paper_waves.txt')
    for kind in ('jit', 'gmsh'):
        print(f"% waves {kind}")
        d = W[(kind, 'trig')]
        for name, label in (('C/ritz', r'$\PP_1$'), ('P1+ d=1/ritz', r'$\PP_1^+$')):
            print('\n'.join(rows(d, name, label))); print(r'\hline')
    print("% delta dependence: finest mesh, eoc of the last refinement")
    for kind in ('jit', 'gmsh'):
        d = W[(kind, 'trig')]; nt = [r[0] for r in d]
        for name in ('C/ritz', 'P1+ d=0.1/ritz', 'P1+ d=1/ritz', 'P1+ d=10/ritz', 'P1+ d=1/l2'):
            E = np.array([r[1][name] for r in d])
            cells = [kind, name]
            for j in range(3):
                cells.append(f"{tex(E[-1, j])} (${eoc(nt[-2:], E[-2:, j])[0]:.2f}$)")
            print(' & '.join(cells) + r' \\')
    S = blocks('_paper_static.txt')
    print("% static vs waves, relative difference on all meshes")
    for kind in ('jit', 'gmsh'):
        st, wv = S[(kind, 'trig')], W[(kind, 'trig')]
        for sname, wname in (('C', 'C/ritz'), ('P1+ d=1', 'P1+ d=1/ritz')):
            a = np.array([r[1][sname] for r in st]); b = np.array([r[1][wname] for r in wv])
            print(f"%  {kind} {sname}: max rel diff {np.abs(a-b).max(axis=0)/1 / np.abs(a).min(axis=0)}  "
                  f"rowwise max {np.max(np.abs(a-b)/a):.3e}")
    print("% static poly, finest mesh, eoc last refinement")
    for kind in ('jit', 'gmsh'):
        d = S[(kind, 'poly')]; nt = [r[0] for r in d]
        for name in ('C', 'P1+ d=0.1', 'P1+ d=1', 'P1+ d=10'):
            E = np.array([r[1][name] for r in d])
            print(f"%  {kind} {name}: " + '  '.join(f"{E[-1, j]:.3e} ({eoc(nt[-2:], E[-2:, j])[0]:.2f})" for j in range(3))
                  + "  all eoc " + ' '.join(f"{x:.2f}" for j in range(3) for x in eoc(nt, E[:, j])))
    print("% ratios P1+ d=1 / C on the finest mesh (waves)")
    for kind in ('jit', 'gmsh'):
        d = W[(kind, 'trig')]
        for name in ('P1+ d=0.1/ritz', 'P1+ d=1/ritz', 'P1+ d=10/ritz'):
            r = np.array(d[-1][1][name]) / np.array(d[-1][1]['C/ritz'])
            rall = np.array([np.array(x[1][name]) / np.array(x[1]['C/ritz']) for x in d])
            print(f"%  {kind} {name}: finest {r.round(2)}  range sigma {rall[:,0].min():.2f}-{rall[:,0].max():.2f}"
                  f" u {rall[:,1].min():.3f}-{rall[:,1].max():.3f} gamma {rall[:,2].min():.2f}-{rall[:,2].max():.2f}")
