#!/usr/bin/env python
"""LaTeX rows of the cost table of the elastic-wave paper from _paper_cost2.txt (paper_runs.py cost2)."""
import re

rows, kind, block = [], None, {}
names = ('P1+ assembled', 'P1+ factored', 'C-LU', 'C-CG')
label = {'jit': 'perturbed', 'gmsh': 'unstructured'}
data = []
for line in open('_paper_cost2.txt'):
    m = re.match(r'\s+(\w+) N=\s*(\d+) nt=\s*(\d+)', line)
    if m:
        data.append(dict(kind=m.group(1), N=int(m.group(2)), nt=int(m.group(3)), v={})); continue
    m = re.match(r'\s+(P1\+ assembled|P1\+ factored|C-LU|C-CG)\s*:\s*([0-9.]+) ms\s+work\s+([0-9.]+)\s*(.*)', line)
    if m:
        extra = m.group(4)
        its = re.search(r'median (\d+)', extra); blk = re.search(r'<= (\d+)', extra)
        data[-1]['v'][m.group(1)] = (float(m.group(2)), float(m.group(3)), its and int(its.group(1)), blk and int(blk.group(1)))
prev = None
for d in data:
    if prev is not None and d['kind'] != prev:
        rows += [r'\hline', r'\rule{0pt}{2.1ex}']
    cells = [label[d['kind']] if d['kind'] != prev else '', f"${d['nt']}$"]
    for n in names:
        t, w, its, blk = d['v'][n]
        cells.append(f"${t:.2f}$ (${w:.0f}$)")
    cells.append(f"${d['v']['C-CG'][2]}$")
    rows.append(' & '.join(cells) + r' \\')
    prev = d['kind']
print('\n'.join(rows))
for d in data:
    a = d['v']
    print(f"% {d['kind']} {d['nt']}: blocks <= {a['P1+ assembled'][3]}; ratios to C-LU: assembled {a['P1+ assembled'][0]/a['C-LU'][0]:.2f}"
          f" factored {a['P1+ factored'][0]/a['C-LU'][0]:.2f} CG {a['C-CG'][0]/a['C-LU'][0]:.2f}")
