# Paired-edge lumping of the RT1 stress with a locally eliminable rotation (2026-12-06)

Question: with the paired-edge moment mass of `TeX/PAPERS/paired.edge.lumping.rt0/paper2d`
(Sec. 4.2, RT1, K = I per stress row) for the stress, is there an asymmetry pairing such
that stress **and** rotation can be eliminated locally, leaving one displacement system?

## Result: no, within the class tested

The rotation can only be eliminated locally if every rotation unknown reads the stress
unknowns of one small cluster of blocks. For second order the pairing must also be exact
for constant rotations and every stress (E0). Because the clusters read disjoint dual
variables, E0 fixes the sum of the cluster's functionals: it is L_C(.;1), the part of
∫ as(τ) dx carried by the cluster's dual variables. The constant symmetric stress patch
test then needs L_C(q;1) = 0 for every symmetric q (C1). That fails.

- On every triangle, the single-edge part of ∫_T as(q) dx for symmetric linear q is
  s_T(q) = c_T Im(e^{2iθ}(a − ib)(m_s)), with c_T = (1 − λ_T)|T|/3, θ the angle of the
  single-edge normal, m_s its midpoint, a = (q11 − q22)/2 and b = q12. The rest of
  ∫_T as(q) belongs to the cluster of the paired edges. This was checked exactly (sympy) on
  two triangles, after first reproducing the paper's 1/576 (Remark rem:rtk_k0), Q1, Q3 and
  positivity: `out_exact.txt`.
- C1 for a cluster is therefore a complex flow balance over the triangles that cross its
  boundary: Σ_in z_T (1, x_s, y_s) = Σ_out z_T (1, x_s, y_s), with z_T = c_T e^{2iθ_T}.
  The mesh computation from the dual basis agrees with this formula to 1e-17
  (`out_mesh.txt`). With λ = 1/2, every group fails, by 0.3–1.7 |T|.
- An LP over all admissible λ_T ∈ (0, 1) (`out_lp.txt`, `out_diag_lp.txt`) finds no
  feasible choice:
  - Clusters of one group: no crossing weight can be positive, even for the constant
    (first-order) conditions alone. The meshes were right, alternating and jittered
    8×8/16×16 grids and Delaunay meshes with 150 and 458 triangles.
  - Clusters of up to 8 groups: still infeasible.
  - On the 8×8 grids it first becomes feasible with clusters of 16–32 groups, i.e. 2–5
    clusters on the whole mesh. On the Delaunay mesh it never becomes feasible up to 32.
- Putting the private blocks with the single edge, or choosing per triangle at random,
  violates C1 in every cluster for λ = 0.1, …, 0.9 (`out_diag_priv.txt`). The violation is
  proportional to 1 − λ_T. It vanishes only for λ_T → 1, where the moment mass loses
  positivity.

## Not covered

- Stress rows coupled by the compliance (λ_Lamé ≠ 0). The paper's construction is for one
  vector field with a tensor K, so it would have to be redone first.
- Admissible colourings other than the one `pair_triangle_edges` returns.
- Pairings that are not exact for constant rotations. These give at most first order.

Run (PEL venv: `TeX/PAPERS/paired.edge.lumping.rt0/explorer/.venv/bin/python`):
`pel_asym.py exact|mesh|lp`, `diag_lp.py`, `diag_priv.py`.
