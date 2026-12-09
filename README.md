# Inverse Design of Tightly Woven Smart Fabrics

Code accompanying the manuscript **"Inverse Design of Tightly Woven Smart Fabrics"** by Einav Berin and Hillel Aharoni (Weizmann Institute of Science).

Archived on Zenodo: https://doi.org/10.5281/zenodo.18324283 (concept DOI; always resolves to the latest release).

## Repository Contents

### 1. Ropelength-Critical Plain Weave (Python)
* **`constrained_curves.py`** — Computes two planar orthogonal curves representing a quarter unit cell of a plain weave and minimizes their total arc length $L_1 + L_2$ across aspect ratios $\mathrm{AR} \in [1.0, 2.0]$ while enforcing a hard minimum pairwise distance constraint ($d^2 \ge 1$) in 3D, including the periodic 2-fold rotational continuation of each thread through its midplane inflection point: $(x, z_1) \mapsto (2x_{\text{ext}} - x, -z_1)$ and $(y, z_2) \mapsto (2y_{\text{ext}} - y, -z_2)$. Uses SciPy's SLSQP solver and saves the optimized quarter-cell profiles (`x, z1, y, z2`) to `outputs/output_<AR>.csv`.
  * **Usage:** `python constrained_curves.py`

### 2. Finite-Element Elastica Unit-Cell Simulations (Julia)
* **`woven_fabric_optimization_stiff_threads.jl`** — Optimizes the 3D geometry of a periodic plain-weave unit cell with laterally stiff (nearly incompressible) threads. Minimizes $E_{\text{total}} = E_{\text{stretch}} + E_{\text{bending}} + E_{\text{repulsion}}$ (with a stiff log-exp steric repulsion barrier) using `Optim.jl` (L-BFGS), visualizes initial vs. optimized configurations with `GLMakie`, and saves final thread coordinates to `results/`.
* **`wove_fabric_optimization_soft_threads.jl`** — Same periodic unit-cell elastica optimization for compressible soft threads, using a soft-shell / hard-core inverse-power-law repulsion potential (core diameter $0.5$).

## Dependencies

* **Python (≥ 3.9):** `numpy`, `scipy`
* **Julia (≥ 1.9):** `LinearAlgebra`, `Optim`, `Roots`, `QuadGK`, `DelimitedFiles`, `GLMakie`, `DataFrames`, `Dates`, `CSV`, `ForwardDiff`

## Citation

If you use this code, please cite the paper and the Zenodo archive:

> E. Berin and H. Aharoni, *Inverse Design of Tightly Woven Smart Fabrics* (2026). Code available at https://doi.org/10.5281/zenodo.18324283.

## License

This work is licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
