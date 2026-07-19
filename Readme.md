# Variance Tax of Absent Graph Cycles — Code

Anonymous code release for the TMLR submission
*"The Hutchinson Trace Estimator is Topologically Blind: Variance Tax of
Absent Graph Cycles."*

This repository reproduces the toy-graph verification, the controlled
synthetic experiments, and the Perturb-CITE-seq experiments in the paper.

## Attribution and license

This work builds on **NODAGS-Flow** (Sethuraman et al., 2023), released by
Genentech under the Apache-2.0 license:
https://github.com/Genentech/nodags-flows

This repository includes unmodified source files from NODAGS-Flow, which
remain under their original Apache-2.0 license and copyright (see
`LICENSE`). We did not modify any NODAGS-Flow file. Our contribution is a
set of additional files (listed below) implementing masked log-determinant
estimators and the experiments and analysis reported in the paper; these
are made available under the same Apache-2.0 license.

Files originating from NODAGS-Flow (unmodified):
`resblock.py`, `functions.py`, `structuralModels.py`, `graph.py`,
`gumbel.py`, `mlpLipschitz.py`

Files we add:
`nodags_masked_estimators.py`, `nodags_diag_check.py`, `nodags_obs.py`,
`nodags_int.py`, `run_perturb_cell.py`, `nodags_plots.py`, `nodags_perturb_plot.py`

## Setup

```bash
pip install torch numpy scikit-learn matplotlib seaborn networkx
```

## What "masking" is

Masking removes the structurally-zero term from the log-determinant
estimator:

- **basic:** the `k=1` term is omitted from the truncated sum.
- **neumann:** the accumulator is initialised at `0` instead of the probe
  vector `ε`, which by the index shift removes exactly the `Tr(J)`
  contribution and leaves all loop terms unchanged.

Both are implemented in `nodags_masked_estimators.py` and installed into
NODAGS-Flow's `iResBlock` at runtime. No NODAGS-Flow file is modified.

## Reproducing the figures

```bash
# Figure 3 (synthetic, interventional)
python experiments/nodags_int.py
python -c "import nodags_plots as f; \
  f.fig_downstream('synth_int_results.pt'); f.fig_mechanism('synth_int_results.pt')"

# Figure 4 (Perturb-CITE-seq)
bash slurm_script.sh          # create your own slurm script
                              # or just run run_perturb_cell.py per cell
python nodags_perturb_plot.py   # reads perturb_results/, generates fig_perturb.pdf
```

## Data

Perturb-CITE-seq (Frangieh et al., 2021): under `experiments/perturb-cite-seq/`.

## Verification

- `nodags_diag_gate.py` — structural-zero check from Appendix A.2.
-  `nodags_gradcheck.py` – gradient unbiasedness from Appendix A.3.