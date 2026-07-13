"""
run_perturb_cell.py  --  one clean-NODAGS Perturb-seq cell (condition, seed, masked)
====================================================================================

One SLURM job = one call. Trains the clean NODAGS model on one condition/seed,
masked or unmasked, saves per-epoch NLL trajectory + final NLL + MAE to one file.

Usage (what SLURM calls):
    python run_perturb_cell.py --condition cocult --seed 3 --masked 1 \
        --epochs 100 --n_genes 61 --data_dir datasets/perturb-cite-seq --out perturb_results

Output: perturb_results/{condition}_seed{seed}_{masked|unmasked}.pt
"""

import os
import argparse
import torch

from nodags_perturb import (install_masking, set_mask, load_perturb_seq, train)
from functions import gumbelSoftMLP      # <-- EDIT path
from resblock import iResBlock           # <-- EDIT path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--masked", type=int, required=True)      # 1 masked, 0 unmasked
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n_genes", type=int, default=61)
    p.add_argument("--noise_scale", type=float, default=0.5)
    p.add_argument("--data_dir", default="perturb-cite-seq")
    p.add_argument("--out", default="perturb_results")
    args = p.parse_args()

    install_masking()
    masked = bool(args.masked)
    tag = "masked" if masked else "unmasked"
    set_mask(masked)
    torch.manual_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    (tr_d, tr_i), (va_d, va_i) = load_perturb_seq(
        args.data_dir, args.condition, n_genes=args.n_genes, split_seed=args.seed)

    f = gumbelSoftMLP(n_nodes=args.n_genes, lip_constant=0.9, n_hidden=1,
                      activation="tanh", graph_given=False).to(device)
    resb = iResBlock(f, n_power_series=5, neumann_grad=True,
                     grad_in_forward=False, centered=True).to(device)

    print(f"[cell] {args.condition} seed={args.seed} {tag}")
    hist, final_nll, mae = train(resb, tr_d, tr_i, va_d, va_i,
                                 args.noise_scale, epochs=args.epochs, seed=args.seed, device=device)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.condition}_seed{args.seed}_{tag}.pt")
    torch.save(dict(condition=args.condition, seed=args.seed, masked=masked,
                    history=hist, final_nll=final_nll, mae=mae), path)
    print(f"[cell] saved -> {path}  (nll={final_nll:.4f} mae={mae:.4f})")


if __name__ == "__main__":
    main()