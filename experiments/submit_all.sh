#!/bin/bash
# submit_perturb.sh  --  one SLURM job per clean-NODAGS Perturb-seq cell.

CONDITIONS=("cocult" "control" "ifn")
SEEDS=(0 1 2 3 4)
EPOCHS=100
N_GENES=61
DATA_DIR="perturb-cite-seq"
OUT="perturb_results"

mkdir -p "$OUT" logs

for cond in "${CONDITIONS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for masked in 0 1; do
      job_name="nodags_${cond}_s${seed}_m${masked}"
      sbatch \
        --job-name="$job_name" \
        --output="logs/${job_name}.out" \
        --error="logs/${job_name}.err" \
        cell.sh \
          --condition "$cond" \
          --seed "$seed" \
          --masked "$masked" \
          --epochs "$EPOCHS" \
          --n_genes "$N_GENES" \
          --data_dir "$DATA_DIR" \
          --out "$OUT"
    done
  done
done

echo "Submitted $(( ${#CONDITIONS[@]} * ${#SEEDS[@]} * 2 )) jobs."