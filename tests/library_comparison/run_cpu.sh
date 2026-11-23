#!/usr/bin/env bash
# CPU-only libraries (particles, pypfilt) on a standard node: one filter of the table workload in
# one process (the table projects it to 36 cores), then the loglik check on every core.
# usage: sbatch run_cpu.sh [model ...]   (default: all four)
#SBATCH --job-name=libcmp-cpu
#SBATCH --account=aaronabk1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/cpu-%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
lscpu | grep 'Model name'
for M in ${*:-dacca measles panel_measles spx}; do
  for lib in particles pypfilt; do
    echo "== $M $lib"
    .venv-jax/bin/python bench_$lib.py "$M" || echo "FAILED: $M $lib table"
    .venv-jax/bin/python bench_$lib.py "$M" --workload check --procs "${SLURM_CPUS_PER_TASK:-1}" || echo "FAILED: $M $lib check"
  done
done
echo CPU_DONE
