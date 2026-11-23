#!/usr/bin/env bash
# Ablation of the 2026-11-20 pfjax/cuthbert adapter changes with pypomp's fast samplers, London and
# the panel, one RTX Pro 6000 Blackwell: --chunk {0 = auto ~3M particles, -1 = all at once} x
# --rng {interval, step}. The log-space dmeas stays on in every cell. The auto/interval cell runs
# first and last to measure drift.
# usage: sbatch run_ablation_fast.sh  -> results/logs/ablation-fast-<jobid>/<model>.jsonl
#SBATCH --job-name=libcmp-ablation-fast
#SBATCH --account=aaronabk1
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=rtx_pro_6000_blackwell:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/gpu-%x-%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
ROOT=$PWD
VJ=$ROOT/.venv-jax/bin/python VS=$ROOT/.venv-ssm/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONWARNINGS=ignore
OUT=$ROOT/results/logs/ablation-fast-${SLURM_JOB_ID:-local}; mkdir -p "$OUT"
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
W="--J 5000 --nthetas 36 --nreps 36 --device gpu --samplers pypomp"
cell() {  # $1 = chunk, $2 = rng, $3 = tag suffix
  for lib in pfjax cuthbert; do
    py=$VJ; [ $lib = cuthbert ] && py=$VS
    PFB_RESULTS=$OUT/$M.jsonl timeout 1200 $py bench_$lib.py $W --chunk $1 --rng $2 --tag "abl_c$1_$2$3" \
      || echo "{\"failed\": \"$lib chunk $1 rng $2\", \"rc\": $?}" | tee -a "$OUT/$M.jsonl"
  done
}
for M in measles panel_measles; do
  cd "$ROOT/$M"
  cell 0 interval _a
  cell -1 interval ""
  cell 0 step ""
  cell -1 step ""
  cell 0 interval _b
done
echo ABLATION_DONE
