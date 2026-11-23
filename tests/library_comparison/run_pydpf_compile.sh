#!/usr/bin/env bash
# pydpf with torch's exact samplers on all four ms workloads, without and with torch.compile
# (--compile), on one RTX Pro 6000 Blackwell; measles and the panel also get a GPU validation run.
# Both variants draw the same random numbers in the same order, so their logliks should agree.
# usage: sbatch run_pydpf_compile.sh  -> <model>/results/gpu_rtxpro6000/{results,validation}_pydpf_{eager,compile}.jsonl
#SBATCH --job-name=libcmp-pydpf-compile
#SBATCH --account=aaronabk1
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=rtx_pro_6000_blackwell:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=results/logs/gpu-%x-%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
ROOT=$PWD
VT=$ROOT/.venv-torch/bin/python
export PYTHONWARNINGS=ignore
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$VT -c "import torch, pydpf; print('torch', torch.__version__, 'pydpf', pydpf.__version__ if hasattr(pydpf, '__version__') else '?')"
one() { local out=$1; shift; PFB_RESULTS=$out timeout 3600 "$@" \
  || echo "{\"failed\": \"$*\", \"rc\": $?}" | tee -a "$out"; }
for M in spx dacca measles panel_measles; do
  case $M in
    spx) A="--J 1000 --nthetas 36 --nreps 24" ;;
    *) A="--J 5000 --nthetas 36 --nreps 36" ;;
  esac
  cd "$ROOT/$M"; OUT=$PWD/results/gpu_rtxpro6000
  one $OUT/results_pydpf_eager.jsonl $VT bench_pydpf.py $A --device gpu
  one $OUT/results_pydpf_compile.jsonl $VT bench_pydpf.py $A --device gpu --compile
  if [ $M = measles ] || [ $M = panel_measles ]; then
    V="--J 1000 --nthetas 3 --nreps 100 --device gpu --tag validation_n100"
    one $OUT/validation_pydpf_eager.jsonl $VT bench_pydpf.py $V
    one $OUT/validation_pydpf_compile.jsonl $VT bench_pydpf.py $V --compile
  fi
done
grep -h failed "$ROOT"/*/results/gpu_rtxpro6000/*_pydpf_{eager,compile}.jsonl 2>/dev/null
echo PYDPF_COMPILE_DONE
