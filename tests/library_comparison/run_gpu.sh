#!/usr/bin/env bash
# GPU cells of one model on an RTX Pro 6000 Blackwell: the table workload, then the loglik check.
# usage: sbatch run_gpu.sh <dacca|measles|panel_measles|spx> [cell ...]   (default: every GPU cell)
#SBATCH --job-name=libcmp-gpu
#SBATCH --account=aaronabk1
#SBATCH --partition=gpu-rtx6000
#SBATCH --gpus=rtx_pro_6000_blackwell:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/logs/gpu-%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
M=$1
shift
CELLS=${*:-pypomp pypomp_cute pfjax cuthbert pydpf}
[ $# = 0 ] && [[ $M == *measles ]] && CELLS="$CELLS pfjax_fast cuthbert_fast"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for c in $CELLS; do
  case $c in
    pypomp) cmd=(.venv-jax/bin/python bench_pypomp.py "$M") ;;
    pypomp_cute) cmd=(.venv-jax/bin/python bench_pypomp.py "$M" --backend cute) ;;
    pfjax) cmd=(.venv-jax/bin/python bench_pfjax.py "$M") ;;
    pfjax_fast) cmd=(.venv-jax/bin/python bench_pfjax.py "$M" --samplers pypomp) ;;
    cuthbert) cmd=(.venv-ssm/bin/python bench_cuthbert.py "$M") ;;
    cuthbert_fast) cmd=(.venv-ssm/bin/python bench_cuthbert.py "$M" --samplers pypomp) ;;
    pydpf) cmd=(.venv-torch/bin/python bench_pydpf.py "$M") ;;
    *) echo "unknown cell $c"; exit 2 ;;
  esac
  for w in table check; do
    echo "== $c $w"
    timeout 3600 "${cmd[@]}" --workload $w
    rc=$?
    if [ $rc = 124 ] && [ $w = table ]; then
      mkdir -p results/$M && echo "{\"cell\": \"$c\", \"timeout_s\": 3600}" > results/$M/$c.json
    elif [ $rc != 0 ]; then
      echo "FAILED: $c $w (rc $rc)"
    fi
  done
done
echo GPU_DONE
