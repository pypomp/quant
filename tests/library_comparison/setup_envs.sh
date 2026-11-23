#!/usr/bin/env bash
# The three envs, built on a compute node (too heavy for the login node): sbatch setup_envs.sh
#   .venv-jax    pypomp, pfjax, particles, pypfilt
#   .venv-torch  pydpf
#   .venv-ssm    cuthbert (pins its own JAX deps), with pypomp for the measles fast samplers
#SBATCH --job-name=libcmp-envs
#SBATCH --account=aaronabk1
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/envs-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
JAX="jax[cuda12]==0.11.2"
PYPOMP="pypomp==1.4.0"
# pfjax is not on PyPI; this commit (branch dev-martin) has the key-splitting fix, mlysy/pfjax#38.
PFJAX="pfjax @ git+https://github.com/mlysy/pfjax@5b52b50415f1c8209dfe1d24860e181cd565fd32"
rm -rf .venv-jax .venv-torch .venv-ssm
uv venv -q --python 3.14 .venv-jax
VIRTUAL_ENV=$PWD/.venv-jax uv pip install -q "$JAX" "pypomp[cute]==1.4.0" "$PFJAX" particles==0.3 pypfilt==0.8.7 scipy pandas
uv venv -q --python 3.14 .venv-torch
# cu129 wheels: they include sm_120 (Blackwell) and run on the CUDA 12 driver.
VIRTUAL_ENV=$PWD/.venv-torch uv pip install -q torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
VIRTUAL_ENV=$PWD/.venv-torch uv pip install -q pydpf==1.2.3 scipy
uv venv -q --python 3.14 .venv-ssm
VIRTUAL_ENV=$PWD/.venv-ssm uv pip install -q "$JAX" cuthbert==0.1.1 cuthbertlib==0.1.1 "$PYPOMP" scipy pandas
.venv-jax/bin/python -c "import jax, pypomp, pfjax, particles, pypfilt, cutlass; print('jax', jax.__version__, 'pypomp', pypomp.__version__)"
.venv-torch/bin/python -c "import torch, pydpf; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
.venv-ssm/bin/python -c "import jax, cuthbert, pypomp; print('jax', jax.__version__)"
echo ENVS_DONE
