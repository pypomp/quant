"""Measles: GPU scaling of mif and pfilter over particle counts and chain counts.

Grid points span roughly 1e5 to 4.8e6 concurrent particles (J x chains) to locate
where the GPU saturates. M is kept small because per-iteration cost, not
convergence, is the quantity of interest; see ../../scaling.py.
"""

# --- SLURM CONFIG ---
# importance: medium
# description: "Measles: scaling over particles and chains on GPU (runtime & memory)"
# tags: [scaling, measles, gpu]
# jobs:
#   gpu:
#     sbatch_args:
#       job-name: "measles scaling (gpu)"
#       partition: gpu-rtx6000
#       gpus: "rtx_pro_6000_blackwell:1"
#       cpus-per-gpu: 1
#       mem: 16GB
#       output: "results/gpu/logs/slurm-%j.out"
#     env:
#       XLA_PYTHON_CLIENT_PREALLOCATE: "false"
#     run_levels:
#       1:
#         sbatch_args: { time: "00:05:00" }
#       2:
#         sbatch_args: { time: "00:10:00" }
#       3:
#         sbatch_args: { time: "00:20:00" }
#       4:
#         sbatch_args: { time: "00:50:00" }
#   gpu_cute:
#     sbatch_args:
#       job-name: "measles scaling (gpu, cute)"
#       partition: gpu-rtx6000
#       gpus: "rtx_pro_6000_blackwell:1"
#       cpus-per-gpu: 1
#       mem: 16GB
#       output: "results/gpu_cute/logs/slurm-%j.out"
#     env:
#       XLA_PYTHON_CLIENT_PREALLOCATE: "false"
#       BACKEND: "cute"
#       CUTE_RNG: "philox"
#     run_levels:
#       1:
#         sbatch_args: { time: "00:10:00" }
#       2:
#         sbatch_args: { time: "00:20:00" }
#       3:
#         sbatch_args: { time: "00:40:00" }
#       4:
#         sbatch_args: { time: "01:30:00" }
#       5:
#         sbatch_args: { time: "03:00:00", mem: 32GB }
#   gpu_jax_approx:
#     sbatch_args:
#       job-name: "measles scaling (gpu, jax approx)"
#       partition: gpu-rtx6000
#       gpus: "rtx_pro_6000_blackwell:1"
#       cpus-per-gpu: 1
#       mem: 16GB
#       output: "results/gpu_jax_approx/logs/slurm-%j.out"
#     env:
#       XLA_PYTHON_CLIENT_PREALLOCATE: "false"
#       SAMPLERS: "jax_approx"
#     run_levels:
#       1:
#         sbatch_args: { time: "00:05:00" }
#       2:
#         sbatch_args: { time: "00:10:00" }
#       3:
#         sbatch_args: { time: "00:20:00" }
#       4:
#         sbatch_args: { time: "00:50:00" }
#   gpu_jax_approx_cute:
#     sbatch_args:
#       job-name: "measles scaling (gpu, jax approx cute)"
#       partition: gpu-rtx6000
#       gpus: "rtx_pro_6000_blackwell:1"
#       cpus-per-gpu: 1
#       mem: 16GB
#       output: "results/gpu_jax_approx_cute/logs/slurm-%j.out"
#     env:
#       XLA_PYTHON_CLIENT_PREALLOCATE: "false"
#       SAMPLERS: "jax_approx"
#       BACKEND: "cute"
#       CUTE_RNG: "philox"
#     run_levels:
#       1:
#         sbatch_args: { time: "00:10:00" }
#       2:
#         sbatch_args: { time: "00:20:00" }
#       3:
#         sbatch_args: { time: "00:40:00" }
#       4:
#         sbatch_args: { time: "01:30:00" }
#       5:
#         sbatch_args: { time: "03:00:00", mem: 32GB }
# --- END SLURM CONFIG ---

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(here, "../.."), os.path.join(here, "..")):
    if p not in sys.path:
        sys.path.append(os.path.abspath(p))

import scaling

RUN_LEVEL = int(os.environ.get("RUN_LEVEL", "1"))

UNIT = "London"
SAMPLERS = os.environ.get("SAMPLERS", "fast").lower()
if SAMPLERS not in ("fast", "jax_approx"):
    raise ValueError(f"SAMPLERS must be 'fast' or 'jax_approx', got {SAMPLERS!r}")


def build(chains, key):
    import model

    starts = model.sample_starts(chains, key=key)
    if SAMPLERS == "jax_approx":
        obj = model.measles_jax_approx(starts, unit=UNIT)
    else:
        obj = model.measles(UNIT, theta=starts)
    return obj, starts, model.RW_SD


scaling.main(
    model_name="measles",
    build=build,
    run_level=RUN_LEVEL,
    particle_j_grid=(
        [50, 100],
        [500, 1000],
        [1000, 5000, 20000],
        [1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000],
        [1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 80000, 160000, 320000],
    )[RUN_LEVEL - 1],
    particle_fixed_chains=(2, 10, 60, 120, 120)[RUN_LEVEL - 1],
    chain_grid=(
        [2, 4],
        [10, 20],
        [60, 300, 1200],
        [125, 250, 500, 1000, 1500, 2000, 3000, 4000],
        [125, 250, 500, 1000, 1500, 2000, 3000, 4000, 8000, 16000, 32000],
    )[RUN_LEVEL - 1],
    chain_fixed_j=(50, 500, 1000, 1000, 1000)[RUN_LEVEL - 1],
    M=(2, 3, 5, 10, 10)[RUN_LEVEL - 1],
    reps=(2, 3, 5, 10, 10)[RUN_LEVEL - 1],
    extra_config={"UNIT": UNIT, "SAMPLERS": SAMPLERS},
    variant="" if SAMPLERS == "fast" else f"_{SAMPLERS}",
)
