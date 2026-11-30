# Particle filter libraries: pypomp vs pfjax, cuthbert, pydpf, particles, pypfilt

The bootstrap particle filter benchmark of the paper (Table 3), run in six Python libraries on
the same four models: Dhaka cholera, London measles, the 4-town measles panel, and the S&P 500.
Results are in [TABLE.md](TABLE.md) and `table.csv`, which the paper reads.

| Library | Backend | Device | Resampling, every observation |
|---|---|---|---|
| pypomp 1.4.0 | JAX | GPU | systematic |
| pfjax 0.0.3rc1 at 5b52b50 | JAX | GPU | multinomial (the only resampler it ships) |
| cuthbert 0.1.1 | JAX | GPU | systematic |
| pydpf 1.2.3 | PyTorch, `torch.compile` | GPU | systematic |
| particles 0.3 | NumPy | CPU | systematic |
| pypfilt 0.8.7 | NumPy | CPU | systematic (`deterministic`) |

## Layout

- `models/<model>/`: `inputs.npz` (written by `export_inputs.py` from the pypomp model that
  quant's timing tests use) and the model once per framework: `np_model.py` (particles,
  pypfilt), `jax_model.py` (pfjax, cuthbert), `torch_model.py` (pydpf), and `pypomp_model.py`,
  which builds quant's own pypomp model and checks that its data match `inputs.npz`.
- `bench_<library>.py <model>`: one adapter per library. `harness.py` holds the workloads,
  timing and result files.
- `results/<model>/<cell>.json`: one file per table cell; `<cell>_check.json`: the loglik check.

## Running

```bash
sbatch setup_envs.sh                  # .venv-jax, .venv-torch, .venv-ssm
sbatch run_gpu.sh <model> [cell ...]  # GPU libraries, one RTX Pro 6000 Blackwell
sbatch run_cpu.sh [model ...]         # particles, pypfilt, one standard node
python make_table.py                  # table.csv, TABLE.md
```

Any adapter takes `--workload quick` for a smoke test (results go to `results/quick/`).

## Conventions

- Every library targets p(y_1, ..., y_T): libraries that weight their initial state draw x0
  and push it through the first observation interval first.
- One process step per observation interval in every library; the interval's Euler steps
  run inside it.
- JAX and PyTorch run in float32, particles and pypfilt in float64.
- The JAX libraries run all filters under `jit(vmap)`, in batches of about 3M particles on the
  GPU (pypomp 1.4.0's batch size); pydpf runs them as its batch dimension.
- Measles: pypomp draws with its inverse-CDF samplers. pfjax and cuthbert run twice, with
  `jax.random`'s exact samplers (`pfjax`, `cuthbert`) and with pypomp's (`*_fast`, PR in the
  paper). pydpf, particles and pypfilt use their framework's exact samplers.
- Table times are the second call (compiled) and the first call (with compilation). For
  particles and pypfilt, which run only on CPUs, the time is one filter on one core, times
  the number of filters, divided by 36.
- The same-model check runs every library on the same small workload and reports its median
  loglik (TABLE.md), to confirm that all libraries filter the same model.
