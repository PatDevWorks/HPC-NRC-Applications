# OPEM (ElectroChemistry) — Master Compilation & Acceleration Guide

**Purpose:** Comprehensive index and architectural comparison of the two distinct CPU build and acceleration environments prepared for the CHPC Student Cluster Competition environment.

**Pinned source:** OPEM `v1.4` (`https://github.com/ECSIM/opem.git` or PyPI `opem==1.4`)  
**Target Cluster:** 4-node AMD EPYC-Rome cluster (`headnode`: 4 vCPUs, `compute001..003`: 8 vCPUs each = 24 compute cores total), Ubuntu 22.04.5 LTS, OpenMPI 4.1.2.

---

## 1. Guide Index & Navigation

This guide separates the baseline reference implementation from the production cluster optimization into two dedicated, step-by-step interactive READMEs:

1. [**Baseline Compilation Guide (`baseline/README.md`)**](baseline/README.md)
   - Conservative **Golden Reference** build (`baseline-cpython-reference`).
   - Pure CPython 3.10 virtual environment staged on NFS (`/home/ubuntu/opem/envs/opem-baseline`).
   - Single-cell Ballard Mark IV verification ($V_{cell} = 0.751842\,\text{V}$ at $10\,\text{A}$) and single-core baseline timing ($1.00\times$).
   - Contains explicit verification commands with expected outputs and success indicators.

2. [**Optimised Acceleration Guide (`optimisation/README.md`)**](optimisation/README.md)
   - High-performance, hardware-tuned execution environment (`optimised-avx2-numba-mpi`).
   - Architecture-tuned OpenBLAS AVX2/FMA vectorization.
   - LLVM JIT compilation via Numba (`@njit(fastmath=True)`), compiling electrochemical loss equations directly to native machine code.
   - 24-core distributed cluster execution across `compute001`, `compute002`, and `compute003` via `mpi4py` over OpenMPI 4.1.2.
   - Demonstrates **$>18\times$ cluster speedup** with zero physical residual drift ($\Delta V < 10^{-12}\,\text{V}$).

3. [**Headless MATLAB Validation Guide (`../validation_matlab/README.md`)**](../validation_matlab/README.md)
   - Interface MATLAB with OPEM via `pyenv` / `pyversion`.
   - Validate physical equations and compute residual error against Golden Baseline.
   - Generate 300-DPI publication figures for judges and technical reports.

---

## 2. Comparative Build Matrix

| Feature | Baseline Track (`baseline/README.md`) | Optimised Track (`optimisation/README.md`) |
|---|---|---|
| **Build Identifier** | `baseline-cpython-reference` | `optimised-avx2-numba-mpi` |
| **Virtualenv Path** | `/home/ubuntu/opem/envs/opem-baseline` | `/home/ubuntu/opem/envs/opem-optimised` |
| **Python Runtime** | Standard CPython 3.10 | CPython 3.10 + LLVM JIT Compiler (Numba) |
| **SIMD Vectorization** | None (Scalar bytecode execution) | AVX2 + FMA (`znver2` target) |
| **Linear Algebra Backend** | Default system NumPy | NumPy linked with OpenBLAS (`libopenblas-dev`) |
| **Parallel Architecture** | Single-core sequential | Distributed memory MPI (`mpi4py` over OpenMPI) |
| **Active Compute Cores** | 1 core (`headnode`) | 24 cores (`compute001`, `compute002`, `compute003`) |
| **Core Affinity** | OS default scheduling | Strict NUMA binding (`--bind-to core --map-by core`) |
| **Target Speedup** | $1.00\times$ (Reference) | **$> 18\times$ to $24\times+$ scaling** |
| **Voltage Residual Drift** | $0.00\,\text{V}$ (Exact) | $< 1.0 \times 10^{-12}\,\text{V}$ (Scientifically verified) |

---

## 3. Quick-Start Execution Sequence

### Phase 1: Deploy & Verify Baseline
```bash
# Follow instructions in compilation_guide/baseline/README.md
cd /home/ubuntu/opem
source envs/opem-baseline/bin/activate
python benchmarks/golden_reference_amphlett.py
python benchmarks/sweep_baseline.py
```
> ✅ **Success Indicator:** Baseline execution time logged to `logs/baseline_benchmark.log`.

### Phase 2: Deploy & Execute 24-Core Optimised Cluster Sweep
```bash
# Follow instructions in compilation_guide/optimisation/README.md
cd /home/ubuntu/opem
mpirun --allow-run-as-root \
  -H compute001:8,compute002:8,compute003:8 \
  --bind-to core \
  /home/ubuntu/opem/envs/opem-optimised/bin/python \
  /home/ubuntu/opem/benchmarks/sweep_mpi_cluster.py
```
> ✅ **Success Indicator:** Achieves $>18\times$ throughput scaling with zero voltage residual error.
