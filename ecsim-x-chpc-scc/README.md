# ECsim-X (`CPU` Branch) — CHPC SCC Nationals Master Benchmark & Optimization Guide

> **Challenge:** CHPC Student Cluster Competition (SCC) Nationals 2026 — ECsim Challenge  
> **Official Challenge Page:** [`chpc-tech-eval/scc-nationals26` (`dev/ECsim/Challenge`)](https://github.com/chpc-tech-eval/scc-nationals26/tree/dev/ECsim/Challenge)  
> **Official Code Repository:** [`implicitPICcommunity/ECsim-X` (`CPU` branch)](https://github.com/implicitPICcommunity/ECsim-X/tree/CPU)  
> **Clarification Note:** The parent `ECsim/README.md` in `scc-nationals26` describes the unrelated Python fuel-cell simulator (**OPEM**). Your actual benchmark challenge in `ECsim/Challenge/README.md` is **ECsim-X (CPU)** — a 3D C++/MPI Particle-in-Cell (PIC) plasma simulator using **PETSc**, **H5hut**, **Parallel HDF5**, and **OpenBLAS**. GPU acceleration (`OpenACC`) is explicitly excluded.

---

## Navigation — Step-by-Step Guides

| Guide | When to Use It | Link |
|---|---|---|
| **1. Baseline & Dependencies Guide** | First! Audits cluster hardware, builds or loads Lmod dependencies (`OpenMPI`, `OpenBLAS`, `HDF5`, `H5hut`, `PETSc`), compiles `baseline-o2` + `baseline-profile`, explains exact `.inp` edits, and runs Golden Reference `np=1`. | [**`compilation_guide/baseline/README.md`**](compilation_guide/baseline/README.md) |
| **2. Profiling & Optimisation Guide** | After Baseline passes! Profiles bottlenecks (`-DPROFILING=ON` + `-log_view`) and walks through **8 physics-preserving optimization strategies** with `h5diff` verification. | [**`compilation_guide/optimisation/README.md`**](compilation_guide/optimisation/README.md) |
| **3. Final Submission Template** | At the end! Single `.md` report template matching every Challenge rubric requirement (dependency flags, scaling tables for all 3 cases). | [**`SUBMISSION_TEMPLATE.md`**](SUBMISSION_TEMPLATE.md) |

---

## 1. Plain-English Overview: How ECsim-X Works & Where Time Goes

Simulating every real electron and ion in a plasma is impossible, so **Particle-in-Cell (PIC)** codes group millions of physical particles into **macroparticles** moving continuously inside a 3D box divided into grid cells.

Every simulation timestep (`cycle`) runs four stages inside `XLEN × YLEN × ZLEN` sub-boxes (each owned by one MPI rank):

```text
  [1. Particles -> Grid]  Macroparticles deposit charge, current, and ECsim's 27-point Mass Matrix
           │              (Stresses: memory bandwidth, L2/L3 cache, SIMD vector units)
           ▼
  [2. Linear Field Solve] PETSc + OpenBLAS solves Maxwell's implicit electric-field equations
           │              (Stresses: PETSc flags, BLAS tuning, MPI_Allreduce network latency)
           ▼
  [3. Particle Mover]     Interpolates updated E & B fields back to push every particle & exchanges
           │              halo cells + crossing particles with neighboring MPI ranks
           │              (Stresses: XLEN x YLEN x ZLEN rank shape, load balance, core binding)
           ▼
  [4. Parallel Output]    H5hut + Parallel HDF5 writes field & particle snapshots to ./data or ./DoubleGEM
                          (Stresses: shared filesystem bandwidth — NFS vs Scratch/Lustre/NVMe)
```

**Why you win on ECsim-X:** You are judged **not** on plasma physics, but on how cleanly you **measure where time goes**, **eliminate bottlenecks**, **choose rank layouts (`XLEN × YLEN × ZLEN`)**, **bind processes to hardware cores/NUMA**, and **prove identical scientific output**!

---

## 2. Cluster Profiles & Portability Matrix

All terminal commands in this repo use **one portable variable (`ECSIM_ROOT`)** and auto-detect `BUILD_JOBS="$(nproc)"` and Slurm vs. `mpirun`, so the **exact same workflow** runs on your practice cluster and on the CHPC Nationals cluster:

| Setting | Profile A: Practice Cluster (`headnode` + `compute001..003`) | Profile B: CHPC Nationals Physical Cluster | Profile C: Any Generic Linux HPC Cluster |
|---|---|---|---|
| **Recommended `ECSIM_ROOT`** | `export ECSIM_ROOT="$HOME/ecsim-x"` (NFS) | `export ECSIM_ROOT="/shared/$USER/ecsim-x"` *(stage fast I/O runs in `/scratch` if Lustre/NVMe exists)* | `export ECSIM_ROOT="/path/to/shared/ecsim-x"` |
| **Scheduler / Launcher** | Direct `mpirun -H compute001:8,...` | Slurm `sbatch` / `salloc` + `srun --cpu-bind=cores` (or `mpirun` inside allocation) | Auto-detected via `command -v sinfo` |
| **Module System (Lmod)** | Generate local `.lua` under `$MODULE_DIR` (or fallback direct exports) | Check cluster `module avail` first (`gcc/15.2`, `openmpi/5.0`); load or build missing `H5hut`/`PETSc` into `$ECSIM_ROOT/modulefiles` | Lmod `module use "$MODULE_DIR"` |
| **CPU Target (`-march=native`)** | AMD EPYC-Rome (`znver2`: AVX2 + FMA, 24 compute cores total) | Auto-detects Intel Xeon AVX-512 (`-mprefer-vector-width=512` check) or AMD EPYC (`znver3`/`znver4`) | Inspect `lscpu` + `gcc -march=native -Q --help=target` |
| **Interconnect** | Ethernet (`--mca btl_tcp_if_include <nic>`) | InfiniBand / RoCE (`OMPI_MCA_pml=ucx`, `UCX_TLS=rc,sm,self`) | Inspect `ibstat` & `ip -br addr` |

---

## 3. Input Files Cheat Sheet (`two_stream.inp`, `DoubleGEM.inp`, Case 3)

### ⚠️ Challenge Rules (Break Any of These = Disqualified Run)
1. **Only change `XLEN`, `YLEN`, `ZLEN`, and `mpirun -n` / `--ntasks`!**
2. `np` **MUST equal** `XLEN * YLEN * ZLEN`.
3. Grid cell counts (`nxc`, `nyc`, `nzc`) **MUST divide evenly** by `XLEN`, `YLEN`, `ZLEN`.
4. **NEVER** change grid size, particle count (`npcelx/y/z`), `ncycles`, `dt`, `th`, `GMREStol`, `CGtol`, `FieldOutputCycle`, or physics constants.

### Direct Side-by-Side Comparison of the Official Input Files

| Parameter | `two_stream.inp` | `DoubleGEM.inp` | Upcoming Case 3 |
|---|---|---|---|
| **Output Directory (`SaveDirName`)** | **`data`** → Run `mkdir -p data` | **`DoubleGEM`** → **CRITICAL: Run `mkdir -p DoubleGEM`!** | Check with `grep '^SaveDirName' case3.inp` |
| **Grid (`nxc × nyc × nzc`)** | `128 × 1 × 1` *(1D along X)* | `256 × 128 × 1` *(2D in XY)* | Check `grep -E '^n[xyz]c' case3.inp` |
| **Default Topology (`XLEN YLEN ZLEN`)** | `1`, `1`, `1` (`np = 1`) | **`8`, `1`, `1`** *(Change `XLEN=8` → `1` for `np=1` baseline!)* | Check `grep -E '^[XYZ]LEN' case3.inp` |
| **Axes You Can Scale** | **ONLY `XLEN`** (`YLEN=1, ZLEN=1` fixed!) | **`XLEN` and `YLEN`** (`ZLEN=1` fixed!) | Whichever of `nxc/nyc/nzc > 1` |
| **Valid Rank Counts (`np`)** | Powers of 2: **`1, 2, 4, 8, 16, 32, 64, 128`** *(NOT 24!)* | Powers of 2: **`1, 2, 4, 8, 16, 32, 64, 128, 256`** *(NOT 24!)* | Exact common divisors of `nxc, nyc, nzc` |
| **Time Steps (`ncycles`) & I/O** | `601` cycles; HDF5 fields every `6` cycles *(I/O heavy!)* | `201` cycles; HDF5 fields every `20` cycles *(RAM/Mover/PETSc heavy!)* | Check `ncycles` & `FieldOutputCycle` |
| **Approx. RAM (`DoubleGEM` Alert)** | Small (~hundreds of MB) | ~33.5M particles → **~6–9 GB total** (use node with $\ge 12\text{–}16\text{ GB}$ RAM for `np=1`!) | Check `ns`, `npcel*`, `NpMaxNpRatio` |

### Quick Commands to Edit `.inp` Topologies Safely

```bash
# Example: Set DoubleGEM.inp to 16 ranks in a 4x4x1 block shape
sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 4/' DoubleGEM.inp
sed -i 's/^YLEN[[:space:]]*=.*/YLEN = 4/' DoubleGEM.inp
sed -i 's/^ZLEN[[:space:]]*=.*/ZLEN = 1/' DoubleGEM.inp

# Always verify immediately before launching mpirun/srun!
grep -E '^(SaveDirName|nxc|nyc|nzc|XLEN|YLEN|ZLEN)' DoubleGEM.inp
```
> ✅ **Success Output:** Shows `SaveDirName = DoubleGEM`, `nxc = 256`, `nyc = 128`, `nzc = 1`, `XLEN = 4`, `YLEN = 4`, `ZLEN = 1`.

---

## 4. Summary of the 8 Physics-Preserving Optimization Strategies

All detailed terminal commands live in [`compilation_guide/optimisation/README.md`](compilation_guide/optimisation/README.md):

1. **Profile First (`-DPROFILING=ON` + PETSc `-log_view`):** Separates particle work vs. `KSPSolve` vs. MPI communication vs. H5hut I/O so you tune the real bottleneck.
2. **Optimised PETSc + Architecture-Tuned OpenBLAS (`petsc-opt`):** Compiles OpenBLAS natively (`USE_OPENMP=0`) and PETSc with `COPTFLAGS='-O3 -march=native -mtune=native -fno-math-errno'`.
3. **Compiler SIMD & LTO Variants:** Benchmarks IEEE-safe `-O3` builds (`opt-avx2`, `opt-native`, `opt-lto` with `-flto=auto`, plus `opt-avx512` if the Nationals cluster has AVX-512).
4. **2D Rank Topology Experiments (`XLEN × YLEN`):** Compares tall-thin (`16×1×1`) vs. block (`4×4×1`) vs. rectangular (`8×2×1`) layouts on `DoubleGEM.inp` to balance ghost-cell perimeter against Harris current-sheet particle density.
5. **Process Placement, Core Binding & NUMA Locality:** Compares packed (`--map-by core --bind-to core`) vs. memory-bandwidth-spread (`--map-by numa` / `--map-by l3cache`), always keeping `OPENBLAS_NUM_THREADS=1`.
6. **MPI Interconnect & Collective Tuning:** Forces UCX RDMA (`UCX_TLS=rc,sm,self`) on InfiniBand or pins fast Ethernet (`btl_tcp_if_include`) + collective `MPI_Allreduce` tuning.
7. **PETSc Runtime Krylov / Preconditioner Tuning:** Tests `-pc_type jacobi` / `bjacobi` and `-ksp_gmres_restart 50` at runtime without touching `GMREStol = 1E-12` in `.inp`.
8. **Fast Scratch Storage & MPI-IO Hints (`ROMIO_HINTS`):** Avoids slow `/home` NFS bottlenecks during `two_stream.inp` (`FieldOutputCycle=6`) writes.

---

## 5. End-to-End Workflow & Competition Troubleshooting

```text
  [1. Baseline Guide] ──▶ [2. Run np=1 Golden Refs] ──▶ [3. Profile (-DPROFILING=ON)]
                                                                   │
  [6. Submission .md] ◀── [5. Verify h5diff + Speedup] ◀── [4. Apply 8 Optimisations]
```

| Symptom | Root Cause | Immediate Terminal Fix |
|---|---|---|
| Immediate crash in HDF5 / H5hut at Cycle 0 | Output directory (`data` or `DoubleGEM`) does not exist | Run `grep '^SaveDirName' file.inp`, then `mkdir -p <SaveDirName>` |
| Startup MPI topology abort | `mpirun -n` ≠ `XLEN*YLEN*ZLEN` or grid doesn't divide evenly | Run `grep -E '^(n[xyz]c\|[XYZ]LEN)' file.inp` and match `-n` (use powers of 2 for `two_stream`/`DoubleGEM`) |
| Missing `libpetsc.so` / `libH5hut.so` on compute nodes | Missing `LD_LIBRARY_PATH` or build RPATH | Load `module load ecsim-deps/...` or rebuild with `-DCMAKE_BUILD_RPATH=...` |
| Poor scaling across 1 node | OpenBLAS spawning 8+ threads inside each MPI rank | Export `OPENBLAS_NUM_THREADS=1` & build OpenBLAS with `USE_OPENMP=0` |
| Energy drift or `h5diff` mismatch | Unsafe `-ffast-math` enabled or incompatible `.inp` change | Rebuild strictly without `-ffast-math` (`-fno-math-errno` only) |
