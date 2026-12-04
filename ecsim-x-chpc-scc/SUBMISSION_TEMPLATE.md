# ECsim-X Challenge — Final Submission Report Template

> **Requirement (from `ECsim/Challenge/README.md`):** Combine dependency versions/flags, all 3 scaling tables, timing methodology notes, and optimization findings into **ONE `.md` file**, accompanied by the final output files for all 3 test cases.

---

## 1. Team, Cluster Hardware & Timing Methodology

- **Cluster Name / Nodes Used:** `<e.g., 2 × Intel Xeon ... / 3 × AMD EPYC-Rome compute001..003>`
- **CPU Model & Topology:** `<Output of lscpu | grep -E 'Model name|Socket|Core|NUMA'>`
- **Interconnect & Filesystem:** `<e.g., InfiniBand HDR / Ethernet + Lustre / NFS>`
- **Timing Method Used (Identical Across Every Run):** `/usr/bin/time -p` (`real` wall-clock elapsed seconds from process launch to clean exit) cross-checked against `ECsim` stdout runtime summary.

---

## 2. Software Versions & Exact Configuration Flags

*(Challenge grants extra points for documenting exact dependency configuration flags!)*

| Component | Exact Version | Source / Module | Configuration / Build Flags Used |
|---|---|---|---|
| **ECsim-X (`CPU`)** | `<git rev-parse --short HEAD>` | `implicitPICcommunity/ECsim-X` | `-DCMAKE_BUILD_TYPE=Release -DIPIC_PETSC_SOLVER=ON -DIPIC_H5HUT_OUTPUT=ON -DH5HUT_HOME=${H5HUT_HOME} -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -funroll-loops -fno-math-errno -DNDEBUG"` |
| **GCC** | `<e.g., 15.2 / 11.4.0>` | `<System / Lmod>` | `<gcc -v summary>` |
| **OpenMPI** | `<e.g., 5.0.6 / 4.1.2>` | `<Source / Lmod>` | `--enable-static CC=gcc CXX=g++ --disable-fortran` *(or cluster flags)* |
| **CMake** | `<e.g., 3.31.8 / 3.22.1>` | `<System / Lmod>` | Standard |
| **OpenBLAS** | `<e.g., 0.3.28>` | `<Source / Lmod>` | `NO_FORTRAN=1 USE_OPENMP=0 DYNAMIC_ARCH=0 CFLAGS="-O3 -march=native -mtune=native"` |
| **HDF5** | `<e.g., 1.14.5>` | `<Source / Lmod>` | `--enable-parallel --enable-hl --enable-shared CC=mpicc CXX=mpicxx` |
| **H5hut** | `<e.g., 2.0.0rc7>` | `<Source>` | `--with-hdf5=$HDF5_HOME --enable-parallel --enable-large-indices --enable-shared --enable-static CC=mpicc CXX=mpicxx` |
| **PETSc** | `<e.g., 3.22.2>` | `<Source / Lmod>` | `--with-mpi-dir=$MPI_HOME --with-fc=0 --with-debugging=0 --with-blas-lapack-lib=$OPENBLAS_HOME/lib/libopenblas.a COPTFLAGS='-O3 -march=native -mtune=native -fno-math-errno' CXXOPTFLAGS='-O3 -march=native -mtune=native -fno-math-errno'` |

---

## 3. Profiling Breakdown & Optimization Findings

- **Baseline Profiling (`-DPROFILING=ON` + `-log_view`):**
  - *Particle Mover / Interpolation:* `<X%>`
  - *PETSc Linear Field Solve (`KSPSolve`):* `<Y%>`
  - *MPI Communication (`MPI_Allreduce` / Halo):* `<Z%>`
  - *H5hut / HDF5 Output:* `<W%>`
- **Optimizations Applied (All Physics Verified via `h5diff -p 1e-6`):**
  1. **PETSc & OpenBLAS Tuning:** Built with `-O3 -march=native` and `USE_OPENMP=0` / `OPENBLAS_NUM_THREADS=1` (gained `<X%>`).
  2. **ECsim-X Vectorization / LTO:** `<opt-native / opt-lto / opt-avx512>` (gained `<X%>`).
  3. **Rank Layout (`XLEN × YLEN × ZLEN`):** Comparing `<e.g., 16×1×1>` vs `<4×4×1>` vs `<8×2×1>` on `DoubleGEM.inp` showed `<layout>` was fastest by `<X%>`.
  4. **Binding & Placement:** `--map-by <core|numa> --bind-to core` improved memory bandwidth / reduced communication stalls by `<X%>`.
  5. **Interconnect / PETSc Runtime / Storage I/O:** `<Summary of UCX / -pc_type / scratch results>`.

---

## 4. Benchmark Results Tables

$$\text{Speedup} = \frac{T_{\text{1 rank}}}{T_{N\text{ ranks}}}, \qquad \text{Parallel Efficiency (\%)} = \frac{\text{Speedup}}{N} \times 100$$

### Test Case 1: `two_stream.inp` (`nxc=128, nyc=1, nzc=1, ncycles=601`)

| MPI Processes (Ranks) | XLEN | YLEN | ZLEN | Runtime (seconds) | Speedup | Parallel Efficiency (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | | 1.00 | 100.0% |
| 2 | 2 | 1 | 1 | | | |
| 4 | 4 | 1 | 1 | | | |
| 8 | 8 | 1 | 1 | | | |
| 16 | 16 | 1 | 1 | | | |
| 32 | 32 | 1 | 1 | | | |
| 64 | 64 | 1 | 1 | | | |

---

### Test Case 2: `DoubleGEM.inp` (`nxc=256, nyc=128, nzc=1, ncycles=201`)

| MPI Processes (Ranks) | XLEN | YLEN | ZLEN | Runtime (seconds) | Speedup | Parallel Efficiency (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | | 1.00 | 100.0% |
| 2 | 2 | 1 | 1 | | | |
| 4 | 2 | 2 | 1 | | | |
| 8 | 4 | 2 | 1 | | | |
| 8 *(alt layout)* | 8 | 1 | 1 | | | |
| 16 | 4 | 4 | 1 | | | |
| 16 *(alt layout)* | 8 | 2 | 1 | | | |
| 32 | 8 | 4 | 1 | | | |
| 64 | 8 | 8 | 1 | | | |

---

### Test Case 3: `<Case3_Filename.inp>` (`<grid & cycle summary>`)

| MPI Processes (Ranks) | XLEN | YLEN | ZLEN | Runtime (seconds) | Speedup | Parallel Efficiency (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 | | 1.00 | 100.0% |
| ... | | | | | | |

---

## 5. Verification & Submission Artifact Checklist

- [ ] `h5diff` passed against `np=1` baseline for all 3 test cases.
- [ ] All `.inp` physics settings, grid cell counts, particle counts, and `ncycles` untouched across scaling runs.
- [ ] Logs (`run_np*.log`) and final output directories (`data/`, `DoubleGEM/`, Case 3 output folder) archived and attached for submission.
