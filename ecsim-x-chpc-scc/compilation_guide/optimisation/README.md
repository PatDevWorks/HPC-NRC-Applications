# ECsim-X (`CPU` Branch) — Optimised Build, Profiling & Physics-Preserving Tuning Guide

> **Challenge:** CHPC Student Cluster Competition (SCC) Nationals — ECsim Challenge  
> **Official Challenge Repo:** [`chpc-tech-eval/scc-nationals26` (`dev/ECsim/Challenge`)](https://github.com/chpc-tech-eval/scc-nationals26/tree/dev/ECsim/Challenge)  
> **Upstream Application Repo:** [`implicitPICcommunity/ECsim-X` (`CPU` branch)](https://github.com/implicitPICcommunity/ECsim-X/tree/CPU)  
> **Prerequisite:** Complete [`../baseline/README.md`](../baseline/README.md) first so your Golden Reference runs (`baseline_two_stream_np1`, `baseline_DoubleGEM_np1`) are safely archived.  
> **Cluster Portability:** Supports **both** the CHPC Nationals Slurm + Lmod multi-node cluster AND any generic SSH/`mpirun` cluster (such as `compute001..003`).

---

## ⚠️ The Non-Negotiable Optimization Rule

Every optimization in this guide **preserves 100% of the physics**:
1. **NEVER** modify grid dimensions (`nxc`, `nyc`, `nzc`), particle counts (`npcelx/y/z`), `ncycles`, `dt`, `th`, `Smooth`, `GMREStol`, or output intervals in the `.inp` file.
2. **NEVER** use `-ffast-math` or `-Ofast` on `ECsim-X` or `PETSc` (these break IEEE 754 associativity in the GMRES field solve and particle energy conservation). Instead use **IEEE-safe** `-O3 -march=native -mtune=native -fno-math-errno`.
3. **ALWAYS** verify every optimized run against the Golden Reference outputs using Section 10 before putting its runtime into your final report!

---

## Overview of the 8 Physics-Preserving Optimization Strategies

| Strategy | Bottleneck Targeted | Core Technique | Physics Impact |
|---|---|---|---|
| **1. Profile First** | Unknown bottleneck | `-DPROFILING=ON` stage breakdown + PETSc `-log_view` | Zero (Diagnostic only) |
| **2. Tune PETSc + OpenBLAS** | Slow field linear solve & BLAS overhead | Rebuild OpenBLAS (`TARGET=ZEN` / host native, `USE_OPENMP=0`) + PETSc with `-O3 -march=native -mtune=native` | Safe (`-fno-math-errno`) |
| **3. Compiler SIMD & LTO** | Particle Mover, Mass Matrix & vector loops | `opt-native`, `opt-avx2`, `opt-avx512` (if Xeon AVX-512), `opt-lto` (`-flto=auto`) | Safe (`-fno-math-errno`) |
| **4. 2D Rank Topology** | High MPI boundary exchange & particle stragglers | Test slab vs. block `XLEN × YLEN × ZLEN` layouts at fixed rank counts on `DoubleGEM.inp` | Zero (Exact math equivalence) |
| **5. Placement, Binding & NUMA** | OS thread migration & cross-socket latency | `--map-by core --bind-to core`, `ppr` per NUMA/L3 cache, `OPENBLAS_NUM_THREADS=1`, Slurm `--cpu-bind=cores` | Zero |
| **6. MPI & Collective Tuning** | `MPI_Allreduce` & halo latency in PETSc GMRES | UCX / InfiniBand (`ibstat`), Ethernet NIC selection (`btl_tcp_if_include`), `coll_tuned` algorithms | Zero |
| **7. PETSc Runtime Solver Tuning** | Slow GMRES iterations / restarts | `.petscrc` / runtime flags (`-ksp_gmres_restart`, `-pc_type`) **without changing `GMREStol`** | Must pass `h5diff` / energy tolerance! |
| **8. Fast Storage & MPI-IO** | Slow `/home` NFS disk writes (`FieldOutputCycle=6`) | Stage run in `/scratch` / Lustre / BeeGFS / node NVMe + `ROMIO_HINTS` collective buffering | Zero |

---

## 1. Restore Portable Workspace Variables

In your terminal on the head/login node:

```bash
export ECSIM_ROOT="${ECSIM_ROOT:-$HOME/ecsim-x}"
export ECSIM_SRC="$ECSIM_ROOT/ECsim-X"
export DEPS_SRC="$ECSIM_ROOT/deps-src"
export DEPS_DIR="$ECSIM_ROOT/dependencies"
export MODULE_DIR="$ECSIM_ROOT/modulefiles"
export BUILDS_DIR="$ECSIM_ROOT/builds"
export RUNS_DIR="$ECSIM_ROOT/runs"
export LOGS_DIR="$ECSIM_ROOT/logs"
export BUILD_JOBS="$(nproc)"

# Reuse the SAME compiler & MPI stack you built in baseline
export BASE_CC="${BASE_CC:-$(which gcc)}"
export BASE_CXX="${BASE_CXX:-$(which g++)}"
export MPI_HOME="${MPI_HOME:-$DEPS_DIR/openmpi}"
export HDF5_HOME="${HDF5_HOME:-$DEPS_DIR/hdf5}"
export H5HUT_HOME="${H5HUT_HOME:-$DEPS_DIR/h5hut}"

export PATH="$MPI_HOME/bin:$HDF5_HOME/bin:$PATH"
lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA|L3'
```
> ✅ **Success Indicator:** Prints your CPU topology and confirms `$ECSIM_SRC` and `$DEPS_DIR` exist.

---

## 2. Strategy 1 — Profile First (`-DPROFILING=ON` + PETSc `-log_view`)

Never guess where time goes. Run your already-built **`baseline-profile/ECsim`** (`-DPROFILING=ON`) with PETSc's `-log_view` flag on both test cases (`np=4` or `np=8`):

```bash
export BUILD_PROF="$BUILDS_DIR/baseline-profile"

# 1A. Profile two_stream.inp at np=8
export PROF_TS="$RUNS_DIR/profile_two_stream_np8"
rm -rf "$PROF_TS" && mkdir -p "$PROF_TS/data"
cp "$ECSIM_SRC/inputfiles/two_stream.inp" "$PROF_TS/"
cd "$PROF_TS"
sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 8/' two_stream.inp

mpirun -n 8 --map-by core --bind-to core \
  "$BUILD_PROF/ECsim" two_stream.inp -log_view 2>&1 | tee profile_ts_np8.log
```

```bash
# 1B. Profile DoubleGEM.inp at np=8 (default XLEN=8 in repo)
export PROF_DG="$RUNS_DIR/profile_DoubleGEM_np8"
rm -rf "$PROF_DG" && mkdir -p "$PROF_DG/DoubleGEM"
cp "$ECSIM_SRC/inputfiles/DoubleGEM.inp" "$PROF_DG/"
cd "$PROF_DG"

mpirun -n 8 --map-by core --bind-to core \
  "$BUILD_PROF/ECsim" DoubleGEM.inp -log_view 2>&1 | tee profile_dg_np8.log
```

**Inspect where the time went immediately:**
```bash
echo "=== ECsim Stage Timings & PETSc KSPSolve / VecNorm / MPI Summary ==="
grep -iE 'time|mover|field|moment|particle|hdf5|h5hut|KSPSolve|PCApply|VecTDot|VecNorm' \
  "$PROF_TS/profile_ts_np8.log" | tail -n 35
```
> ✅ **Success Indicator:** You see exact percentages/seconds for:
> - **Particle Mover / Interpolation** → Prioritize **Strategy 3 (AVX2/AVX-512 Vectorization + LTO)** and **Strategy 4 (Load-balanced `XLEN×YLEN`)**.
> - **`KSPSolve` / PETSc Field Solve** → Prioritize **Strategy 2 (Tuned PETSc + OpenBLAS)** and **Strategy 7 (PETSc Solver Tuning)**.
> - **`VecTDot` / `VecNorm` / `MPI_Allreduce` / Halo Comm** → Prioritize **Strategy 4 (Square vs. Slab `XLEN×YLEN`)**, **Strategy 5 (Binding/NUMA)**, and **Strategy 6 (UCX/InfiniBand)**.
> - **HDF5 / H5hut Write** → Prioritize **Strategy 8 (Fast Scratch/NVMe + ROMIO MPI-IO hints)**.

---

## 3. Strategy 2 — Optimised PETSc & Architecture-Tuned OpenBLAS

Notice the exact configure flags recommended in `ECsim-X/README.md`:
> `PETSc: --with-mpi-dir=$MPI_HOME --with-fc=0 --with-debugging=0 --with-blas-lapack-lib=$OPENBLAS_HOME/lib/libopenblas.a COPTFLAGS='-O3 -march=native -mtune=native' CXXOPTFLAGS='-O3 -march=native -mtune=native'`

### 3.1 Build Optimised OpenBLAS (`$DEPS_DIR/openblas-opt`)

Check what target `gcc -march=native` resolves to, and compile OpenBLAS natively for your exact compute CPU (`USE_OPENMP=0` so MPI ranks never fight over threads):

```bash
export OPENBLAS_OPT="$DEPS_DIR/openblas-opt"
export OPENBLAS_VER="${OPENBLAS_VER:-0.3.28}"

# Inspect host CPU target before building OpenBLAS
gcc -march=native -Q --help=target 2>/dev/null | grep -E 'march=|mtune=' | head -n 4

cd "$DEPS_SRC/OpenBLAS-${OPENBLAS_VER}"
make clean >/dev/null 2>&1 || true

# DYNAMIC_ARCH=0 compiles native kernels strictly for the current cluster CPU (fastest!)
# If your headnode CPU differs from compute nodes, pass TARGET=ZEN (EPYC) or TARGET=SAPPHIRERAPIDS
make -j "$BUILD_JOBS" CC="$BASE_CC" NO_FORTRAN=1 USE_OPENMP=0 DYNAMIC_ARCH=0 \
  CFLAGS="-O3 -march=native -mtune=native" \
  2>&1 | tee "$LOGS_DIR/build-openblas-opt.log"

make PREFIX="$OPENBLAS_OPT" NO_FORTRAN=1 install
ls -lh "$OPENBLAS_OPT/lib/libopenblas.a" "$OPENBLAS_OPT/lib/libopenblas.so"
```
> ✅ **Success Output:** `$OPENBLAS_OPT/lib/libopenblas.a` and `.so` built natively for your host architecture.

### 3.2 Build Optimised PETSc (`$DEPS_DIR/petsc-opt`)

> **Important Multi-Node Check:** If your headnode has **different** CPU instructions than your compute nodes (for example, headnode lacks AVX-512 while compute nodes have AVX-512), run this PETSc/ECsim compile step **inside an interactive compute-node shell** (`srun --pty bash` on Slurm or `ssh compute001` on direct-SSH clusters) so `-march=native` targets the **compute nodes**!

```bash
export PETSC_OPT="$DEPS_DIR/petsc-opt"
export PETSC_VER="${PETSC_VER:-3.22.2}"

cd "$DEPS_SRC/petsc-${PETSC_VER}"
rm -rf arch-linux-c-opt

./configure \
  --prefix="$PETSC_OPT" \
  --with-mpi-dir="$MPI_HOME" \
  --with-fc=0 \
  --with-debugging=0 \
  --with-blas-lapack-lib="$OPENBLAS_OPT/lib/libopenblas.a" \
  COPTFLAGS='-O3 -march=native -mtune=native -fno-math-errno' \
  CXXOPTFLAGS='-O3 -march=native -mtune=native -fno-math-errno' \
  2>&1 | tee "$LOGS_DIR/configure-petsc-opt.log"

make PETSC_DIR="$PWD" PETSC_ARCH=arch-linux-c-opt -j "$BUILD_JOBS" all \
  2>&1 | tee "$LOGS_DIR/build-petsc-opt.log"
make PETSC_DIR="$PWD" PETSC_ARCH=arch-linux-c-opt install

# Verify PETSc-Opt
make PETSC_DIR="$PETSC_OPT" PETSC_ARCH="" check
```
> ✅ **Success Output:** `make check` runs C/C++ PETSc tests with `0` errors.

### 3.3 Create & Load Lmod Modulefile `ecsim-deps/optimised.lua`

```bash
cat > "$MODULE_DIR/ecsim-deps/optimised.lua" <<EOF
help([[ECsim-X Optimised Dependency Stack: Native OpenBLAS + Native -O3 PETSc + Parallel HDF5 + H5hut]])
whatis("Name: ECsim-X Optimised Dependencies")
whatis("Version: optimised-native")

family("ecsim_deps")

local mpi  = "${MPI_HOME}"
local blas = "${OPENBLAS_OPT}"
local hdf5 = "${HDF5_HOME}"
local h5h  = "${H5HUT_HOME}"
local pet  = "${PETSC_OPT}"

setenv("MPI_HOME",             mpi)
setenv("OPENBLAS_HOME",        blas)
setenv("HDF5_HOME",            hdf5)
setenv("HDF5_ROOT",            hdf5)
setenv("H5HUT_HOME",           h5h)
setenv("H5HUT_DIR",            h5h)
setenv("PETSC_DIR",            pet)
setenv("PETSC_ARCH",           "")
setenv("OPENBLAS_NUM_THREADS", "1")
setenv("OMP_NUM_THREADS",      "1")

prepend_path("PATH",              pathJoin(mpi,  "bin"))
prepend_path("PATH",              pathJoin(hdf5, "bin"))
prepend_path("LD_LIBRARY_PATH",   pathJoin(mpi,  "lib"))
prepend_path("LD_LIBRARY_PATH",   pathJoin(blas, "lib"))
prepend_path("LD_LIBRARY_PATH",   pathJoin(hdf5, "lib"))
prepend_path("LD_LIBRARY_PATH",   pathJoin(h5h,  "lib"))
prepend_path("LD_LIBRARY_PATH",   pathJoin(pet,  "lib"))
prepend_path("PKG_CONFIG_PATH",   pathJoin(pet,  "lib/pkgconfig"))
prepend_path("PKG_CONFIG_PATH",   pathJoin(hdf5, "lib/pkgconfig"))
prepend_path("CMAKE_PREFIX_PATH", pet)
prepend_path("CMAKE_PREFIX_PATH", hdf5)
prepend_path("CMAKE_PREFIX_PATH", h5h)
EOF

if type module >/dev/null 2>&1; then
    module use "$MODULE_DIR"
    module load ecsim-deps/optimised
    module list
else
    export OPENBLAS_HOME="$OPENBLAS_OPT" PETSC_DIR="$PETSC_OPT" PETSC_ARCH=""
    export HDF5_ROOT="$HDF5_HOME" H5HUT_DIR="$H5HUT_HOME"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export LD_LIBRARY_PATH="$PETSC_DIR/lib:$H5HUT_HOME/lib:$HDF5_HOME/lib:$OPENBLAS_HOME/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
    export CMAKE_PREFIX_PATH="$PETSC_DIR:$HDF5_HOME:$H5HUT_HOME"
fi
```
> ✅ **Success Indicator:** `PETSC_DIR` points to `$DEPS_DIR/petsc-opt` and `OPENBLAS_HOME` points to `$DEPS_DIR/openblas-opt`.

---

## 4. Strategy 3 — Optimised Compiler Variants (`opt-avx2`, `opt-native`, `opt-avx512`, `opt-lto`)

Every variant links cleanly against `$PETSC_OPT` and `$OPENBLAS_OPT` with `-DPROFILING=OFF` (no instrumentation overhead) and IEEE-safe vectorization.

### Variant A: `opt-avx2` (Portable Explicit 256-bit AVX2 + FMA — Works on Both Practice `znver2` & Nationals)

```bash
export BUILD_AVX2="$BUILDS_DIR/opt-avx2"
rm -rf "$BUILD_AVX2" && mkdir -p "$BUILD_AVX2"
cd "$BUILD_AVX2"

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_C_FLAGS="-O3 -mavx2 -mfma -mbmi2 -mf16c -funroll-loops -fno-math-errno -DNDEBUG" \
  -DCMAKE_CXX_FLAGS="-O3 -mavx2 -mfma -mbmi2 -mf16c -funroll-loops -fno-math-errno -DNDEBUG" \
  -DCMAKE_BUILD_RPATH="$PETSC_OPT/lib;$H5HUT_HOME/lib;$HDF5_HOME/lib;$OPENBLAS_OPT/lib;$MPI_HOME/lib" \
  -DIPIC_PETSC_SOLVER=ON \
  -DIPIC_H5HUT_OUTPUT=ON \
  -DH5HUT_HOME="$H5HUT_HOME" \
  -DPROFILING=OFF \
  "$ECSIM_SRC" 2>&1 | tee "$LOGS_DIR/cmake-opt-avx2.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-opt-avx2.log"
```

### Variant B: `opt-native` (Host CPU Native Instruction Scheduling: `znver2`, `znver4`, or Xeon)

```bash
export BUILD_NAT="$BUILDS_DIR/opt-native"
rm -rf "$BUILD_NAT" && mkdir -p "$BUILD_NAT"
cd "$BUILD_NAT"

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native -funroll-loops -fno-math-errno -DNDEBUG" \
  -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -funroll-loops -fno-math-errno -DNDEBUG" \
  -DCMAKE_BUILD_RPATH="$PETSC_OPT/lib;$H5HUT_HOME/lib;$HDF5_HOME/lib;$OPENBLAS_OPT/lib;$MPI_HOME/lib" \
  -DIPIC_PETSC_SOLVER=ON \
  -DIPIC_H5HUT_OUTPUT=ON \
  -DH5HUT_HOME="$H5HUT_HOME" \
  -DPROFILING=OFF \
  "$ECSIM_SRC" 2>&1 | tee "$LOGS_DIR/cmake-opt-native.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-opt-native.log"
```

### Variant C: `opt-lto` (Native + Interprocedural Link-Time Optimization `-flto=auto`)

LTO lets GCC inline hot particle-to-grid spline loops across `.cpp` translation units inside `ECsimlib`:

```bash
export BUILD_LTO="$BUILDS_DIR/opt-lto"
rm -rf "$BUILD_LTO" && mkdir -p "$BUILD_LTO"
cd "$BUILD_LTO"

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native -flto=auto -funroll-loops -fno-math-errno -DNDEBUG" \
  -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -flto=auto -funroll-loops -fno-math-errno -DNDEBUG" \
  -DCMAKE_EXE_LINKER_FLAGS="-flto=auto" \
  -DCMAKE_SHARED_LINKER_FLAGS="-flto=auto" \
  -DCMAKE_BUILD_RPATH="$PETSC_OPT/lib;$H5HUT_HOME/lib;$HDF5_HOME/lib;$OPENBLAS_OPT/lib;$MPI_HOME/lib" \
  -DIPIC_PETSC_SOLVER=ON \
  -DIPIC_H5HUT_OUTPUT=ON \
  -DH5HUT_HOME="$H5HUT_HOME" \
  -DPROFILING=OFF \
  "$ECSIM_SRC" 2>&1 | tee "$LOGS_DIR/cmake-opt-lto.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-opt-lto.log"
```

### Variant D *(CHPC Nationals Xeon / Zen 4 Only — Skip if `avx512f` Not Present)*: `opt-avx512`

Check first if your compute CPU supports AVX-512 (`grep -q avx512f /proc/cpuinfo && echo HAS_AVX512`). If yes, add `-mprefer-vector-width=512`:

```bash
if grep -q avx512f /proc/cpuinfo; then
    export BUILD_512="$BUILDS_DIR/opt-avx512"
    rm -rf "$BUILD_512" && mkdir -p "$BUILD_512"
    cd "$BUILD_512"
    cmake \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_C_FLAGS="-O3 -march=native -mtune=native -mprefer-vector-width=512 -funroll-loops -fno-math-errno -DNDEBUG" \
      -DCMAKE_CXX_FLAGS="-O3 -march=native -mtune=native -mprefer-vector-width=512 -funroll-loops -fno-math-errno -DNDEBUG" \
      -DCMAKE_BUILD_RPATH="$PETSC_OPT/lib;$H5HUT_HOME/lib;$HDF5_HOME/lib;$OPENBLAS_OPT/lib;$MPI_HOME/lib" \
      -DIPIC_PETSC_SOLVER=ON -DIPIC_H5HUT_OUTPUT=ON -DH5HUT_HOME="$H5HUT_HOME" -DPROFILING=OFF \
      "$ECSIM_SRC" && make -j "$BUILD_JOBS"
else
    echo "CPU does not have AVX-512 (using opt-native / opt-avx2 / opt-lto)"
fi
```

### Verify Emitted SIMD Vector Instructions & Libraries Across All Builds

```bash
for b in baseline-o2 opt-avx2 opt-native opt-lto opt-avx512; do
    BIN="$BUILDS_DIR/$b/ECsim"
    [ -x "$BIN" ] || continue
    echo "===== $b ====="
    ldd "$BIN" | grep 'not found' || echo "  Shared libs: ALL RESOLVED"
    printf "  256-bit YMM ops : %s\n" "$(objdump -d "$BIN" | grep -c 'ymm' || true)"
    printf "  512-bit ZMM ops : %s\n" "$(objdump -d "$BIN" | grep -c 'zmm' || true)"
    printf "  FMA (vfmadd)    : %s\n" "$(objdump -d "$BIN" | grep -c 'vfmadd' || true)"
done
```
> ✅ **Success Indicator:** Optimised builds emit dramatically more `ymm` / `zmm` and `vfmadd` instructions than `baseline-o2` while showing `ALL RESOLVED` shared libraries. *(Benchmark `opt-avx2`, `opt-native`, `opt-lto`, and `opt-avx512` at a fixed rank count like `np=8` and pick whichever achieves the lowest wall-clock time!)*

---

## 5. Strategy 4 — 2D Rank Topology Tuning (`XLEN × YLEN × ZLEN`)

Why does shape matter at the **same** rank count `np`?
- **Ghost-cell / halo communication cost:** For `nxc=256, nyc=128` (`DoubleGEM.inp`) at `np=16`:
  - **Slab `16 × 1 × 1`:** Each rank owns a tall thin slice of `16 × 128` cells (perimeter = $2 \times 128 = 256$ halo faces).
  - **Square `4 × 4 × 1`:** Each rank owns a square patch of `64 × 32` cells (perimeter = $2 \times (64 + 32) = 192$ halo faces — **25% less halo communication!**).
- **Load Balance Trade-off in `DoubleGEM.inp`:** Magnetic reconnection forms dense plasma islands along two horizontal current sheets (`y = Ly/4` and `y = 3*Ly/4`). Splitting `YLEN > 1` can cause ranks touching the current sheet to hold more particles than lobe ranks, whereas `XLEN > YLEN` balances current sheets cleanly! **Test all shapes systematically** to find the fastest layout on your cluster:

### Run Topology Sweep on `DoubleGEM.inp` at `np=16` (Adjust `16` → `8` or `32` for Your Cluster Size)

```bash
export BEST_BIN="$BUILDS_DIR/opt-native/ECsim"   # Replace with fastest build from Strategy 3

# Example at np=16 (Valid DoubleGEM shapes dividing 256x128: 16x1x1, 8x2x1, 4x4x1, 2x8x1)
for layout in "16 1 1" "8 2 1" "4 4 1" "2 8 1"; do
    set -- $layout
    XL=$1; YL=$2; ZL=$3
    TAG="opt_dg_np16_${XL}x${YL}x${ZL}"
    RDIR="$RUNS_DIR/$TAG"
    rm -rf "$RDIR" && mkdir -p "$RDIR/DoubleGEM"
    cp "$ECSIM_SRC/inputfiles/DoubleGEM.inp" "$RDIR/"
    cd "$RDIR"
    sed -i "s/^XLEN[[:space:]]*=.*/XLEN = $XL/" DoubleGEM.inp
    sed -i "s/^YLEN[[:space:]]*=.*/YLEN = $YL/" DoubleGEM.inp
    sed -i "s/^ZLEN[[:space:]]*=.*/ZLEN = $ZL/" DoubleGEM.inp

    echo "===== Running DoubleGEM Layout ${XL}x${YL}x${ZL} ====="
    /usr/bin/time -p mpirun -n 16 --map-by core --bind-to core \
      "$BEST_BIN" DoubleGEM.inp 2>&1 | tee "run_${TAG}.log"
done

echo "===== TOPOLOGY COMPARISON (np=16) ====="
grep '^real ' "$RUNS_DIR"/opt_dg_np16_*/run_opt_dg_np16_*.log
```

**Valid `DoubleGEM.inp` Topologies to Record in Your Competition Scaling Table:**
- **`np = 1`:** `1×1×1`
- **`np = 2`:** `2×1×1` vs `1×2×1`
- **`np = 4`:** `4×1×1` vs `2×2×1`
- **`np = 8`:** `8×1×1` vs `4×2×1` vs `2×4×1`
- **`np = 16`:** `16×1×1` vs `8×2×1` vs `4×4×1`
- **`np = 32`:** `32×1×1` vs `16×2×1` vs `8×4×1` vs `4×8×1`
- **`np = 64`:** `16×4×1` vs `8×8×1` vs `32×2×1`
- **`np = 128`:** `32×4×1` vs `16×8×1`

> ✅ **Success Indicator:** Prints side-by-side `real` runtimes showing which `XLEN × YLEN` shape gives the fastest execution at fixed `np`.

---

## 6. Strategy 5 — MPI Placement, Core Binding & NUMA / Socket Locality

Even with the best binary, poor OS rank placement ruins memory bandwidth and `MPI_Allreduce` speed.

### 6.1 Inspect Your Node Cache & NUMA Domains First

```bash
lstopo-no-graphics --of console 2>/dev/null || lscpu | grep -E 'Socket|NUMA|L3|CPU\(s\):'
```

### 6.2 Compare Placement Policies at Fixed Rank Count (e.g., `np=16` Across Nodes)

- **Spread vs. Pack Across Nodes:**
  - Packing ranks onto fewer nodes minimizes slow inter-node network hops (`--map-by slot` / `--map-by core`), BUT can saturate per-node memory bandwidth!
  - Spreading ranks evenly across sockets/NUMA domains (`--map-by ppr:1:numa --bind-to core` or `--map-by numa --bind-to core` or `--map-by l3cache --bind-to core`) maximizes aggregate memory bandwidth per rank (especially huge for `DoubleGEM`'s 27-point Mass Matrix!).

Run both and compare `real` time:

```bash
export BEST_BIN="$BUILDS_DIR/opt-native/ECsim"

# Policy 1: Core-packed binding
R1="$RUNS_DIR/place_packed"
rm -rf "$R1" && mkdir -p "$R1/DoubleGEM"
cp "$ECSIM_SRC/inputfiles/DoubleGEM.inp" "$R1/"
sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 8/; s/^YLEN[[:space:]]*=.*/YLEN = 2/' "$R1/DoubleGEM.inp"
(cd "$R1" && OPENBLAS_NUM_THREADS=1 /usr/bin/time -p mpirun -n 16 --map-by core --bind-to core --report-bindings "$BEST_BIN" DoubleGEM.inp 2>&1 | tee run.log)

# Policy 2: NUMA-balanced placement (balances memory controllers across sockets/CCDs!)
R2="$RUNS_DIR/place_numa"
rm -rf "$R2" && mkdir -p "$R2/DoubleGEM"
cp "$ECSIM_SRC/inputfiles/DoubleGEM.inp" "$R2/"
sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 8/; s/^YLEN[[:space:]]*=.*/YLEN = 2/' "$R2/DoubleGEM.inp"
(cd "$R2" && OPENBLAS_NUM_THREADS=1 /usr/bin/time -p mpirun -n 16 --map-by numa --bind-to core --report-bindings "$BEST_BIN" DoubleGEM.inp 2>&1 | tee run.log)

grep '^real ' "$R1/run.log" "$R2/run.log"
```

### Portable Slurm Batch Template for CHPC Nationals (`sbatch`)

When running on Slurm at Nationals, test `--distribution=block:block` (packed) vs `--distribution=cyclic:cyclic` (bandwidth-spread) with `--cpu-bind=cores`:

```bash
cat > "$ECSIM_ROOT/run_nationals_slurm.sub" <<EOF
#!/bin/bash
#SBATCH --job-name=ecsim-opt
#SBATCH --nodes=2
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=32
#SBATCH --cpu-bind=cores
#SBATCH --distribution=block:block
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out

module purge
module use ${MODULE_DIR}
module load ecsim-deps/optimised

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cd "${RUNS_DIR}/nationals_dg_np64"
mkdir -p DoubleGEM

/usr/bin/time -p srun --cpu-bind=cores "${BUILDS_DIR}/opt-native/ECsim" DoubleGEM.inp 2>&1 | tee run_np64.log
EOF
```
> ✅ **Success Indicator:** `--report-bindings` shows every MPI rank pinned 1-to-1 to a dedicated physical core with zero hyperthread collisions.

---

## 7. Strategy 6 — MPI Network Transport & Collective Tuning (UCX / InfiniBand vs. Ethernet)

PETSc's GMRES solver runs `MPI_Allreduce` every iteration. On multi-node clusters:

### Check Your Available Interconnect

```bash
ibstat 2>/dev/null || ibv_devices 2>/dev/null || echo "No InfiniBand RDMA device (using TCP/Ethernet)"
ucx_info -d 2>/dev/null | grep -E 'Transport:|Device:' | head -n 16 || true
ip -br addr
```

- **If InfiniBand / RoCE RDMA exists (CHPC Nationals):** Ensure OpenMPI uses UCX RDMA instead of falling back to slow TCP:
  ```bash
  export OMPI_MCA_pml=ucx
  export UCX_TLS=rc,sm,self
  ```
- **If Ethernet / VM Network exists (Practice cluster `compute001..003`):** Pin OpenMPI strictly to the fast cluster subnet interface (avoid Docker/ZeroTier virtual interfaces!) and enable tuned collectives:
  ```bash
  # Find fast cluster NIC via 'ip -br addr' (e.g., ens3, eth0, enp1s0)
  export OMPI_MCA_btl_tcp_if_include=ens3   # Replace 'ens3' with your cluster LAN NIC
  export OMPI_MCA_coll_tuned_use_dynamic_rules=1
  export OMPI_MCA_coll_tuned_allreduce_algorithm=3  # Recursive Doubling / Rabenseifner test
  ```
> ✅ **Success Indicator:** Confirm zero OpenMPI fallback warnings in `run_*.log` and compare `MPI_Allreduce` time in `-log_view`.

---

## 8. Strategy 7 — Physics-Preserving PETSc Runtime Tuning

Because `ECsim-X` calls PETSc (`KSP`), you can test **runtime PETSc solver/preconditioner options** via command-line flags without recompiling or altering `GMREStol = 1E-12` in `.inp`!

> **Safety Check:** Faster Krylov convergence changes **how** the linear system reaches `GMREStol = 1E-12`, NOT the tolerance or equations—**but always verify against Golden Reference (`Section 10`)**!

Run a quick controlled comparison on `DoubleGEM.inp` (`np=8` or `np=16`):

```bash
export BEST_BIN="$BUILDS_DIR/opt-native/ECsim"

# Default PETSc KSP/PC vs Jacobi + larger GMRES restart + Modified Gram-Schmidt
for tag in "default" "jacobi_r50" "bjacobi_r50"; do
    RDIR="$RUNS_DIR/petsc_tune_${tag}"
    rm -rf "$RDIR" && mkdir -p "$RDIR/DoubleGEM"
    cp "$ECSIM_SRC/inputfiles/DoubleGEM.inp" "$RDIR/"
    cd "$RDIR"

    case "$tag" in
        default)     PETSC_OPTS="" ;;
        jacobi_r50)  PETSC_OPTS="-pc_type jacobi -ksp_gmres_restart 50" ;;
        bjacobi_r50) PETSC_OPTS="-pc_type bjacobi -ksp_gmres_restart 50" ;;
    esac

    echo "===== PETSc Test: $tag ($PETSC_OPTS) ====="
    /usr/bin/time -p mpirun -n 8 --map-by core --bind-to core \
      "$BEST_BIN" DoubleGEM.inp $PETSC_OPTS -ksp_converged_reason 2>&1 | tee "run_${tag}.log"
done

grep '^real ' "$RUNS_DIR"/petsc_tune_*/run_*.log
```
> ✅ **Success Output:** Shows iteration counts (`Linear solve converged due to CONVERGED_RTOL iterations N`) and `real` wall-clock time for each PETSc preconditioner option. Keep whichever converges fastest AND passes Section 10 output verification!

---

## 9. Strategy 8 — Fast Storage Staging & Parallel HDF5 / ROMIO I/O Hints

Remember: `two_stream.inp` writes HDF5 output every **6 cycles** across 601 cycles (`100` field dumps!). If `$RUNS_DIR` sits on slow `/home` NFS, H5hut disk writes can dominate runtime!

1. **Test on fast scratch / parallel filesystem (or node-local NVMe if single-node):**
   If Nationals provides `/scratch` (Lustre/BeeGFS) or `/tmp` (NVMe on 1-node `np=1..8`), stage your working directory there:
   ```bash
   export FAST_RUN="/scratch/$USER/ecsim_fast_ts"   # Fallback: /tmp/ecsim_fast_ts on 1 node
   mkdir -p "$FAST_RUN/data"
   cp "$ECSIM_SRC/inputfiles/two_stream.inp" "$FAST_RUN/"
   sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 8/' "$FAST_RUN/two_stream.inp"
   (cd "$FAST_RUN" && /usr/bin/time -p mpirun -n 8 --bind-to core "$BUILDS_DIR/opt-native/ECsim" two_stream.inp 2>&1 | tee run_fast_io.log)
   ```
2. **Test ROMIO MPI-IO Collective Buffering Hints:**
   ```bash
   cat > "$ECSIM_ROOT/romio_hints.txt" <<'EOF'
romio_cb_write enable
romio_ds_write disable
cb_buffer_size 16777216
EOF
   export ROMIO_HINTS="$ECSIM_ROOT/romio_hints.txt"
   ```
> ✅ **Success Indicator:** Noticeably shorter total `real` time and reduced HDF5 stage time in `-DPROFILING=ON` runs without touching `FieldOutputCycle`.

---

## 10. Mandatory Verification: Physics Equivalence & Speedup Calculator

**Before putting ANY optimized timing in your Challenge submission `.md` file**, run these two verification checks against your locked Golden Reference (`baseline_two_stream_np1` and `baseline_DoubleGEM_np1`).

### 10.1 Verify HDF5 Physics Match (`h5diff` / Tolerance Check)

```bash
export PATH="$HDF5_HOME/bin:$PATH"

# Compare final field output from two_stream (Cycle 600) against Baseline np=1
BASE_H5="$(ls "$RUNS_DIR/baseline_two_stream_np1/data/"*600*.h5 2>/dev/null | head -n 1)"
OPT_H5="$(ls "$RUNS_DIR/opt_ts_best/data/"*600*.h5 2>/dev/null | head -n 1)"

echo "Comparing Baseline: $BASE_H5"
echo "Against Optimised : $OPT_H5"
"$HDF5_HOME/bin/h5diff" -p 1e-6 "$BASE_H5" "$OPT_H5" && echo "STATUS: PASS (All 3D/1D HDF5 Datasets Within 1e-6 Tolerance!)"
```

*(Also compare energy/conservation stdout metrics across cycles between `run_np1.log` and your fastest `run_*.log`!)*

```bash
diff -u \
  <(grep -iE 'Tot\. Energy|Total Energy' "$RUNS_DIR/baseline_two_stream_np1/run_np1.log" | tail -n 5) \
  <(grep -iE 'Tot\. Energy|Total Energy' "$RUNS_DIR/opt_ts_best/run.log" | tail -n 5) || true
```
> ✅ **Success Output:** `h5diff` finishes with exit code `0` and prints `STATUS: PASS (All 3D/1D HDF5 Datasets Within 1e-6 Tolerance!)`.

---

### 10.2 Compute Exact Speedup & Parallel Efficiency for Submission Tables

Use this one-liner to automatically compute **Speedup** ($T_1 / T_N$) and **Parallel Efficiency (%)** ($\frac{\text{Speedup}}{N} \times 100$) directly from your `/usr/bin/time -p` logs:

```bash
python3 -c '
t1 = float(input("Enter Baseline np=1 runtime (seconds): "))
while True:
    line = input("Enter [ranks XLEN YLEN ZLEN runtime_sec] (or blank to quit): ").strip()
    if not line: break
    r, x, y, z, tn = line.split()
    r, tn = int(r), float(tn)
    sp = t1 / tn
    eff = (sp / r) * 100.0
    print(f"| {r} | {x} | {y} | {z} | {tn:.3f} | {sp:.2f} | {eff:.1f}% |")
'
```
> ✅ **Success Output:** Outputs exact markdown table rows ready to paste into [`../../SUBMISSION_TEMPLATE.md`](../../SUBMISSION_TEMPLATE.md).
