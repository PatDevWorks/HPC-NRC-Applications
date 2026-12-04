# ECsim-X (`CPU` Branch) — Baseline Build, Dependencies, Lmod & Golden Reference Guide

> **Challenge:** CHPC Student Cluster Competition (SCC) Nationals — ECsim Challenge  
> **Official Challenge Repo:** [`chpc-tech-eval/scc-nationals26` (`dev/ECsim/Challenge`)](https://github.com/chpc-tech-eval/scc-nationals26/tree/dev/ECsim/Challenge)  
> **Upstream Application Repo:** [`implicitPICcommunity/ECsim-X` (`CPU` branch)](https://github.com/implicitPICcommunity/ECsim-X/tree/CPU)  
> **Build Variants:** `baseline-o2` (`-O2 -g -fno-fast-math`, PETSc + H5hut ON) and `baseline-profile` (same flags + `-DPROFILING=ON` for stage breakdown)  
> **Cluster Portability:** Tailored for the **CHPC Nationals multi-node cluster** (Slurm + Lmod + dual-socket Intel Xeon / AMD EPYC + shared storage) AND **100% flexible for any Linux HPC cluster** (including your 3-node AMD EPYC-Rome practice cluster `headnode` + `compute001..003`).

---

## How to Use This Guide

Every command block below is designed to be **copied and run manually** in your cluster terminal. Immediately after each step, run the verification command and check the **`✅ Success Output:`** or **`✅ Success Indicator:`** before moving on.

**Golden Rule of the ECsim Challenge:**
> Build **one clean working baseline first**, run `two_stream.inp` (`np=1` and `np=4`) and `DoubleGEM.inp` (`np=1`), lock your **Golden Reference outputs**, and **only then** apply the strategies in [`../optimisation/README.md`](../optimisation/README.md). Every optimization you make later **must match** the baseline physics and outputs!

---

## Table of Contents

1. [Cluster-Flexible Environment Setup (Run First)](#1-cluster-flexible-environment-setup-run-first)
2. [Inspect Your Cluster Hardware, OS & Compute Nodes](#2-inspect-your-cluster-hardware-os--compute-nodes)
3. [Dependency Setup: Choose Lmod Pre-Installed Modules OR Build from Source](#3-dependency-setup-choose-lmod-pre-installed-modules-or-build-from-source)
   - [Option A: Use Pre-Installed Cluster Lmod Modules](#option-a-use-pre-installed-cluster-lmod-modules-fastest-if-available)
   - [Option B: Build the Proven Dependency Stack from Source](#option-b-build-the-proven-dependency-stack-from-source-ecsim_rootdependencies)
4. [Configure Portable Lmod `.lua` Modulefile (`ecsim-deps/baseline.lua`)](#4-configure-portable-lmod-lua-modulefile-ecsim-depsbaselinelua)
5. [Clone `ECsim-X` (`CPU` Branch) & Compile Baseline + Profiling Builds](#5-clone-ecsim-x-cpu-branch--compile-baseline--profiling-builds)
6. [Input File Setup (`two_stream.inp` & `DoubleGEM.inp`) — Exact Lines to Change](#6-input-file-setup-two_streaminp--doublegeminp--exact-lines-to-change)
7. [Run & Verify Golden Reference Baseline (`np=1` & Quick Scaling Check)](#7-run--verify-golden-reference-baseline-np1--quick-scaling-check)
8. [Save Baseline Provenance & Dependency Flags for Final Submission](#8-save-baseline-provenance--dependency-flags-for-final-submission)

---

## 1. Cluster-Flexible Environment Setup (Run First)

Instead of hardcoding cluster paths, export this portable block at the top of your terminal session. On a new cluster (like CHPC Nationals), you only need to adjust **`ECSIM_ROOT`** to point to your fast shared cluster directory (e.g., `/shared/$USER/ecsim-x` or `/scratch/$USER/ecsim-x`).

```bash
# ==============================================================================
# PORTABLE CLUSTER CONFIGURATION
#   Practice cluster (headnode + compute001..003):  export ECSIM_ROOT="$HOME/ecsim-x"
#   Nationals shared storage (Lustre/BeeGFS/NFS):   export ECSIM_ROOT="/shared/$USER/ecsim-x"
# ==============================================================================
export ECSIM_ROOT="${ECSIM_ROOT:-$HOME/ecsim-x}"
export ECSIM_SRC="$ECSIM_ROOT/ECsim-X"
export DEPS_SRC="$ECSIM_ROOT/deps-src"
export DEPS_DIR="$ECSIM_ROOT/dependencies"
export MODULE_DIR="$ECSIM_ROOT/modulefiles"
export BUILDS_DIR="$ECSIM_ROOT/builds"
export RUNS_DIR="$ECSIM_ROOT/runs"
export LOGS_DIR="$ECSIM_ROOT/logs"
export BUILD_JOBS="$(nproc)"

# Auto-detect whether this cluster runs Slurm or direct mpirun
if command -v sinfo >/dev/null 2>&1; then
    export SCHEDULER="slurm"
else
    export SCHEDULER="mpirun"
fi

mkdir -p "$DEPS_SRC" "$DEPS_DIR" "$MODULE_DIR" "$BUILDS_DIR" "$RUNS_DIR" "$LOGS_DIR"

printf "ECSIM_ROOT = %s\nBUILD_JOBS = %s\nSCHEDULER  = %s\n" "$ECSIM_ROOT" "$BUILD_JOBS" "$SCHEDULER"
```

**What it does:** Creates the clean `$ECSIM_ROOT` directory layout on your shared filesystem, sets parallel make jobs to `$(nproc)`, and auto-detects `slurm` vs `mpirun`.  
> ✅ **Success Output:** Prints valid directory path for `ECSIM_ROOT`, numeric core count for `BUILD_JOBS`, and either `slurm` or `mpirun` for `SCHEDULER`.

---

## 2. Inspect Your Cluster Hardware, OS & Compute Nodes

### 2.1 Audit the Head / Login Node

```bash
echo "=========================================="
echo "CLUSTER HARDWARE & SOFTWARE AUDIT"
echo "=========================================="
hostname
grep PRETTY_NAME /etc/os-release
lscpu | grep -E 'Architecture|Model name|Socket|Core|Thread|NUMA|L3'

echo ""
echo "--- CPU SIMD Instruction Sets ---"
grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | \
  grep -E '^(sse4_2|avx|avx2|fma|bmi2|f16c|avx512f|avx512dq|avx512bw|avx512vl)$' | sort -u | tr '\n' ' '; echo ""

echo ""
echo "--- Compilers, MPI, Build Tools & Lmod ---"
for cmd in gcc g++ mpicc mpicxx mpirun cmake make git wget tar module sinfo numactl lstopo; do
    printf "%-10s : %s\n" "$cmd" "$(command -v "$cmd" 2>/dev/null || type -t "$cmd" 2>/dev/null || echo 'MISSING')"
done

gcc --version 2>/dev/null | head -n 1
cmake --version 2>/dev/null | head -n 1
mpirun --version 2>/dev/null | head -n 1
echo ""
echo "--- Disk & Memory ---"
df -h "$ECSIM_ROOT"
free -h
```

**What it does:** Records exact OS version, CPU architecture, L3 cache/NUMA layout, available SIMD flags (`avx2`/`fma` vs `avx512f`), compilers, CMake, MPI, Lmod (`module`), Slurm (`sinfo`), storage free space, and RAM.  
> ✅ **Success Indicator:** All core build tools (`gcc`, `g++`, `cmake`, `make`, `git`, `wget`, `tar`) resolve, `lscpu` shows your CPU model, and `$ECSIM_ROOT` has at least **10 GB** free space for dependencies and HDF5 outputs.

---

### 2.2 Audit Compute Nodes (Slurm OR Direct SSH)

Run **whichever command matches your cluster**:

**On a Slurm cluster (CHPC Nationals):**
```bash
sinfo -N -l
srun -N 1 bash -c 'hostname; lscpu | grep -E "Model name|Socket|Core|NUMA"; free -h | grep Mem; df -h "'"$ECSIM_ROOT"'" | tail -n 1'
```

**On a direct-SSH cluster (Practice cluster `compute001..003`):**
```bash
# Override COMPUTE_NODES if your node names differ
export COMPUTE_NODES="${COMPUTE_NODES:-compute001 compute002 compute003}"
for node in $COMPUTE_NODES; do
    echo "===== $node ====="
    ssh "$node" 'hostname; lscpu | grep -E "Model name|Socket|Core|NUMA"; free -h | grep Mem; df -h "'"$ECSIM_ROOT"'" | tail -n 1'
done
```

**What it does:** Confirms all compute nodes are reachable, reports their exact CPU core counts and physical RAM (crucial before running `DoubleGEM.inp`), and verifies they mount the same shared `$ECSIM_ROOT`.  
> ✅ **Success Indicator:** Every compute node prints its hostname, CPU topology, physical memory (`free -h`), and shared `$ECSIM_ROOT` filesystem.

---

## 3. Dependency Setup: Choose Lmod Pre-Installed Modules OR Build from Source

From `ECsim/Challenge/README.md` and `ECsim-X/README.md`, here is the proven dependency stack:

| Dependency | Challenge Proven / Minimum | Purpose in `ECsim-X` |
|---|---|---|
| **GCC** | `15.2` *(or cluster GCC if used consistently everywhere)* | Compiles C/C++ across MPI, libraries, and `ECsim-X` |
| **MPI** | `>= 4.0` *(Challenge template: Open MPI `5.0`; MPICH also tested)* | Distributed domain decomposition (`mpicc`, `mpicxx`, `mpirun`) |
| **CMake** | `>= 2.8.5` *(Challenge template: `3.31.8`)* | Configures `ECsim-X` build |
| **OpenBLAS** | `0.3.28+` | Dense BLAS/LAPACK backend linked by PETSc |
| **HDF5** | `>= 1.10.6` | Parallel HDF5 with High-Level (`--enable-parallel --enable-hl`) |
| **H5hut** | `>= 2.0.0` | Parallel particle & field HDF5 I/O (`-DIPIC_H5HUT_OUTPUT=ON`) |
| **PETSc** | `>= 3.20.1` | Implicit electromagnetic linear field solver (`-DIPIC_PETSC_SOLVER=ON`) |

> **Golden Compatibility Rule:** **HDF5, H5hut, PETSc, and `ECsim-X` MUST all be built with the exact same C/C++ compiler and MPI wrapper!** Mixing system `apt` OpenMPI with a source-built PETSc compiled under a different MPI will cause linker or `MPI_Init` failures.

---

### Option A: Use Pre-Installed Cluster Lmod Modules (Fastest if Available)

Check if your cluster already provides Lmod modules for these tools:

```bash
module avail 2>&1 | grep -iE 'gcc|openmpi|mpich|cmake|openblas|hdf5|h5hut|petsc' || echo "No matching cluster Lmod modules found"
```

If all modules are present (and share a compatible compiler/MPI hierarchy):

```bash
module purge
# Replace module names/versions with the exact names shown by 'module avail'
module load gcc openmpi cmake openblas hdf5 h5hut petsc
module list
```

Verify exported paths before continuing to Section 5:
```bash
printf "CC=%s\nCXX=%s\nMPICC=%s\nHDF5_HOME=%s\nH5HUT_HOME=%s\nPETSC_DIR=%s\n" \
  "$(which gcc)" "$(which g++)" "$(which mpicc)" \
  "${HDF5_HOME:-${HDF5_DIR:-UNSET}}" "${H5HUT_HOME:-${H5HUT_DIR:-UNSET}}" "${PETSC_DIR:-UNSET}"
```
> ✅ **Success Indicator:** Every variable points to a valid directory and matches the same compiler/MPI stack. *(If `H5hut` or `PETSc` is missing from Lmod, load your cluster's `gcc`, `openmpi`, `cmake`, and `openblas` modules if available, then follow **Option B** for the remaining libraries!)*

---

### Option B: Build the Proven Dependency Stack from Source (`$ECSIM_ROOT/dependencies`)

> **Time-Planning Note:** Compiling the full stack from source takes ~25–50 minutes total—far longer than compiling `ECsim-X` itself. Build everything cleanly once into `$ECSIM_ROOT/dependencies` and reuse it for all baseline and scaling tests.

#### Step B.0: Install Ubuntu Build Prerequisites *(Skip on managed clusters where `sudo` is unavailable and tools already exist)*

```bash
sudo apt update
sudo apt install -y \
  build-essential gcc g++ gfortran cmake make pkg-config git wget curl tar unzip \
  autoconf automake libtool m4 bison flex python3 zlib1g-dev libevent-dev \
  numactl hwloc
```
> ✅ **Success Indicator:** `apt` completes with exit code `0`.

#### Step B.1: Select Base Compiler & Export Dependency Paths

```bash
# If your cluster provides a modern GCC (e.g. gcc/15.2) via Lmod, load it BEFORE running this:
# module load gcc/15.2

export BASE_CC="$(which gcc)"
export BASE_CXX="$(which g++)"

# Dependency install prefixes (shared via NFS/Lustre across all compute nodes)
export MPI_HOME="$DEPS_DIR/openmpi"
export OPENBLAS_HOME="$DEPS_DIR/openblas"
export HDF5_HOME="$DEPS_DIR/hdf5"
export H5HUT_HOME="$DEPS_DIR/h5hut"
export PETSC_DIR="$DEPS_DIR/petsc-baseline"
export PETSC_ARCH=""

# Pinned library versions (all satisfy ECsim-X minimums)
export OMPI_VER="5.0.6"
export OPENBLAS_VER="0.3.28"
export HDF5_VER="1.14.5"
export H5HUT_VER="2.0.0rc7"
export PETSC_VER="3.22.2"

"$BASE_CC" --version | head -n 1
```
> ✅ **Success Indicator:** Confirms your chosen `BASE_CC` version cleanly.

---

#### Step B.2: Build OpenMPI `5.0.6` (`>= 4.0`)

*(Note: On CHPC Nationals with InfiniBand/Slurm PMI, if an optimized cluster `openmpi` Lmod module matching your GCC already exists, load it and export `MPI_HOME="$(dirname "$(dirname "$(which mpicc)")")"` instead of compiling OpenMPI from scratch so you keep high-speed InfiniBand/Slurm integration!)*

To compile OpenMPI from source with the upstream recommended flags:

```bash
cd "$DEPS_SRC"
wget -nc "https://download.open-mpi.org/release/open-mpi/v5.0/openmpi-${OMPI_VER}.tar.bz2"
tar -xjf "openmpi-${OMPI_VER}.tar.bz2"
cd "openmpi-${OMPI_VER}"

mkdir -p build && cd build
../configure \
  --prefix="$MPI_HOME" \
  --enable-static \
  --disable-fortran \
  CC="$BASE_CC" CXX="$BASE_CXX" \
  2>&1 | tee "$LOGS_DIR/configure-openmpi.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-openmpi.log"
make install
```

**Immediate verification:**
```bash
export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
which mpicc mpicxx mpirun
mpirun --version | head -n 2
mpicc --showme
```
> ✅ **Success Output:** `which mpicc` resolves to `$MPI_HOME/bin/mpicc` and `mpirun --version` reports `Open MPI 5.0.6` (`>= 4.0`).

---

#### Step B.3: Build OpenBLAS `0.3.28` (Single-Thread Safe Reference for PETSc)

> **Why `USE_OPENMP=0` matters:** ECsim-X runs 1 MPI rank per CPU core (`np = XLEN * YLEN * ZLEN`). Building OpenBLAS with `USE_OPENMP=0` prevents OpenBLAS inside PETSc from spawning extra background threads that compete with MPI ranks for CPU cores.

```bash
cd "$DEPS_SRC"
wget -nc "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VER}/OpenBLAS-${OPENBLAS_VER}.tar.gz"
tar -xzf "OpenBLAS-${OPENBLAS_VER}.tar.gz"
cd "OpenBLAS-${OPENBLAS_VER}"

make clean >/dev/null 2>&1 || true
make -j "$BUILD_JOBS" CC="$BASE_CC" NO_FORTRAN=1 USE_OPENMP=0 DYNAMIC_ARCH=0 \
  2>&1 | tee "$LOGS_DIR/build-openblas.log"
make PREFIX="$OPENBLAS_HOME" NO_FORTRAN=1 install
```

**Immediate verification:**
```bash
ls -lh "$OPENBLAS_HOME/lib/libopenblas.a" "$OPENBLAS_HOME/lib/libopenblas.so"
```
> ✅ **Success Output:** Both `libopenblas.a` and `libopenblas.so` exist in `$OPENBLAS_HOME/lib/`.

---

#### Step B.4: Build Parallel HDF5 `1.14.5` (`>= 1.10.6`)

Uses the upstream recommended flags (`--enable-parallel --enable-hl --enable-shared CC=mpicc CXX=mpicxx`):

```bash
cd "$DEPS_SRC"
wget -nc "https://github.com/HDFGroup/hdf5/releases/download/hdf5_${HDF5_VER}/hdf5-${HDF5_VER}.tar.gz"
tar -xzf "hdf5-${HDF5_VER}.tar.gz"
cd "hdf5-${HDF5_VER}"

mkdir -p build && cd build
../configure \
  --prefix="$HDF5_HOME" \
  --enable-parallel \
  --enable-hl \
  --enable-shared \
  CC=mpicc CXX=mpicxx \
  2>&1 | tee "$LOGS_DIR/configure-hdf5.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-hdf5.log"
make install
```

**Immediate verification:**
```bash
export PATH="$HDF5_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$HDF5_HOME/lib:${LD_LIBRARY_PATH:-}"
"$HDF5_HOME/bin/h5pcc" -showconfig | grep -E 'HDF5 Version|Parallel HDF5|High-level library'
ls -lh "$HDF5_HOME/lib/libhdf5.so" "$HDF5_HOME/lib/libhdf5_hl.so"
```
> ✅ **Success Output:** Prints `Parallel HDF5: yes`, `High-level library: yes`, and shows `libhdf5.so` + `libhdf5_hl.so`.

---

#### Step B.5: Build H5hut `2.0.0rc7` (`>= 2.0.0`)

Uses the upstream recommended flags (`--with-hdf5=$HDF5_HOME --enable-parallel --enable-large-indices --enable-shared --enable-static CC=mpicc CXX=mpicxx`):

```bash
cd "$DEPS_SRC"
wget -nc "https://gitlab.psi.ch/H5hut/src/-/archive/H5hut-${H5HUT_VER}/src-H5hut-${H5HUT_VER}.tar.gz"
tar -xzf "src-H5hut-${H5HUT_VER}.tar.gz"
cd "src-H5hut-${H5HUT_VER}"

if [ ! -x "./configure" ]; then
    ./autogen.sh
fi

# Compatibility flags avoid strict C99/C23 errors on newer GCC 14/15 compilers
CFLAGS="-O2 -Wno-implicit-function-declaration -Wno-incompatible-pointer-types" \
CXXFLAGS="-O2" \
./configure \
  --prefix="$H5HUT_HOME" \
  --with-hdf5="$HDF5_HOME" \
  --enable-parallel \
  --enable-large-indices \
  --enable-shared \
  --enable-static \
  CC=mpicc CXX=mpicxx \
  2>&1 | tee "$LOGS_DIR/configure-h5hut.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-h5hut.log"
make install
```

**Immediate verification:**
```bash
export LD_LIBRARY_PATH="$H5HUT_HOME/lib:${LD_LIBRARY_PATH:-}"
ls -lh "$H5HUT_HOME/include/H5hut.h" "$H5HUT_HOME/lib/libH5hut.so" "$H5HUT_HOME/lib/libH5hut.a"
```
> ✅ **Success Output:** Lists `H5hut.h`, `libH5hut.so`, and `libH5hut.a` cleanly inside `$H5HUT_HOME`.

---

#### Step B.6: Build PETSc Baseline `3.22.2` (`>= 3.20.1`, Conservative `-O2`)

For the **Golden Reference Baseline**, compile PETSc with conservative `-O2 -fno-fast-math` (later in [`../optimisation/README.md`](../optimisation/README.md), we build a separate `petsc-opt` with `-O3 -march=native -mtune=native` to benchmark the PETSc optimization impact directly):

```bash
cd "$DEPS_SRC"
wget -nc "https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-${PETSC_VER}.tar.gz"
tar -xzf "petsc-${PETSC_VER}.tar.gz"
cd "petsc-${PETSC_VER}"

./configure \
  --prefix="$PETSC_DIR" \
  --with-mpi-dir="$MPI_HOME" \
  --with-fc=0 \
  --with-debugging=0 \
  --with-blas-lapack-lib="$OPENBLAS_HOME/lib/libopenblas.a" \
  COPTFLAGS='-O2 -fno-fast-math' \
  CXXOPTFLAGS='-O2 -fno-fast-math' \
  2>&1 | tee "$LOGS_DIR/configure-petsc-baseline.log"

make PETSC_DIR="$PWD" PETSC_ARCH=arch-linux-c-opt -j "$BUILD_JOBS" all \
  2>&1 | tee "$LOGS_DIR/build-petsc-baseline.log"
make PETSC_DIR="$PWD" PETSC_ARCH=arch-linux-c-opt install
```

**Immediate verification:**
```bash
export LD_LIBRARY_PATH="$PETSC_DIR/lib:${LD_LIBRARY_PATH:-}"
ls -lh "$PETSC_DIR/lib/libpetsc.so" "$PETSC_DIR/include/petsc.h"
make PETSC_DIR="$PETSC_DIR" PETSC_ARCH="" check
```
> ✅ **Success Output:** `libpetsc.so` and `petsc.h` exist and `make check` prints `C/C++ example src/snes/tutorials/ex19 run successfully with 1 MPI process` (and `2 MPI processes`) with zero errors.

---

## 4. Configure Portable Lmod `.lua` Modulefile (`ecsim-deps/baseline.lua`)

Generate a portable Lmod modulefile inside `$MODULE_DIR/ecsim-deps/baseline.lua` so you can cleanly load the entire baseline dependency stack in one command (or switch cleanly between baseline and optimised PETSc/OpenBLAS later):

```bash
mkdir -p "$MODULE_DIR/ecsim-deps"

cat > "$MODULE_DIR/ecsim-deps/baseline.lua" <<EOF
help([[ECsim-X Baseline Dependency Stack: MPI + OpenBLAS + Parallel HDF5 + H5hut + PETSc (-O2)]])
whatis("Name: ECsim-X Baseline Dependencies")
whatis("Version: baseline")

family("ecsim_deps")

local mpi  = "${MPI_HOME}"
local blas = "${OPENBLAS_HOME}"
local hdf5 = "${HDF5_HOME}"
local h5h  = "${H5HUT_HOME}"
local pet  = "${PETSC_DIR}"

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
```

**Load & Verify Lmod Module (with direct-export fallback if Lmod isn't installed on a practice VM):**
```bash
if type module >/dev/null 2>&1; then
    module use "$MODULE_DIR"
    module load ecsim-deps/baseline
    module list
else
    echo "Lmod unavailable — applying direct environment exports instead:"
    export HDF5_ROOT="$HDF5_HOME" H5HUT_DIR="$H5HUT_HOME"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export CMAKE_PREFIX_PATH="$PETSC_DIR:$HDF5_HOME:$H5HUT_HOME"
    export PKG_CONFIG_PATH="$PETSC_DIR/lib/pkgconfig:$HDF5_HOME/lib/pkgconfig"
fi
```
> ✅ **Success Indicator:** `module list` shows `ecsim-deps/baseline` (or direct exports complete cleanly).

---

## 5. Clone `ECsim-X` (`CPU` Branch) & Compile Baseline + Profiling Builds

### 5.1 Clone the Official `CPU` Branch

```bash
cd "$ECSIM_ROOT"
if [ ! -d "$ECSIM_SRC/.git" ]; then
    git clone --branch CPU https://github.com/implicitPICcommunity/ECsim-X.git "$ECSIM_SRC"
fi

cd "$ECSIM_SRC"
git branch --show-current
git rev-parse HEAD
ls -la inputfiles/
```
> ✅ **Success Output:** Shows branch `CPU`, prints the 40-character commit SHA, and lists `two_stream.inp` and `DoubleGEM.inp` inside `inputfiles/`.

---

### 5.2 Compile Build 1 — `baseline-o2` (Golden Reference Build)

Uses the exact upstream flags `-DIPIC_PETSC_SOLVER=ON -DIPIC_H5HUT_OUTPUT=ON -DH5HUT_HOME=${H5HUT_HOME}` with conservative `-O2 -g -fno-fast-math` and embedded RPATH so compute nodes find every `.so` automatically:

```bash
export BUILD_BASE="$BUILDS_DIR/baseline-o2"
rm -rf "$BUILD_BASE" && mkdir -p "$BUILD_BASE"
cd "$BUILD_BASE"

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_C_FLAGS="-O2 -g -fno-fast-math" \
  -DCMAKE_CXX_FLAGS="-O2 -g -fno-fast-math" \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DCMAKE_BUILD_RPATH="$PETSC_DIR/lib;$H5HUT_HOME/lib;$HDF5_HOME/lib;$OPENBLAS_HOME/lib;$MPI_HOME/lib" \
  -DIPIC_PETSC_SOLVER=ON \
  -DIPIC_H5HUT_OUTPUT=ON \
  -DH5HUT_HOME="$H5HUT_HOME" \
  -DPROFILING=OFF \
  "$ECSIM_SRC" 2>&1 | tee "$LOGS_DIR/cmake-baseline-o2.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-baseline-o2.log"
```

**Verify Baseline Binary & Shared Libraries Immediately:**
```bash
ls -lh "$BUILD_BASE/ECsim"
ldd "$BUILD_BASE/ECsim" | grep -E 'petsc|hdf5|H5hut|mpi|openblas'
ldd "$BUILD_BASE/ECsim" | grep 'not found' || echo "OK: Zero missing shared libraries on headnode"
```
> ✅ **Success Output:** `$BUILD_BASE/ECsim` exists, links `libpetsc`, `libH5hut`, `libhdf5`, and `libmpi`, and prints `OK: Zero missing shared libraries on headnode`.

*(On direct-SSH clusters, also check compute nodes: `ssh compute001 "ldd $BUILD_BASE/ECsim | grep 'not found' || echo OK on compute001"`.)*

---

### 5.3 Compile Build 2 — `baseline-profile` (Stage-Timing Build, `-DPROFILING=ON`)

`ECsim-X/CMakeLists.txt` provides `-DPROFILING=ON` (`-D__PROFILING__`) to measure exact time spent in **each stage** (particles, PETSc field solve, communication, and I/O). Compile it in a **separate build directory** so profiling overhead never contaminates your clean benchmark timings:

```bash
export BUILD_PROF="$BUILDS_DIR/baseline-profile"
rm -rf "$BUILD_PROF" && mkdir -p "$BUILD_PROF"
cd "$BUILD_PROF"

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_C_FLAGS="-O2 -g -fno-fast-math" \
  -DCMAKE_CXX_FLAGS="-O2 -g -fno-fast-math" \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DCMAKE_BUILD_RPATH="$PETSC_DIR/lib;$H5HUT_HOME/lib;$HDF5_HOME/lib;$OPENBLAS_HOME/lib;$MPI_HOME/lib" \
  -DIPIC_PETSC_SOLVER=ON \
  -DIPIC_H5HUT_OUTPUT=ON \
  -DH5HUT_HOME="$H5HUT_HOME" \
  -DPROFILING=ON \
  "$ECSIM_SRC" 2>&1 | tee "$LOGS_DIR/cmake-baseline-profile.log"

make -j "$BUILD_JOBS" 2>&1 | tee "$LOGS_DIR/build-baseline-profile.log"
ls -lh "$BUILD_PROF/ECsim"
```
> ✅ **Success Output:** `$BUILD_PROF/ECsim` compiles with zero errors.

---

## 6. Input File Setup (`two_stream.inp` & `DoubleGEM.inp`) — Exact Lines to Change

### ⚠️ Strict Challenge Input Rules

| Allowed to Edit | NEVER Edit |
|---|---|
| **`XLEN`, `YLEN`, `ZLEN`** (MPI decomposition) | `nxc`, `nyc`, `nzc` (Grid cell counts) |
| **`mpirun -n <np>`** / Slurm `--ntasks` | `ns`, `npcelx`, `npcely`, `npcelz` (Particles) |
| *(Must satisfy `np = XLEN * YLEN * ZLEN` AND even grid division!)* | `dt`, `ncycles`, `th`, `Smooth`, `B0*`, `qom`, `GMREStol`, `CGtol`, `NiterMover`, `FieldOutputCycle`, `ParticlesOutputCycle` |

---

### 6.1 `two_stream.inp` — Exact Parameters to Inspect & Edit

In `$ECSIM_SRC/inputfiles/two_stream.inp`:

```ini
# Output directory — MUST exist before running: mkdir -p data
SaveDirName    = data
RestartDirName = data
WriteMethod    = h5hut

# Grid resolution (1D along X! Do NOT change)
nxc = 128
nyc = 1
nzc = 1

# Time steps (Do NOT change)
dt      = 0.1
ncycles = 601

# ==========================================================
# ONLY EDIT THESE THREE LINES WHEN SCALING MPI RANKS:
# ==========================================================
XLEN = 1       # Change to: 1, 2, 4, 8, 16, 32, 64, or 128
YLEN = 1       # MUST stay 1 (because nyc = 1)
ZLEN = 1       # MUST stay 1 (because nzc = 1)
```

**Why `np=24` or `np=12` fails on `two_stream.inp`:**  
Because `nyc=1` and `nzc=1`, `YLEN` and `ZLEN` must remain `1`. Only `XLEN` can increase, and it must divide `nxc=128` evenly — so **only powers of 2 (`1, 2, 4, 8, 16, 32, 64, 128`) are valid**!

---

### 6.2 `DoubleGEM.inp` — Exact Parameters & Critical Pitfalls

In `$ECSIM_SRC/inputfiles/DoubleGEM.inp`:

```ini
# CRITICAL PITFALL 1: Output folder is "DoubleGEM", NOT "data"!
# Always run: mkdir -p DoubleGEM
SaveDirName    = DoubleGEM
RestartDirName = DoubleGEM
WriteMethod    = h5hut

# Grid resolution (2D in XY plane! Do NOT change)
nxc = 256
nyc = 128
nzc = 1

# Time steps (Do NOT change)
dt      = 0.1
ncycles = 201

# ==========================================================
# ONLY EDIT THESE THREE LINES WHEN SCALING MPI RANKS:
# CRITICAL PITFALL 2: Default XLEN is 8 (NOT 1)!
# Change XLEN = 8 -> XLEN = 1 for your np=1 baseline!
# ==========================================================
XLEN = 8       # Change to divide 256 (1, 2, 4, 8, 16, 32, 64, 128, 256)
YLEN = 1       # Change to divide 128 (1, 2, 4, 8, 16, 32, 64, 128)
ZLEN = 1       # MUST stay 1 (because nzc = 1)
```

> **CRITICAL PITFALL 3 (`DoubleGEM.inp` RAM on `np=1`):**  
> `DoubleGEM.inp` creates $256 \times 128 \times 1 \times (2 \times 8 \times 8 \times 8) = 33,554,432$ macro-particles (`NpMaxNpRatio = 3.0`), using roughly **6–9 GB RAM total**. On `np=1`, ensure the node you run on has at least **12–16 GB RAM** (`free -h`). When spread across multiple compute nodes (`np=8, 16, 32, 64`), RAM per node drops proportionally!

---

### 6.3 Upcoming Test Case 3 (`Coming soon...`) — Competition-Day Inspection Command

As soon as the 3rd `.inp` file is released at Nationals, inspect its exact folder, grid, cycle count, and default MPI layout with one command before launching:

```bash
grep -E '^(SaveDirName|RestartDirName|WriteMethod|nxc|nyc|nzc|XLEN|YLEN|ZLEN|ncycles|FieldOutputCycle)' path/to/case3.inp
```
> ✅ **Success Indicator:** Tells you immediately which output directory to `mkdir`, what `XLEN*YLEN*ZLEN` equals, and which numbers divide `nxc`, `nyc`, `nzc` evenly.

---

## 7. Run & Verify Golden Reference Baseline (`np=1` & Quick Scaling Check)

Use **`/usr/bin/time -p`** on **every run** throughout the entire challenge so your wall-clock timing method (`real <seconds>`) is 100% consistent.

### 7.1 Run `two_stream.inp` Golden Reference (`np=1`)

```bash
export RUN_TS_BASE="$RUNS_DIR/baseline_two_stream_np1"
rm -rf "$RUN_TS_BASE" && mkdir -p "$RUN_TS_BASE/data"
cp "$ECSIM_SRC/inputfiles/two_stream.inp" "$RUN_TS_BASE/"
cd "$RUN_TS_BASE"

# Verify SaveDirName=data and XLEN=YLEN=ZLEN=1
grep -E '^(SaveDirName|nxc|nyc|nzc|XLEN|YLEN|ZLEN|ncycles)' two_stream.inp

# Run on 1 MPI rank (works on Slurm interactive node or direct head/compute node)
/usr/bin/time -p mpirun -n 1 --bind-to core --report-bindings \
  "$BUILD_BASE/ECsim" two_stream.inp 2>&1 | tee run_np1.log
```

**Verify output immediately:**
```bash
ls -lh "$RUN_TS_BASE/data/" | head -n 20
grep -E 'real |Simulation Time|Tot\. Simulation Time|Cycle' "$RUN_TS_BASE/run_np1.log" | tail -n 10
grep -iE 'nan|inf|error|abort' "$RUN_TS_BASE/run_np1.log" || echo "OK: Zero NaN or error lines"
```
> ✅ **Success Output:** `./data/` contains `.h5` files up to cycle 600, `run_np1.log` completes all `601` cycles with `real <T1_seconds>`, and prints `OK: Zero NaN or error lines`.

---

### 7.2 Quick Scaling Sanity Check (`two_stream.inp`, `np=4`)

Notice how `sed` edits **only `XLEN`** cleanly:

```bash
export RUN_TS_NP4="$RUNS_DIR/baseline_two_stream_np4"
rm -rf "$RUN_TS_NP4" && mkdir -p "$RUN_TS_NP4/data"
cp "$ECSIM_SRC/inputfiles/two_stream.inp" "$RUN_TS_NP4/"
cd "$RUN_TS_NP4"

sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 4/' two_stream.inp
grep -E '^(XLEN|YLEN|ZLEN)' two_stream.inp

/usr/bin/time -p mpirun -n 4 --map-by core --bind-to core --report-bindings \
  "$BUILD_BASE/ECsim" two_stream.inp 2>&1 | tee run_np4.log
```

**Verify speedup:**
```bash
grep '^real ' "$RUN_TS_BASE/run_np1.log" "$RUN_TS_NP4/run_np4.log"
```
> ✅ **Success Indicator:** `grep` prints `XLEN = 4`, `YLEN = 1`, `ZLEN = 1`, and `run_np4.log` reports a noticeably smaller `real` runtime than `run_np1.log`.

---

### 7.3 Run `DoubleGEM.inp` Golden Reference (`np=1`)

> **Multi-Cluster Launch Tip:**
> - **Practice cluster / single node (>= 12 GB RAM):** run directly with `mpirun -n 1 ...`
> - **Slurm cluster (CHPC Nationals):** submit inside an interactive `salloc -N 1 --ntasks=1 --mem=16G --time=01:00:00` or an `sbatch` script, replacing `mpirun -n 1` with `srun -n 1` (or `mpirun -n 1` inside the allocation).

```bash
export RUN_DG_BASE="$RUNS_DIR/baseline_DoubleGEM_np1"
rm -rf "$RUN_DG_BASE" && mkdir -p "$RUN_DG_BASE/DoubleGEM"
cp "$ECSIM_SRC/inputfiles/DoubleGEM.inp" "$RUN_DG_BASE/"
cd "$RUN_DG_BASE"

# CRITICAL: Change default XLEN=8 -> XLEN=1 for the np=1 reference run
sed -i 's/^XLEN[[:space:]]*=.*/XLEN = 1/' DoubleGEM.inp
sed -i 's/^YLEN[[:space:]]*=.*/YLEN = 1/' DoubleGEM.inp
sed -i 's/^ZLEN[[:space:]]*=.*/ZLEN = 1/' DoubleGEM.inp
grep -E '^(SaveDirName|nxc|nyc|nzc|XLEN|YLEN|ZLEN|ncycles)' DoubleGEM.inp

/usr/bin/time -p mpirun -n 1 --bind-to core --report-bindings \
  "$BUILD_BASE/ECsim" DoubleGEM.inp 2>&1 | tee run_np1.log
```

**Verify output and lock Golden References immediately:**
```bash
ls -lh "$RUN_DG_BASE/DoubleGEM/" | head -n 20
grep -E 'real |Simulation Time|Cycle' "$RUN_DG_BASE/run_np1.log" | tail -n 10
grep -iE 'nan|inf|error|abort' "$RUN_DG_BASE/run_np1.log" || echo "OK: Zero NaN or error lines"

# Lock both Golden Reference output folders read-only so they are never overwritten
chmod -R a-w "$RUN_TS_BASE/data" "$RUN_DG_BASE/DoubleGEM"
```
> ✅ **Success Output:** `./DoubleGEM/` contains H5hut output files up to cycle 200, `run_np1.log` completes with zero NaNs/errors, and both Golden Reference archives are locked read-only.

---

## 8. Save Baseline Provenance & Dependency Flags for Final Submission

The Challenge awards **extra points** for listing exact versions and configure flags of every dependency. Capture them right now:

```bash
{
  echo "===== ECsim-X Baseline Provenance ====="
  date -u
  hostname
  grep PRETTY_NAME /etc/os-release
  lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA'
  echo ""
  echo "===== Versions & Flags ====="
  echo "ECsim-X branch : CPU ($(git -C "$ECSIM_SRC" rev-parse HEAD))"
  echo "GCC            : $(gcc --version | head -n 1)"
  echo "MPI            : $(mpirun --version | head -n 1)"
  echo "CMake          : $(cmake --version | head -n 1)"
  echo "HDF5           : $("$HDF5_HOME/bin/h5pcc" -showconfig | grep 'HDF5 Version')"
  echo "H5hut          : ${H5HUT_VER:-cluster-module}"
  echo "PETSc          : $(grep 'PETSC_VERSION_' "$PETSC_DIR/include/petscversion.h" | head -n 4)"
  echo "OpenBLAS       : ${OPENBLAS_VER:-cluster-module} (USE_OPENMP=0, OPENBLAS_NUM_THREADS=1)"
  echo "ECsim-X CMake  : -DIPIC_PETSC_SOLVER=ON -DIPIC_H5HUT_OUTPUT=ON -DPROFILING=OFF -O2 -g -fno-fast-math"
  echo ""
  echo "===== Binary Checksum ====="
  sha256sum "$BUILD_BASE/ECsim"
} | tee "$LOGS_DIR/baseline-provenance.txt"
```
> ✅ **Success Indicator:** `$LOGS_DIR/baseline-provenance.txt` stores all exact versions, flags, and binary SHA256 hashes needed for your final `.md` report.

**Next Step:** Open [`../optimisation/README.md`](../optimisation/README.md) to profile your bottlenecks and systematically apply all 8 physics-preserving optimizations!
