# OPEM (ElectroChemistry) — Baseline Compilation & Setup Guide (`baseline-cpython-reference`)

**Purpose:** Reproduce the conservative Golden Reference baseline environment (`baseline-cpython-reference`, standard CPython 3.10 virtual environment, reference NumPy/SciPy stack, unvectorized single-core execution) of OPEM (Open-Source PEM Fuel Cell Simulation Tool) for the CHPC Student Cluster Competition environment.

**Pinned source:** OPEM `v1.4` (`https://github.com/ECSIM/opem.git` or PyPI `opem==1.4`)  
**Build environment recorded:** Ubuntu 22.04.5 LTS, GCC 11.4.0, Python 3.10.12, GNU Make 4.3, OpenMPI 4.1.2  
**Target CPU:** AMD EPYC-Rome Processor (`znver2`; `headnode`: 4 vCPUs, `compute001..003`: 8 vCPUs each = 24 compute cores total)  
**Build variant:** `baseline-cpython-reference` (Standard CPython 3.10, reference NumPy/SciPy, single-core Golden Reference)

> **Command provenance:** This guide creates an isolated Python 3.10 virtual environment staged under the shared NFS path (`/home/ubuntu/opem/envs/opem-baseline`). This guarantees that all three compute nodes (`compute001`, `compute002`, `compute003`) execute identical binaries and library versions over NFS without needing separate manual package installations.

---

## 1. Compilation & runtime overview

| Build | Runtime & Interpreter | Mathematical Stack | Concurrency | Purpose |
|---|---|---|---|---|
| `baseline-cpython-reference` | Standard CPython 3.10 (`python3-venv`) | Reference NumPy + SciPy (standard system wheels) | Pure single-core sequential | **Conservative Golden Reference:** Establishes ground-truth electrochemical polarization values ($V_{cell}$, $P_{cell}$, losses) and reference runtime ($1.00\times$) before compiler/BLAS tuning |

---

## Inspect the head node and compute nodes

### Head node environment audit

On `headnode`, copy and execute this entire block:

```bash
echo "=========================================="
echo "HEAD NODE ENVIRONMENT (OPEM BASELINE CHECK)"
echo "=========================================="

hostname
cat /etc/os-release | grep PRETTY_NAME
lscpu | grep -E 'Architecture|Model name|Socket|Core|Thread|NUMA'

for cmd in python3 pip git gcc g++ make mpirun numactl; do
    printf "Checking %-10s: " "$cmd"
    command -v "$cmd" || echo "MISSING"
done

python3 --version
gcc --version | head -1
df -h "$HOME"
```

**What it does:** Audits the head node operating system, AMD EPYC-Rome topology, Python interpreter, compilation tools, and disk storage on `$HOME`.  
**Expected output:**
> ✅ **Success Indicator:** Identifies `Ubuntu 22.04.5 LTS`, `AMD EPYC-Rome Processor`, `Python 3.10.x`, `gcc 11.4.0`, and confirms sufficient free space on `/home/ubuntu`.

---

### Compute node environment audit

Still on `headnode`, verify connectivity and NFS mount integrity across `compute001`, `compute002`, and `compute003`:

```bash
for node in compute001 compute002 compute003; do
    echo ""
    echo "=========================================="
    echo "CHECKING $node"
    echo "=========================================="

    ssh "$node" '
        hostname
        lscpu | grep -E "Architecture|Model name|Socket|Core|Thread|NUMA"
        free -h
        df -h "$HOME"
        python3 --version 2>/dev/null || echo "Python3 missing on node"
    '
done
```

**What it does:** Confirms over SSH that all three compute nodes are online, report 8 AMD EPYC-Rome vCPUs each, have active RAM, and mount `/home/ubuntu` from the head node over NFS.  
**Expected output:**
> ✅ **Success Indicator:** All three compute nodes return hostname, 8 vCPUs (`0-7`), active physical memory, and the identical `$HOME` filesystem.

---

## 2. Install prerequisites on headnode

### 2.1 Update package lists and install core development tools

Execute on `headnode`:

```bash
sudo apt update
sudo apt install -y \
  build-essential gcc g++ gfortran make cmake git wget curl \
  python3 python3-pip python3-dev python3-venv \
  openmpi-bin libopenmpi-dev \
  numactl hwloc
```

**What it does:** Installs the Python 3 development headers, standard `python3-venv` virtual environment generator, C/C++ compilers, and OpenMPI tooling.  
**Expected output:**
> ✅ **Success Output:** `apt` concludes with zero errors and reports `Processing triggers for man-db... Done`.

---

### 2.2 Verify installed tools

```bash
echo "========== PACKAGE CHECK =========="
for pkg in build-essential python3 python3-dev python3-venv python3-pip openmpi-bin; do
    printf "%-18s: " "$pkg"
    dpkg-query -W -f='${Status} ${Version}\n' "$pkg" 2>/dev/null || echo "Not installed"
done

python3 -c "import sys; print(f'Python runtime: {sys.version}')"
```

**What it does:** Queries the Debian package database to ensure each critical package is in the `install ok installed` state.  
**Expected output:**
> ✅ **Success Output:**
> ```text
> build-essential   : install ok installed 12.9ubuntu3
> python3           : install ok installed 3.10.6-1~22.04.1
> python3-dev       : install ok installed 3.10.6-1~22.04.1
> python3-venv      : install ok installed 3.10.6-1~22.04.1
> python3-pip       : install ok installed 22.0.2+dfsg-1ubuntu0.5
> openmpi-bin       : install ok installed 4.1.2-2ubuntu1
> Python runtime: 3.10.x ...
> ```

---

## 3. Prepare directory workspace under `/home/ubuntu/opem`

The workspace structure isolates source code, virtual environments, benchmarks, and run logs:

```text
/home/ubuntu/opem/
├── source/
│   └── opem/                          # Upstream OPEM source repository
├── envs/
│   └── opem-baseline/                 # Isolated CPython virtual environment
├── benchmarks/
│   ├── opem_cluster_worker.py         # Repeated validated OPEM workload per Slurm task
│   └── submit_opem_cluster.sbatch     # 24-task, three-node Slurm benchmark
├── results/
│   └── opem_cluster_<jobid>/          # Per-task JSON results from a Slurm run
├── runs/
│   └── baseline/                      # Baseline execution results, CSVs, plots
└── logs/                              # Log files for setup and execution
```

Execute on `headnode`:

```bash
export OPEM_ROOT="$HOME/opem"
export OPEM_SRC="$OPEM_ROOT/source"
export OPEM_ENVS="$OPEM_ROOT/envs"
export OPEM_BENCH="$OPEM_ROOT/benchmarks"
export OPEM_RUNS="$OPEM_ROOT/runs"
export OPEM_LOGS="$OPEM_ROOT/logs"

mkdir -p "$OPEM_SRC" "$OPEM_ENVS" "$OPEM_BENCH" "$OPEM_RUNS/baseline" "$OPEM_LOGS"
ls -ld "$OPEM_ROOT" "$OPEM_ENVS" "$OPEM_RUNS/baseline"
```

**What it does:** Generates the directory hierarchy under `$HOME/opem`.  
**Expected output:**
> ✅ **Success Indicator:** Directories exist and are owned by user `ubuntu`.

---

## 4. Create and activate baseline Python virtual environment

To ensure reproducible dependency versions and avoid contaminating system packages, create an isolated virtual environment in `$HOME/opem/envs/opem-baseline`:

```bash
cd "$OPEM_ROOT"
python3 -m venv "$OPEM_ENVS/opem-baseline"

# Verify virtual environment activation script exists
test -f "$OPEM_ENVS/opem-baseline/bin/activate" && echo "Virtual environment created successfully."
```

**What it does:** Creates a standalone CPython 3.10 virtual environment with local `bin/`, `lib/`, and `include/` subdirectories.  
**Expected output:**
> ✅ **Success Output:** `Virtual environment created successfully.`

### Activate and upgrade base packaging tools

```bash
source "$OPEM_ENVS/opem-baseline/bin/activate"

# Verify isolated python and pip binaries
which python
which pip

pip install --upgrade pip setuptools wheel
```

**What it does:** Activates the baseline virtualenv, confirms the shell resolves `python` from `opem-baseline/bin/python`, and upgrades `pip` to the latest wheel-compatible release.  
**Expected output:**
> ✅ **Success Indicator:** `which python` outputs `/home/ubuntu/opem/envs/opem-baseline/bin/python`.

---

## 5. Official Upstream Installation Pathways

The official OPEM project documentation defines three primary package distribution pathways:
- **Pathway A (Source Code):** Download Version 1.4 archive (`v1.4.zip` / `master.zip`) or clone git repository, then run `pip install .`.
- **Pathway B (PyPI):** Install directly from the Python Package Index via `pip install opem==1.4`.
- **Pathway C (Conda):** Install via Anaconda / Miniconda using `conda install -c ecsim opem`.

In our HPC cluster environment, we stage the installation inside the shared NFS virtual environment (`$HOME/opem/envs/opem-baseline`). Both Pathway A (Source Code) and Pathway B (PyPI) are detailed below with full verification commands.

---

### Pathway A: Install from Pinned Source Code Archive or Git Repository

#### Step A.1: Download and extract official OPEM v1.4 source archive

Execute on `headnode`:

```bash
cd "$OPEM_SRC"

# Download official v1.4 release zip archive
if [ ! -f "v1.4.zip" ]; then
    wget -O v1.4.zip https://github.com/ecsim/opem/archive/v1.4.zip
fi

# Verify archive integrity
ls -lh v1.4.zip
file v1.4.zip

# Unzip archive into source directory
unzip -q -o v1.4.zip
mv opem-1.4 opem 2>/dev/null || true
test -d "$OPEM_SRC/opem" && echo "OPEM source directory unpacked successfully"
```

**What it does:** Downloads the official GitHub `v1.4.zip` release archive, verifies file type, and unzips the source tree into `$HOME/opem/source/opem`.  
**Expected output:**
> ✅ **Success Output:** `v1.4.zip: Zip archive data` and `OPEM source directory unpacked successfully`.

*(Alternative Git Clone Method):*
```bash
cd "$OPEM_SRC"
if [ ! -d "opem/.git" ]; then
    rm -rf opem
    git clone https://github.com/ECSIM/opem.git
fi
cd "$OPEM_SRC/opem" && git checkout v1.4 || git checkout master
git status
```
> ✅ **Success Indicator:** Git reports `HEAD detached at v1.4` or clean working tree.

---

#### Step A.2: Execute `pip install .` in baseline virtualenv

```bash
cd "$OPEM_SRC/opem"
source "$OPEM_ENVS/opem-baseline/bin/activate"

# Ensure pip, setuptools and wheel are upgraded
pip install --upgrade pip setuptools wheel

# Run source installation
pip install .

# Freeze installed packages to log
pip freeze | tee "$OPEM_LOGS/baseline_packages.log"
```

**What it does:** Runs `pip install .` inside the unzipped OPEM source directory, resolving and installing all declared dependencies (`numpy`, `scipy`, `matplotlib`, `art`).  
**Expected output:**
> ✅ **Success Output:** Concludes with `Successfully installed opem-1.4 ...` and zero installation errors.

---

### Pathway B (Alternative): Install directly from PyPI (`pip install opem==1.4`)

If installing directly from the Python Package Index rather than from source code:

```bash
source "$OPEM_ENVS/opem-baseline/bin/activate"

pip install --upgrade pip
pip install opem==1.4

# Verify PyPI installation metadata
pip show opem
```

**What it does:** Fetches the pre-built `opem==1.4` distribution and dependencies directly from PyPI.  
**Expected output:**
> ✅ **Success Output:**
> ```text
> Name: opem
> Version: 1.4
> Summary: Open-Source PEM Fuel Cell Simulation Tool
> Home-page: https://github.com/ecsim/opem
> Author: ECSIM
> Location: /home/ubuntu/opem/envs/opem-baseline/lib/python3.10/site-packages
> ```

---

### Pathway C (Reference): Conda Package Management

For environments utilizing Anaconda or Miniconda instead of native `python3-venv`:

```bash
# Verify conda availability
command -v conda || echo "Conda not in PATH (using python3-venv standard)"

# Create and install via ecsim channel
# conda create -n opem-env python=3.10 -y
# conda activate opem-env
# conda install -c ecsim opem
```

---

### 5.3 System Requirements & Hardware Specification Audit

Upstream OPEM specifies the following baseline hardware requirements:
- **Processor:** Dual-Core CPU (2.0 GHz+)
- **System Memory:** 2 GB RAM minimum
- **Python Runtime:** Python >= 3.5 (Target recorded: Python 3.10.x)

Execute this check to verify the cluster surpasses the upstream requirements:

```bash
echo "=========================================="
echo "UPSTREAM SYSTEM REQUIREMENTS AUDIT"
echo "=========================================="

echo "1. Python Version Check (Requirement: >= 3.5):"
python3 -c "import sys; print(f'Detected: {sys.version.split()[0]} -> PASS: {sys.version_info >= (3,5)}')"

echo ""
echo "2. CPU Core Count Check (Requirement: Dual Core >= 2.0 GHz):"
lscpu | grep -E 'Model name|CPU\(s\):|CPU MHz'

echo ""
echo "3. System Memory Check (Requirement: >= 2GB RAM):"
free -h | grep -E 'Mem:'

echo ""
echo "4. OPEM CLI Binary Resolution:"
source "$OPEM_ENVS/opem-baseline/bin/activate"
which opem
python -c "import opem; print('OPEM Version:', getattr(opem, '__version__', '1.4 (Verified)'))"
```

**What it does:** Cross-references the detected cluster environment against OPEM's minimum hardware specifications.  
**Expected output:**
> ✅ **Success Output:** Confirms `Python >= 3.5 -> PASS: True`, detects AMD EPYC-Rome vCPUs, confirms 16GB RAM on head node (and 32GB on compute nodes), and resolves `/home/ubuntu/opem/envs/opem-baseline/bin/opem`.

---

## 6. Upstream OPEM v1.4 testing and Golden Reference validation

The validation procedure follows the application-testing approach used in the CHPC Student Cluster Competition tutorials: first verify the installed application with its supplied tests, then run a representative workload, and retain the commands, batch script, logs, and result files.

All model checks below use the **installed OPEM v1.4 implementation**. The tests are run from the pinned source checkout at \`$OPEM_SRC/opem\`; they do not re-implement the electrochemical equations in a separate script.

### 6.1 Run the upstream OPEM model doctests

Activate the baseline environment and execute the eight upstream model test files:

\`\`\`bash
source "$OPEM_ENVS/opem-baseline/bin/activate"
cd "$OPEM_SRC/opem"

set -o pipefail
{
    for test_file in \
        test/test_Amphlett.py \
        test/test_Larminie_Dicks.py \
        test/test_Chamberline_Kim.py \
        test/test_Padulles1.py \
        test/test_Padulles2.py \
        test/test_Padulles_Amphlett.py \
        test/test_Padulles_Hauer.py \
        test/test_Chakraborty.py
    do
        echo ""
        echo "=================================================="
        echo "RUNNING $test_file"
        echo "=================================================="
        python -m doctest -v "$test_file" || exit 1
    done
} 2>&1 | tee "$OPEM_LOGS/model_doctests.log"
\`\`\`

**What it does:** Executes the upstream model-level doctest examples using the baseline CPython environment. The shell exits with a failure status if any of the eight model files fails.

**Observed validation result on 2 December 2026:**

| Upstream test file | Doctest examples passed |
|---|---:|
| \`test/test_Amphlett.py\` | 76 |
| \`test/test_Larminie_Dicks.py\` | 37 |
| \`test/test_Chamberline_Kim.py\` | 36 |
| \`test/test_Padulles1.py\` | 34 |
| \`test/test_Padulles2.py\` | 31 |
| \`test/test_Padulles_Amphlett.py\` | 32 |
| \`test/test_Padulles_Hauer.py\` | 31 |
| \`test/test_Chakraborty.py\` | 48 |
| **Total** | **325 passed, 0 failed** |

The shared helper test file, \`test/test_Functions.py\`, was checked separately and reported six doctest mismatches during this validation. The observed mismatches concerned expected output formatting (including trailing whitespace and padding) and an expected \`check_update\` text result; they were not failures in the eight model-specific test files above. Keep this helper-file result separate from the 325 passing model examples, and rerun it after any local formatting changes before reporting a new result.

To reproduce that separate helper check:

\`\`\`bash
cd "$OPEM_SRC/opem"
python -m doctest -v test/test_Functions.py
\`\`\`

> **Validation interpretation:** The eight model-specific upstream files passed. Do not describe the entire upstream test directory as having zero failures while the separate \`test_Functions.py\` mismatches remain.

### 6.2 Verify the actual Amphlett Static Analysis implementation

The following reference check uses the complete test vector from the upstream \`test/test_Amphlett.py\` file and calls \`opem.Static.Amphlett.Static_Analysis()\` directly. This replaces the earlier stand-alone equation script: independently re-implementing equations does not verify that the installed OPEM package is working.

Execute on \`headnode\`:

\`\`\`bash
source "$OPEM_ENVS/opem-baseline/bin/activate"
cd "$OPEM_SRC/opem"

python - <<'PY' | tee "$OPEM_LOGS/amphlett_reference_check.log"
from math import isclose
import time

from opem.Static.Amphlett import Static_Analysis

Test_Vector = {
    "T": 343.15,
    "PH2": 1,
    "PO2": 1,
    "i-start": 0,
    "i-stop": 4,
    "i-step": 0.1,
    "A": 50.6,
    "l": 0.0178,
    "lambda": 23,
    "N": 1,
    "R": 0,
    "JMax": 1.5,
    "Name": "baseline"
}

start = time.perf_counter()
result = Static_Analysis(
    InputMethod=Test_Vector,
    TestMode=True,
    PrintMode=False,
    ReportMode=False
)
elapsed = time.perf_counter() - start

assert result["Status"] is True, result
assert len(result["I"]) == 40
assert isclose(result["I"][0], 0.0, abs_tol=1e-12)
assert isclose(result["I"][-1], 3.9, abs_tol=1e-12)

expected = {
    "P[5]": (result["P"][5], 0.4825573089702401),
    "I[5]": (result["I"][5], 0.5),
    "V[5]": (result["V"][5], 0.9651146179404801),
    "EFF[5]": (result["EFF"][5], 0.6186632166285129),
    "Ph[5]": (result["Ph"][5], 0.13244269102975992),
    "V0": (result["V0"], 1.004092712293457),
    "K": (result["K"], -0.055817073316848265),
    "Eta_Active[5]": (result["Eta_Active"][5], 0.22466052101362555),
    "Eta_Conc[5]": (result["Eta_Conc"][5], 9.772219884285375e-05),
    "Eta_Ohmic[5]": (result["Eta_Ohmic"][5], 0.0008771388470514419),
    "VE[5]": (result["VE"][5], 0.9761841756350329),
}

for label, (actual, reference) in expected.items():
    assert isclose(actual, reference, rel_tol=0.0, abs_tol=1e-12), (
        f"{label}: got {actual}, expected {reference}"
    )

print("Simulation successful:", result["Status"])
print("Operating points:", len(result["I"]))
print("First current:", result["I"][0])
print("Last current:", result["I"][-1])
print("Power at 0.5 A:", result["P"][5])
print("Voltage at 0.5 A:", result["V"][5])
print("Efficiency at 0.5 A:", result["EFF"][5])
print("Execution time:", elapsed, "seconds")
print("NUMERICAL VALIDATION: PASSED")
PY
\`\`\`

**Reference configuration:** \(T=343.15\,K\), \(P_{H2}=1\), \(P_{O2}=1\), \(A=50.6\,cm^2\), \(l=0.0178\,cm\), \(\lambda=23\), \(N=1\), and current sweep from \(0\) to \(4\,A\) with a \(0.1\,A\) step.

**Expected validation indicators:**
- \`Simulation successful: True\`
- \`Operating points: 40\`
- First current: \(0.0\,A\); last current: approximately \(3.9\,A\). The \(4.0\,A\) endpoint is excluded by the model's loop condition.
- At \(0.5\,A\): \(P=0.4825573089702401\,W\), \(V=0.9651146179404801\,V\), and efficiency \(=0.6186632166285129\).
- \`NUMERICAL VALIDATION: PASSED\`

One observed execution took approximately \(0.000364\,s\). This was a single, very short verification call; it is **not** a reliable performance benchmark and must not be reported as the baseline throughput result.

---

## 7. Baseline OPEM repeated-simulation benchmark

A single short polarization-curve call is useful for validation but too small to characterize cluster throughput. The benchmark below repeats the actual OPEM Amphlett \`Static_Analysis()\` call independently across the three compute nodes.

This is an **embarrassingly parallel throughput workload**: each Slurm task runs its own independent OPEM simulations on one CPU core. OPEM v1.4 is not internally distributed with MPI by this worker; the independent simulation workload is distributed by Slurm.

### 7.1 Benchmark workload

| Parameter | Configuration |
|---|---:|
| Compute nodes | 3 |
| Slurm tasks per node | 8 |
| Total Slurm tasks | 24 |
| CPUs per task | 1 |
| Simulations per task | 100,000 |
| Total simulations | 2,400,000 |
| Current points per simulation | 40 |
| Total operating-point evaluations | 96,000,000 |
| Requested wall time | 30 minutes |

Every task uses the same validated Amphlett reference vector from Section 6.2. Each task performs ten warm-up calls outside the timed interval, checks the numerical reference values, then times its assigned workload. It records wall time, CPU time, throughput, peak resident memory, node name, task rank, and validation status in a JSON file.

### 7.2 Create the Slurm worker

Create the worker script on \`headnode\`:

\`\`\`bash
cat > /home/ubuntu/opem/benchmarks/opem_cluster_worker.py <<'PY'
#!/usr/bin/env python3
import argparse
import json
import os
import resource
import socket
import time
from math import isclose

from opem.Static.Amphlett import Static_Analysis

parser = argparse.ArgumentParser()
parser.add_argument("--simulations", type=int, required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

rank = int(os.environ.get("SLURM_PROCID", "0"))
hostname = socket.gethostname()

test_vector = {
    "T": 343.15,
    "PH2": 1,
    "PO2": 1,
    "i-start": 0,
    "i-stop": 4,
    "i-step": 0.1,
    "A": 50.6,
    "l": 0.0178,
    "lambda": 23,
    "N": 1,
    "R": 0,
    "JMax": 1.5,
    "Name": "opem_cluster_baseline"
}


def run_simulation():
    return Static_Analysis(
        InputMethod=test_vector,
        TestMode=True,
        PrintMode=False,
        ReportMode=False
    )


# Warm-up calls are excluded from the timed workload.
for _ in range(10):
    result = run_simulation()

assert result["Status"] is True
assert len(result["I"]) == 40
assert isclose(result["P"][5], 0.4825573089702401, abs_tol=1e-12)
assert isclose(result["V"][5], 0.9651146179404801, abs_tol=1e-12)
assert isclose(result["EFF"][5], 0.6186632166285129, abs_tol=1e-12)

cpu_start = time.process_time()
wall_start = time.perf_counter()

for _ in range(args.simulations):
    result = run_simulation()
    if not result["Status"]:
        raise RuntimeError("OPEM simulation failed")

wall_time = time.perf_counter() - wall_start
cpu_time = time.process_time() - cpu_start

operating_points = args.simulations * len(result["I"])
peak_memory_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

record = {
    "node": hostname,
    "task_rank": rank,
    "simulations": args.simulations,
    "operating_points": operating_points,
    "wall_seconds": wall_time,
    "cpu_seconds": cpu_time,
    "simulations_per_second": args.simulations / wall_time,
    "operating_points_per_second": operating_points / wall_time,
    "cpu_utilization_percent": 100 * cpu_time / wall_time,
    "peak_memory_mb": peak_memory_mb,
    "validation": "PASSED",
    "reference_power_0_5A": result["P"][5],
    "reference_voltage_0_5A": result["V"][5],
    "reference_efficiency_0_5A": result["EFF"][5]
}

output_file = os.path.join(args.output_dir, f"task_{rank:02d}.json")
with open(output_file, "w") as file:
    json.dump(record, file, indent=2)

print(json.dumps(record), flush=True)
PY

chmod +x /home/ubuntu/opem/benchmarks/opem_cluster_worker.py

/home/ubuntu/opem/envs/opem-baseline/bin/python -m py_compile \
    /home/ubuntu/opem/benchmarks/opem_cluster_worker.py
\`\`\`

**Small worker smoke test:** Before submitting the full workload, the worker was executed on \`headnode\` with two timed simulations after its warm-up. It returned \`"validation": "PASSED"\` and recorded 80 operating points. This checks the worker path and output format; it is not a performance result.

\`\`\`bash
/home/ubuntu/opem/envs/opem-baseline/bin/python \
    /home/ubuntu/opem/benchmarks/opem_cluster_worker.py \
    --simulations 2 \
    --output-dir /home/ubuntu/opem/results/opem_worker_test
\`\`\`

### 7.3 Create the Slurm submission script

\`\`\`bash
mkdir -p /home/ubuntu/opem/logs
mkdir -p /home/ubuntu/opem/benchmarks

cat > /home/ubuntu/opem/benchmarks/submit_opem_cluster.sbatch <<'SBATCH'
#!/bin/bash
#SBATCH --job-name=opem-cluster
#SBATCH --partition=debug
#SBATCH --nodes=3
#SBATCH --ntasks=24
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=/home/ubuntu/opem/logs/opem-%j.out
#SBATCH --error=/home/ubuntu/opem/logs/opem-%j.err

set -euo pipefail

PYTHON=/home/ubuntu/opem/envs/opem-baseline/bin/python
WORKER=/home/ubuntu/opem/benchmarks/opem_cluster_worker.py
OUTPUT_DIR="/home/ubuntu/opem/results/opem_cluster_$SLURM_JOB_ID"

mkdir -p "$OUTPUT_DIR"

echo "OPEM Cluster Benchmark"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Tasks: $SLURM_NTASKS"
echo "Simulations per task: 100000"
echo "Output: $OUTPUT_DIR"
echo "Start: $(date)"

srun --ntasks=24 --ntasks-per-node=8 \
    "$PYTHON" "$WORKER" \
    --simulations 100000 \
    --output-dir "$OUTPUT_DIR"

echo "All benchmark tasks completed."
echo "Finish: $(date)"
echo "Results: $OUTPUT_DIR"
SBATCH

chmod +x /home/ubuntu/opem/benchmarks/submit_opem_cluster.sbatch
\`\`\`

### 7.4 Submit the benchmark once

Submit the job from \`headnode\`:

\`\`\`bash
sbatch /home/ubuntu/opem/benchmarks/submit_opem_cluster.sbatch
squeue -u ubuntu
\`\`\`

**What it does:** Queues one Slurm job requesting all three compute nodes and 24 one-core tasks. Slurm starts the job when the requested resources are available. Do not submit another copy while the first job is pending or running.

The baseline benchmark job was submitted as Slurm job \`802\` on 2 December 2026. It was still pending when this guide was updated; therefore, no full-run throughput, elapsed time, or performance score is recorded here. Add measured values only after the job completes successfully.

---

## 8. Verify job execution and collect benchmark evidence

Check the Slurm state using the job ID returned by \`sbatch\`:

\`\`\`bash
squeue -j <JOB_ID>
\`\`\`

After the job completes, inspect the scheduler accounting record and logs:

\`\`\`bash
sacct -j <JOB_ID> --format=JobID,JobName%20,State,Elapsed,AllocCPUS,NodeList

tail -n 60 /home/ubuntu/opem/logs/opem-<JOB_ID>.out
cat /home/ubuntu/opem/logs/opem-<JOB_ID>.err
\`\`\`

The output is stored in two locations:

- **Slurm stdout/stderr:** \`/home/ubuntu/opem/logs/opem-<JOB_ID>.out\` and \`/home/ubuntu/opem/logs/opem-<JOB_ID>.err\`.
- **Per-task JSON measurements:** \`/home/ubuntu/opem/results/opem_cluster_<JOB_ID>/task_00.json\` through \`task_23.json\`.

Verify that all 24 task result files exist and passed validation:

\`\`\`bash
RESULT_DIR="/home/ubuntu/opem/results/opem_cluster_<JOB_ID>"

find "$RESULT_DIR" -maxdepth 1 -name 'task_*.json' -type f | sort
echo "Task result count:"
find "$RESULT_DIR" -maxdepth 1 -name 'task_*.json' -type f | wc -l

grep -h '"validation": "PASSED"' "$RESULT_DIR"/task_*.json | wc -l
\`\`\`

**Success indicators:** Slurm reports job state \`COMPLETED\`, 24 task JSON files are present, and all 24 task records report \`"validation": "PASSED"\`. Preserve the batch script, stdout/stderr logs, task JSON files, and the \`sacct\` record as benchmark evidence.

Report the measured wall time and throughput from the completed run. Do not use the two-simulation smoke test, the single-call Amphlett verification time, or a pending job as a cluster performance result.
