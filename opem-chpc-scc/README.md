# ElectroChemistry (OPEM) Simulations: Application Research and HPC Benchmarking Guide

> **Project:** Predictive HPC Cluster Monitoring using Machine Learning  
> **Benchmark:** ElectroChemistry (OPEM) Simulations — Proton Exchange Membrane Fuel Cell Modeling  
> **Document type:** Research, Physics, and Cluster Implementation Reference  
> **Research consolidation:** 24 November 2026  
> **Primary software:** [OPEM (Open-Source PEM Fuel Cell Simulation Tool)](https://github.com/ECSIM/opem)  
> **Scientific Maintainers:** ECSIM (ElectroChemistry Simulation Tools Research Group) / Haghighi et al.

---

## Table of contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [What OPEM is](#2-what-opem-is)
3. [Scientific and industrial applications](#3-scientific-and-industrial-applications)
4. [Electrochemical physics and governing equations](#4-electrochemical-physics-and-governing-equations)
   - [4.1 Thermodynamic Open-Circuit Voltage (Nernst Potential)](#41-thermodynamic-open-circuit-voltage-nernst-potential)
   - [4.2 Activation Overpotential (Electrochemical Kinetics)](#42-activation-overpotential-electrochemical-kinetics)
   - [4.3 Ohmic Overpotential (Proton & Electron Transport)](#43-ohmic-overpotential-proton--electron-transport)
   - [4.4 Concentration & Mass Transport Overpotential](#44-concentration--mass-transport-overpotential)
   - [4.5 Analytical and Empirical Static Models](#45-analytical-and-empirical-static-models)
   - [4.6 Transient and Dynamic Models (Padullés Suite)](#46-transient-and-dynamic-models-padullés-suite)
5. [Software architecture and dependencies](#5-software-architecture-and-dependencies)
6. [HPC performance characteristics and benchmarking relevance](#6-hpc-performance-characteristics-and-benchmarking-relevance)
7. [Benchmark design for the three-node AMD EPYC cluster](#7-benchmark-design-for-the-three-node-amd-epyc-cluster)
8. [Baseline vs. Optimised compilation and acceleration strategy](#8-baseline-vs-optimised-compilation-and-acceleration-strategy)
9. [Recommended experiment workflow](#9-recommended-experiment-workflow)
10. [Evidence collection and directory organisation](#10-evidence-collection-and-directory-organisation)
11. [Important experimental controls and scientific validation](#11-important-experimental-controls-and-scientific-validation)
12. [Known considerations, edge cases, and limitations](#12-known-considerations-edge-cases-and-limitations)
13. [Glossary of electrochemical and HPC terms](#13-glossary-of-electrochemical-and-hpc-terms)
14. [Official documentation and references](#14-official-documentation-and-references)

---

## 1. Purpose and scope

This document establishes the theoretical foundation, mathematical models, computational architecture, and High-Performance Computing (HPC) benchmarking methodology for **OPEM (Open-Source PEM Fuel Cell Simulation Tool)**.

In the context of the **CHPC Student Cluster Competition (SCC)** and predictive cluster monitoring research, OPEM serves as an essential computational chemistry and energy engineering benchmark representing:
1. **Mathematical modeling of multiphase electrochemical energy systems** across proton exchange membranes (PEMFC), direct methanol fuel cells (DMFC), and alkaline fuel cells (AFC).
2. **High-throughput parametric design exploration and Monte Carlo sensitivity sweeps**, where tens of thousands of operating regimes (temperature, pressure, stoichiometric ratios, reactant humidities, membrane aging) are evaluated simultaneously.
3. **Multi-level HPC acceleration targets**, spanning pure interpreted CPython execution (Golden Reference Baseline) to SIMD vectorization (AVX2/FMA), LLVM just-in-time compilation (Numba), and distributed-memory message passing (`mpi4py` over OpenMPI) across cluster compute nodes.

---

## 2. What OPEM is

**OPEM** is an open-source simulation package authored by the **ECSIM** research group (Haghighi, Ghasemi et al., published in the *Journal of Open Source Software* and *SoftwareX*). It provides standard analytical, semi-empirical, and dynamic differential equation models to predict the operating behavior, polarization curves, efficiency, and thermal heat generation of fuel cells.

Unlike black-box computational fluid dynamics (CFD) codes that discretize Navier-Stokes equations on massive 3D volume meshes (e.g. OpenFOAM), OPEM encapsulates high-fidelity **phenomenological and kinetic zero-dimensional / quasi-one-dimensional electrochemical equations**. This makes OPEM the industry and research standard for:
- Rapid cell stack sizing and powertrain control loop integration.
- Model-predictive control (MPC) algorithm training.
- Parameter estimation against physical experimental testbenches.
- Large-scale Monte Carlo uncertainty quantification (UQ).

---

## 3. Scientific and industrial applications

```
                      ┌──────────────────────────────────────┐
                      │    Hydrogen & Clean Energy Economy   │
                      └──────────────────┬───────────────────┘
                                         │
        ┌────────────────────────────────┼────────────────────────────────┐
        ▼                                ▼                                ▼
┌─────────────────┐            ┌───────────────────┐            ┌──────────────────┐
│ Transportation  │            │ Stationary Power  │            │ Portable/Backup  │
│ Automotive/Aero │            │ Grid Microgrids   │            │ Telecomm/Defense │
│ Heavy Transport │            │ Off-Grid Storage  │            │ Remote Sensing   │
└────────┬────────┘            └─────────┬─────────┘            └────────┬─────────┘
         │                               │                               │
         └───────────────────────────────┼───────────────────────────────┘
                                         ▼
                      ┌──────────────────────────────────────┐
                      │     OPEM Computational Suite         │
                      │  - Polarization curve prediction     │
                      │  - Fuel cell degradation tracking    │
                      │  - Dynamic transient response        │
                      │  - Multi-parameter design sweeps     │
                      └──────────────────────────────────────┘
```

1. **Automotive and Heavy Transport Powertrains:** Simulation of fuel cell electric vehicles (FCEVs) under standard driving schedules (WLTP, US06). Evaluation of transient oxygen depletion (starvation) during rapid acceleration.
2. **Stationary Microgrid Buffering:** Coupling of intermittent solar/wind electrolyzers with fuel cell stacks to balance fluctuating municipal electricity grids.
3. **Aerospace & Drone Propulsion:** Optimization of mass-specific power density ($W/kg$) and stoichiometric reactant utilization at high altitude conditions (sub-ambient atmospheric pressures and temperatures).
4. **Parametric Sensitivity in Manufacturing:** Quantifying how manufacturing tolerances (e.g., membrane thickness variance $\pm 5\,\mu m$, catalyst loading variance) impact stack-level power degradation.

---

## 4. Electrochemical physics and governing equations

A fuel cell converts the chemical energy stored in hydrogen ($H_2$) and oxygen ($O_2$) directly into electrical work through electrochemical redox reactions:
- **Anode Reaction:** $H_2 \rightarrow 2H^+ + 2e^-$
- **Cathode Reaction:** $\frac{1}{2}O_2 + 2H^+ + 2e^- \rightarrow H_2O + \text{Heat}$
- **Overall Reaction:** $H_2 + \frac{1}{2}O_2 \rightarrow H_2O + \text{Electrical Work} + \text{Heat}$

The actual operating cell output voltage $V_{cell}$ is lower than the thermodynamic equilibrium potential due to three fundamental irreversible overpotentials (losses):

$$V_{cell} = E_{Nernst} - \eta_{act} - \eta_{ohmic} - \eta_{conc}$$

For a stack consisting of $N$ cells connected in electrical series:
$$V_{stack} = N \cdot V_{cell}$$
$$P_{stack} = V_{stack} \cdot I = N \cdot V_{cell} \cdot I$$

```
Cell Voltage (V)
  ^
  │  E_Nernst (Open-Circuit Voltage ~ 1.2V)
  ├───────────────────┐
  │                   \   <- Activation Losses (Tafel kinetics / low current density)
  │                    \
  │                     \
  │                      \   <- Ohmic Losses (Linear resistance / medium current density)
  │                       \
  │                        \
  │                         \   <- Concentration Losses (Mass transport limit / high current)
  │                          \
  └───────────────────────────┴──────────────────────────────> Current Density i (A/cm²)
```

### 4.1 Thermodynamic Open-Circuit Voltage (Nernst Potential)

The ideal open-circuit voltage $E_{Nernst}$ is derived from the change in Gibbs free energy ($\Delta G$) for the hydrogen combustion reaction under operational temperature $T$ (in Kelvin) and partial pressures:

$$E_{Nernst} = 1.229 - 0.85 \times 10^{-3}(T - 298.15) + 4.3085 \times 10^{-5} \cdot T \cdot \left[ \ln(P_{H2}) + \frac{1}{2}\ln(P_{O2}) \right]$$

Where:
- $T$: Cell operating temperature in Kelvin ($K$).
- $P_{H2}$: Hydrogen partial pressure at the anode catalyst-gas interface ($\text{atm}$).
- $P_{O2}$: Oxygen partial pressure at the cathode catalyst-gas interface ($\text{atm}$).

### 4.2 Activation Overpotential (Electrochemical Kinetics)

Activation losses ($\eta_{act}$) represent the energy barrier required to initiate electron transfer at the catalyst surfaces (particularly the sluggish oxygen reduction reaction at the cathode). In the **Amphlett model**, $\eta_{act}$ is evaluated via semi-empirical parametric coefficients ($\xi_1, \xi_2, \xi_3, \xi_4$):

$$\eta_{act} = -\left[ \xi_1 + \xi_2 \cdot T + \xi_3 \cdot T \cdot \ln(C_{O2}) + \xi_4 \cdot T \cdot \ln(I) \right]$$

Where the dissolved oxygen concentration at the cathode catalyst interface $C_{O2}$ ($\text{mol}/\text{cm}^3$) obeys Henry's Law:

$$C_{O2} = \frac{P_{O2}}{5.08 \times 10^6 \cdot \exp(-498 / T)}$$

In the classic **Larminie-Dicks model**, activation loss is expressed via the fundamental Tafel relationship:
$$\eta_{act} = A \cdot \ln\left(\frac{I + I_n}{I_0}\right)$$
Where $A$ is the Tafel slope, $I_0$ is the exchange current, and $I_n$ represents the internal fuel crossover current.

### 4.3 Ohmic Overpotential (Proton & Electron Transport)

Ohmic losses ($\eta_{ohmic}$) stem from the combined internal electrical resistance to electron flow through bipolar plates and electrodes ($R_{contact}$), and ionic resistance to proton transfer across the polymer electrolyte membrane ($R_M$):

$$\eta_{ohmic} = I \cdot R_{internal} = I \cdot (R_M + R_{contact})$$

The membrane resistance $R_M$ depends on the membrane thickness $l$, active cross-sectional area $A_{cell}$, membrane water content $\lambda$, and temperature:

$$R_M = \frac{\rho_M \cdot l}{A_{cell}}$$

$$\rho_M = \frac{181.6 \cdot \left[ 1 + 0.03\left(\frac{I}{A_{cell}}\right) + 0.062\left(\frac{T}{303}\right)^2 \left(\frac{I}{A_{cell}}\right)^{2.5} \right]}{\left[ \lambda - 0.634 - 3\left(\frac{I}{A_{cell}}\right) \right] \cdot \exp\left[ 4.18\left(\frac{T - 303}{T}\right) \right]}$$

### 4.4 Concentration & Mass Transport Overpotential

At high current densities, reactants ($H_2$ and $O_2$) are consumed faster than diffusion can replenish them through the gas diffusion layers (GDL), causing reactant starvation at catalyst active sites:

$$\eta_{conc} = -B \cdot \ln\left(1 - \frac{J}{J_{max}}\right) = m \cdot \exp(n \cdot I)$$

Where:
- $J$: Current density ($I / A_{cell}$, $\text{A/cm}^2$).
- $J_{max}$: Maximum limiting current density ($\text{A/cm}^2$).
- $B$, $m$, $n$: Empirical mass transport and concentration coefficients.

---

### 4.5 Analytical and Empirical Static Models

OPEM implements four validated steady-state electrochemical models:

| Model | Classification | Inputs / Parameters | Distinctive Characteristic |
|---|---|---|---|
| **Amphlett Static Model** | Mechanistic / Semi-empirical | $T, P_{H2}, P_{O2}, A, l, \lambda, \xi_1..\xi_4, R_{contact}$ | **Gold-standard PEMFC model:** Formulated from the Ballard Mark IV stack; separates physical membrane resistivity from cathode kinetics. |
| **Larminie-Dicks Model** | Analytical / Tafel-based | $E_0, A, R_{internal}, m, n, I_{max}$ | Simplified parameterization requiring only fundamental electrochemical constants ($E_0, A, R$). |
| **Chamberlin-Kim Model** | Empirical | $E_0, b, R, m, n, I_{max}$ | Direct exponential fitting equation designed for rapid fitting against physical testbench polarization data. |
| **Saunders Model** | Analytical / DMFC & PEM | $T, P, \alpha, i_0, R_{cell}, J_{limit}$ | Accounts for temperature-dependent exchange current densities and alcohol crossover effects. |

---

### 4.6 Transient and Dynamic Models (Padullés Suite)

For real-time control, grid buffering, and automotive drive-cycle analysis, OPEM implements dynamic differential models that capture channel gas storage capacities, valve molar conductances, and transient time delays:

1. **Padullés Dynamic Model I:**
   Captures hydrogen and oxygen channel molar flow balances using ideal gas law and orifice dynamics:
   $$\frac{d P_{H2}}{dt} = \frac{R_{gas} T}{V_{anode}} \left( q_{H2}^{in} - q_{H2}^{out} - q_{H2}^{reacted} \right)$$
   Where the molar reaction rate is directly coupled to load current:
   $$q_{H2}^{reacted} = \frac{N \cdot I}{2 F}$$
2. **Padullés Dynamic Model II:**
   Extends Model I by incorporating water vapor partial pressure dynamics ($P_{H2O}$) inside the gas channels, accounting for cathode condensation and membrane humidification transients.
3. **Padullés-Hauer Dynamic Model:**
   Integrates an upstream **methanol reformer** subsystem that chemically converts liquid methanol into hydrogen gas via catalytic cracking and water-gas shift reactions:
   $$\text{Reformer transfer function:} \quad \frac{Q_{H2}(s)}{Q_{methanol}(s)} = \frac{1}{\tau_1 s + 1} \cdot \frac{1}{\tau_2 s + 1}$$
4. **Padullés-Amphlett Dynamic Model:**
   A hybrid state-of-the-art framework that drives the dynamic gas pressure states ($P_{H2}(t), P_{O2}(t)$) from Padullés directly into Amphlett's kinetic polarization equations, providing both transient fidelity and mechanistic electrochemical precision.

---

## 5. Software architecture and dependencies

OPEM is constructed in modern modular Python. The library structure separates mathematical formulations from the command-line interface, document exporters, and visualization engines:

```text
opem/
├── __init__.py                # Package root & semantic version definition
├── __main__.py                # CLI entry point (python3 -m opem)
├── Functions.py               # Shared numerical routines, input sanity validation, unit conversions
├── Params.py                  # Default parameter sets for standard commercial stacks
├── Static/                    # Steady-state polarization models
│   ├── Amphlett.py            # Mechanistic Ballard Mark IV PEMFC model
│   ├── Larminie_Dicks.py      # Analytical Tafel-based model
│   ├── Chamberline_Kim.py     # Empirical logarithmic-exponential fitting model
│   └── Saunders.py            # Temperature-dependent exchange model
├── Dynamic/                   # Time-dependent dynamic differential models
│   ├── Padulles1.py           # Single-species transient pressure dynamics
│   ├── Padulles2.py           # Multi-species (H2, O2, H2O) pressure dynamics
│   ├── Padulles_Hauer.py      # Integrated reformer + fuel cell stack model
│   └── Padulles_Amphlett.py   # Hybrid dynamic-mechanistic simulation
└── Plot.py                    # Matplotlib polarization curve generator
```

### Runtime dependencies

| Package | Minimum Version | Purpose in OPEM |
|---|---|---|
| `python` | $\ge 3.8$ (Target: 3.10) | Runtime language interpreter |
| `numpy` | $\ge 1.20.0$ | Vectorized array evaluation across current density spans |
| `scipy` | $\ge 1.7.0$ | Integration routines and numerical parameter estimation |
| `matplotlib` | $\ge 3.3.0$ | Generation of high-resolution polarization & power curves |
| `art` | $\ge 5.0$ | Terminal ASCII banner rendering for CLI reports |
| `mpi4py` | $\ge 3.1.3$ *(HPC Opt)* | Message Passing Interface binding for cluster-wide sweeps |
| `numba` | $\ge 0.56.0$ *(HPC Opt)* | LLVM Just-In-Time native compiler for electrochemical loops |

---

## 6. HPC performance characteristics and benchmarking relevance

### 6.1 The Single-Run vs. Parametric Sweep Paradigm

Running a single OPEM polarization curve evaluation (e.g. 100 current points from $0\,\text{A}$ to $50\,\text{A}$ in steps of $0.5\,\text{A}$) requires under $50\,\text{ms}$ on a modern CPU core. Consequently, executing a single run is an **insufficient test of an HPC cluster**.

In genuine computational science and industrial engineering, OPEM is deployed as a **high-throughput computing (HTC) / embarrassingly parallel HPC workload**:
1. **Multi-Parameter Uncertainty Quantification (UQ):** Sweeping 10 operating temperatures ($T \in [300, 360]\,\text{K}$), 10 hydrogen pressures ($P_{H2} \in [1, 5]\,\text{atm}$), 10 oxygen pressures ($P_{O2} \in [1, 5]\,\text{atm}$), and 10 membrane hydration states ($\lambda \in [10, 23]$) generates **$10,000$ distinct cell stack operating states**.
2. **Drive-Cycle Dynamic Simulations:** Simulating a 1,800-second WLTP vehicular drive cycle with 0.1-second time steps across a 400-cell stack requires millions of differential state evaluations.

```
+-----------------------------------------------------------------------------------------+
|                  HPC Benchmarking Metrics for OPEM Simulation Suite                    |
+-----------------------------------------------------------------------------------------+
| Metric                       | Formula                         | Units                  |
+------------------------------+---------------------------------+------------------------+
| Throughput                   | $N_{evals} / t_{wall}$          | evaluations / second   |
| Speedup                      | $S_p = t_{baseline} / t_{opt}$  | scalar multiplier      |
| Parallel Efficiency          | $E_p = S_p / p$                 | percentage (%)         |
| Physical Residual Drift      | $\max(|V_{opt} - V_{base}|)$    | Volts ($V$) (must < 1e-12) |
| Energy to Solution           | $\int P_{cluster}(t) dt$        | Watt-hours ($Wh$)      |
+-----------------------------------------------------------------------------------------+
```

---

## 7. Benchmark design for the three-node AMD EPYC cluster

The benchmark environment utilizes the dedicated cluster architecture established for the competition:
- **`headnode`:** 4 vCPUs (`0-3`), 16 GB RAM, Ubuntu 22.04.5 LTS, exports `$HOME` (`/home/ubuntu`) via NFS.
- **`compute001`:** 8 vCPUs (`0-7`), 32 GB RAM, AMD EPYC-Rome (`znver2`).
- **`compute002`:** 8 vCPUs (`0-7`), 32 GB RAM, AMD EPYC-Rome (`znver2`).
- **`compute003`:** 8 vCPUs (`0-7`), 32 GB RAM, AMD EPYC-Rome (`znver2`).
- **Total Compute Cores:** 24 high-performance compute cores across `compute001..003`.

```
                                 ┌─────────────────────────┐
                                 │        headnode         │
                                 │   4 vCPUs / Controller  │
                                 │   NFS Root: /home/...   │
                                 └────────────┬────────────┘
                                              │ NFS / SSH
                     ┌────────────────────────┼────────────────────────┐
                     │                        │                        │
                     ▼                        ▼                        ▼
           ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
           │    compute001    │     │    compute002    │     │    compute003    │
           │  8 vCPUs (0-7)   │     │  8 vCPUs (0-7)   │     │  8 vCPUs (0-7)   │
           │  EPYC-Rome AVX2  │     │  EPYC-Rome AVX2  │     │  EPYC-Rome AVX2  │
           └──────────────────┘     └──────────────────┘     └──────────────────┘
                     │                        │                        │
                     └────────────────────────┼────────────────────────┘
                                              ▼
                                ┌───────────────────────────┐
                                │ Total: 24 Parallel Cores  │
                                │ MPI Communicator (MPI4PY) │
                                │ Master-Worker Architecture│
                                └───────────────────────────┘
```

---

## 8. Baseline vs. Optimised compilation and acceleration strategy

To satisfy the competition requirements, two distinct implementation tracks are authored:

### 8.1 Track 1: Baseline Golden Reference (`baseline-cpython-reference`)
- Located in: `compilation_guide/baseline/README.md`
- **Compiler / Interpreter:** Standard system Python 3.10 CPython virtual environment (`$HOME/opem/envs/opem-baseline`).
- **Mathematical Libraries:** Default unvectorized / reference NumPy.
- **Execution Model:** Pure sequential loop execution on 1 core.
- **Purpose:** Establishes ground-truth electrochemical outputs ($V_{cell}$, $P_{cell}$, $\eta_{act}$, $\eta_{ohmic}$, $\eta_{conc}$) with zero floating-point approximation error, establishing the $1.00\times$ execution time baseline.

### 8.2 Track 2: Hardware-Tuned Optimised Acceleration (`optimised-avx2-numba-mpi`)
- Located in: `compilation_guide/optimisation/README.md`
- **Linear Algebra Acceleration:** NumPy compiled or linked against architecture-tuned OpenBLAS with explicit AMD Zen 2 (`znver2`) AVX2 and FMA SIMD vectorization.
- **Kernel Compilation:** Numba JIT (`@njit(fastmath=True, parallel=True)`) compiling the core mathematical equations ($\eta_{act}, \eta_{ohmic}, \eta_{conc}, E_{Nernst}$) directly into optimized x86-64 machine instructions, eliminating Python bytecode dispatch overhead.
- **Cluster Distributed Scaling:** High-performance MPI domain decomposition using `mpi4py` linked against OpenMPI 4.1.2. The parametric workload is partitioned evenly across the 24 cores of `compute001`, `compute002`, and `compute003`.
- **Hardware Affinity:** NUMA-aware core binding (`numactl --interleave=all` and OpenMPI `--bind-to core`).
- **Expected Speedup:** **$15\times$ to $24\times+$ throughput scaling** over single-core baseline while strictly enforcing a residual threshold of $\max(|V_{opt} - V_{base}|) < 10^{-12}\,\text{V}$.

### 8.3 Scientific Validation & MATLAB Integration (`validation_matlab/README.md`)
- Located in: `validation_matlab/README.md`
- **MATLAB Integration:** Direct connection between MATLAB and cluster Python environments via `pyenv` / `pyversion`.
- **Numerical Validation:** Cross-verification of cell voltage curves and residual tolerances ($< 10^{-12}\,\text{V}$).
- **Judges' Plotting:** Automated 300-DPI publication figures of polarization and power curves.

---

## 9. Recommended experiment workflow

```
┌────────────────────────────────────────────────────────────────────────┐
│ 1. ENVIRONMENT AUDIT                                                   │
│    Inspect headnode & compute001..003 CPU topology, NFS & Python stack │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ 2. BASELINE DEPLOYMENT (`compilation_guide/baseline/README.md`)        │
│    Create virtualenv, install pinned OPEM, run Golden Reference test   │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ 3. BASELINE BENCHMARK EXECUTION                                        │
│    Execute 1,000-point parametric sweep sequentially; log t_base       │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ 4. OPTIMISED COMPILATION (`compilation_guide/optimisation/README.md`)  │
│    Build AVX2 OpenBLAS, install Numba JIT & mpi4py over OpenMPI 4.1.2  │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ 5. DISTRIBUTED CLUSTER EXECUTION                                       │
│    Launch 24-core parallel sweep across compute001..003 via mpirun    │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼─────────────────────────────────────┐
│ 6. VALIDATION & SPEEDUP ANALYSIS                                       │
│    Compute speedup multiplier, parallel efficiency, and residual drift │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 10. Evidence collection and directory organisation

All experimental files, logs, and datasets are organized under `$HOME/opem/`:

```text
/home/ubuntu/opem/
├── source/
│   └── opem/                          # Cloned pinned OPEM repository
├── envs/
│   ├── opem-baseline/                 # Isolated Python venv for baseline
│   └── opem-optimised/                # Isolated Python venv with Numba + mpi4py
├── benchmarks/
│   ├── golden_reference_amphlett.py   # Baseline single-case verification script
│   ├── sweep_baseline.py              # Sequential baseline parametric benchmark
│   ├── opem_jit_kernels.py            # High-performance Numba JIT equations
│   └── sweep_mpi_cluster.py           # 24-core MPI distributed benchmark
├── runs/
│   ├── baseline/                      # Baseline output CSVs, polarization plots, logs
│   └── optimised/                     # 24-core parallel output CSVs, speedup logs
└── logs/
    ├── baseline_check.log
    ├── baseline_benchmark.log
    ├── optimised_build.log
    └── cluster_24core_mpi.log
```

---

## 11. Important experimental controls and scientific validation

When reporting benchmarking results for the student cluster competition, three controls must be strictly documented:

1. **Energy Conservation and Voltage Residual:**  
   Optimized mathematical kernels must produce physically identical polarization voltages. Floating-point reordering from `-ffast-math` or SIMD vectorization must not introduce a voltage deviation exceeding $10^{-9}\,\text{V}$:
   $$\Delta V_{max} = \max_k |V_{optimized}(k) - V_{baseline}(k)| < 1.0 \times 10^{-9}\,\text{V}$$
2. **Thermal & Pressure Boundaries:**  
   Operating parameters must remain within physically viable fuel cell limits:
   - Operating temperature: $298.15\,\text{K} \le T \le 368.15\,\text{K}$ (above $100^\circ\text{C}$ Nafion membranes dehydrate without external pressurization).
   - Reactant pressures: $1.0\,\text{atm} \le P_{H2}, P_{O2} \le 5.0\,\text{atm}$.
   - Current density: Must not exceed the concentration limiting current $J_{max}$ to prevent mathematical singularities ($\ln(1 - J/J_{max})$ where $J \ge J_{max}$).
3. **Execution Timing Rigor:**  
   Execution timers must strictly measure computational loop time (excluding Python interpreter startup and Matplotlib PNG disk rendering time).

---

## 12. Known considerations, edge cases, and limitations

1. **Logarithm of Zero Singularity:**  
   At zero current ($I = 0\,\text{A}$), activation overpotential formulations containing $\ln(I)$ evaluate to $-\infty$. OPEM handles this boundary condition by initializing current sweeps at a small positive threshold (e.g. $I_{start} = 0.01\,\text{A}$ or $0.1\,\text{A}$).
2. **NFS Virtualenv Locking:**  
   Python virtual environments stored on NFS mounts can encounter file locking issues if pip is invoked concurrently from multiple nodes. All package installations and environment activations must be executed centrally on `headnode`.
3. **OpenMPI Process Pinning:**  
   When launching 24 MPI ranks across 3 nodes with 8 vCPUs each, explicit binding flags (`--bind-to core --map-by core`) prevent the OS scheduler from bouncing worker threads across NUMA nodes.

---

## 13. Glossary of electrochemical and HPC terms

| Term | Definition |
|---|---|
| **PEMFC** | Proton Exchange Membrane Fuel Cell; utilizes a solid polymer electrolyte membrane (e.g. Nafion) conducting $H^+$ protons. |
| **Polarization Curve** | Fundamental characteristic curve plotting cell voltage ($V$) as a function of output current density ($i$). |
| **Nernst Equation** | Fundamental thermodynamic equation defining reversible open-circuit voltage under arbitrary temperature and pressures. |
| **Tafel Equation** | Kinetic equation relating electrochemical reaction rate (current) to overpotential at electrode catalyst interfaces. |
| **Ohmic Loss** | Voltage loss caused by internal resistance to electron transport through conductors and proton transport through the membrane. |
| **Mass Transport Loss** | Voltage cliff occurring at high current density when reactant consumption outpaces gas diffusion. |
| **Numba JIT** | Just-In-Time compiler translating decorated Python and NumPy code directly into native LLVM/x86-64 machine instructions. |
| **MPI4PY** | Python wrapper providing MPI standard bindings for distributed cluster communication across compute nodes. |

---

## 14. Official documentation and references

- **OPEM Source Repository:** [https://github.com/ECSIM/opem](https://github.com/ECSIM/opem)
- **ECSIM Research Portal:** [https://ecsim.site](https://ecsim.site)
- **JOSS Publication:** Haghighi, S., et al. (2018). *OPEM: Open Source PEM Cell Simulation Tool*. Journal of Open Source Software, 3(27), 676.
- **Amphlett Benchmark Paper:** Amphlett, J. C., et al. (1995). *Performance modeling of the Ballard Mark IV solid polymer electrolyte fuel cell*. Journal of the Electrochemical Society, 142(1), 1-8.
- **Larminie & Dicks Textbook:** Larminie, J., Dicks, A. (2003). *Fuel Cell Systems Explained*. 2nd Edition, John Wiley & Sons.
- **Padullés Dynamic Model:** Padullés, J., et al. (2000). *An integrated SOFC plant dynamic model for power systems simulation*. Journal of Power Sources, 86(1-2), 495-500.
