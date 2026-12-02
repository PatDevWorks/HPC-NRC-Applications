# Electrochemical Models and Governing Formulations in OPEM

This document details the theoretical and mathematical foundations of all static and dynamic models implemented in OPEM (Open-Source PEM Fuel Cell Simulation Tool).

---

## 1. Static Electrochemical Models

### 1.1 Amphlett Static Model (Ballard Mark IV)

The Amphlett model combines mechanistic electrochemical principles with semi-empirical parameters derived from experimental data of the Ballard Mark IV fuel cell stack.

#### Governing Cell Voltage Equation
$$V_{cell} = E_{Nernst} - \eta_{act} - \eta_{ohmic} - \eta_{conc}$$

#### 1. Thermodynamic Reversible Potential ($E_{Nernst}$)
$$E_{Nernst} = 1.229 - 0.85 \times 10^{-3}(T - 298.15) + 4.3085 \times 10^{-5} \cdot T \cdot \left[ \ln(P_{H2}) + \frac{1}{2} \ln(P_{O2}) \right]$$
- $T$: Temperature in Kelvin ($K$).
- $P_{H2}$, $P_{O2}$: Partial pressures of hydrogen and oxygen ($\text{atm}$).

#### 2. Activation Overpotential ($\eta_{act}$)
$$\eta_{act} = -\left[ \xi_1 + \xi_2 \cdot T + \xi_3 \cdot T \cdot \ln(C_{O2}) + \xi_4 \cdot T \cdot \ln(I) \right]$$
- Dissolved oxygen concentration at the cathode interface:
  $$C_{O2} = \frac{P_{O2}}{5.08 \times 10^6 \cdot \exp(-498 / T)}$$
- Parametric coefficients (Ballard Mark IV):
  $$\xi_1 = -0.948, \quad \xi_2 = 0.00312, \quad \xi_3 = 7.4 \times 10^{-5}, \quad \xi_4 = -1.87 \times 10^{-4}$$

#### 3. Ohmic Overpotential ($\eta_{ohmic}$)
$$\eta_{ohmic} = I \cdot (R_M + R_{contact})$$
$$R_M = \frac{\rho_M \cdot l}{A}$$
$$\rho_M = \frac{181.6 \cdot \left[ 1 + 0.03 \left(\frac{I}{A}\right) + 0.062 \left(\frac{T}{303}\right)^2 \left(\frac{I}{A}\right)^{2.5} \right]}{\left[ \lambda - 0.634 - 3 \left(\frac{I}{A}\right) \right] \cdot \exp\left[ 4.18 \left(\frac{T - 303}{T}\right) \right]}$$
- $l$: Membrane thickness ($\text{cm}$).
- $A$: Active area ($\text{cm}^2$).
- $\lambda$: Membrane hydration parameter ($10 \le \lambda \le 23$).

#### 4. Concentration Overpotential ($\eta_{conc}$)
$$\eta_{conc} = -B \cdot \ln\left(1 - \frac{J}{J_{max}}\right)$$
- $J = I / A$: Current density ($\text{A/cm}^2$).
- $J_{max}$: Limiting current density.
- $B$: Mass transfer coefficient ($\text{V}$).

---

### 1.2 Larminie-Dicks Model

A semi-empirical model based on classic Tafel kinetics and internal resistance:
$$V_{cell} = E_0 - A \cdot \ln\left(\frac{i + i_n}{i_0}\right) - i \cdot r - m \cdot \exp(n \cdot i)$$

Where:
- $E_0$: Reversible open-circuit voltage ($V$).
- $A$: Slope of the Tafel line ($\text{V}$).
- $i_0$: Exchange current density ($\text{A/cm}^2$).
- $i_n$: Internal fuel crossover current ($\text{A/cm}^2$).
- $r$: Area-specific internal resistance ($\Omega \cdot \text{cm}^2$).
- $m, n$: Mass transport coefficients.

---

### 1.3 Chamberlin-Kim Model

An empirical equation widely used for non-linear curve fitting against laboratory polarization test benches:
$$V_{cell} = E_0 - b \cdot \ln(i) - R \cdot i - m \cdot \exp(n \cdot i)$$

---

## 2. Dynamic Models (Padullés Suite)

Dynamic models capture time-dependent pressure transitions in gas supply manifolds during sudden changes in current draw.

### 2.1 Padullés Dynamic Model I
Models molar channel storage via the ideal gas law:
$$\frac{d P_{H2}}{dt} = \frac{R T}{V_{anode}} \left( q_{H2}^{in} - q_{H2}^{out} - q_{H2}^{reacted} \right)$$
$$q_{H2}^{out} = K_{H2} \cdot P_{H2}$$
$$q_{H2}^{reacted} = \frac{N \cdot I}{2 F}$$
- $K_{H2}$: Anode valve molar constant ($\text{kmol} \cdot (\text{atm} \cdot \text{s})^{-1}$).
- $F$: Faraday's constant ($96485\,\text{C/mol}$).

### 2.2 Padullés Dynamic Model II
Adds the dynamic mass balance equation for water vapor in the cathode channel:
$$\frac{d P_{H2O}}{dt} = \frac{R T}{V_{cathode}} \left( q_{H2O}^{produced} - q_{H2O}^{out} \right)$$
$$q_{H2O}^{produced} = \frac{N \cdot I}{2 F}$$

### 2.3 Padullés-Hauer Dynamic Model
Couples a methanol catalytic steam reforming unit upstream of the PEM stack:
$$\text{Reformer Reaction:} \quad \text{CH}_3\text{OH} + \text{H}_2\text{O} \xrightarrow{\text{catalyst}} \text{CO}_2 + 3\text{H}_2$$
The dynamic time lag of hydrogen delivery is represented by a second-order transfer function:
$$\frac{q_{H2}(s)}{q_{methanol}(s)} = \frac{1}{(\tau_1 s + 1)(\tau_2 s + 1)}$$
Where $\tau_1, \tau_2$ are reformer thermodynamic time constants.

### 2.4 Padullés-Amphlett Hybrid Dynamic Model
Combines the dynamic pressure trajectories $P_{H2}(t)$ and $P_{O2}(t)$ obtained from Padullés differential equations with the high-fidelity Amphlett kinetic polarization formulation at every simulation time step.
