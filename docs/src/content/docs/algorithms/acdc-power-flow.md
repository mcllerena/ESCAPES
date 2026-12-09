---
title: Sequential and unified AC/DC power flow
description: LCC AC/DC equations, coupling strategies, and solver workflows in ESCAPES.
---

ESCAPES supports two ways to couple two-terminal line-commutated converter (LCC)
links to the AC network. Select an approach through `NewtonRaphsonACPF`:

```python
from escapes import load_system
from escapes.solvers import NewtonRaphsonACPF

system = load_system("case01_flow.ntw")
sequential = NewtonRaphsonACPF(approach="sequential").solve(system)
unified = NewtonRaphsonACPF(approach="unified").solve(system)
```

Both approaches use the AC Newton–Raphson solver, the same normalized LCC
terminal model, and the same LTC, phase-shifting transformer, and switched-shunt
control updates. Their difference is how the AC and DC equations are coupled:
the sequential approach alternates converged AC solves and link solves, while
the unified approach includes AC and DC states in one Newton system.

The workflows below are based on the sequential and unified techniques in
J. Arrillaga and N. R. Watson, *Computer Modelling of Electrical Power
Systems*, 2nd ed. (Wiley), Chapter 5, §5.3.2. The diagrams describe the
implemented ESCAPES workflows, not a literal reproduction of the book's figures.
The implemented terminal equivalent is intentionally smaller than the book's
general converter model: its per-link state is the DC current and one
regulating variable per converter (its on-load tap or its angle), with
transformer and commutation data supplied by the PWF or NTW case.

## Shared equations and conventions

### AC network balance

Let $P_i^{\mathrm{calc}}$ and $Q_i^{\mathrm{calc}}$ be the AC injections
calculated from the network admittance matrix. The AC state consists of
non-reference voltage angles $\theta$ and PQ-bus voltage magnitudes $V$.
Converter powers are added to the specified injections at their AC terminal
buses:

$$
\Delta P_i =
P_i^{\mathrm{gen}} - P_i^{\mathrm{load}}
+ P_i^{\mathrm{dc,inj}} - P_i^{\mathrm{calc}},
\qquad i \in \mathcal{N}_{\mathrm{nonref}},
$$

$$
\Delta Q_i =
Q_i^{\mathrm{gen}} - Q_i^{\mathrm{load}}
+ Q_i^{\mathrm{dc,inj}} + Q_i^{\mathrm{shunt}}
+ Q_i^{\mathrm{svc}} - Q_i^{\mathrm{calc}},
\qquad i \in \mathcal{N}_{\mathrm{PQ}}.
$$

The reference bus angle and magnitude remain fixed. PV-bus magnitudes are
specified; if generator reactive limits are reached, the AC solver clamps the
reactive output and changes the bus to PQ.

### LCC terminal and link equations

For each link, $r$ denotes its rectifier and $i$ its inverter. The DC state of
a link is

$$
x_{\mathrm{dc}} =
\begin{bmatrix}
I_d & u_r & u_i
\end{bmatrix}^{T},
$$

where $I_d$ is the DC current in kA and $u_e$ is converter $e$'s regulating
variable. As in ANAREDE, a converter with a tap range ($T_{\min}$, $T_{\max}$
in PWF `DCCV`, or the NTW tap limits) regulates its **on-load tap** $a_e$ while
its angle is held at the desired value (`DCCV` $D_{\mathrm{sp}}$). If the tap
reaches a limit, it is fixed there and the converter regulates its **angle**
within $[D_{\min}, D_{\max}]$ instead. A converter without a tap range keeps
its tap and regulates its angle.

The converter tap is on the AC side, so the valve-side line-to-line voltage of
each bridge is

$$
E_e = \frac{V_{\mathrm{base},e}\, r_e\, |V_{\mathrm{ac},e}|}{a_e},
\qquad r_e = \frac{V_{\mathrm{sec,rated},e}}{V_{\mathrm{base},e}}.
$$

Both terminals use the same form, with the firing angle $\alpha_r$ for the
rectifier and the extinction angle $\gamma_i$ for the inverter:

$$
V_{d,e} =
\frac{3\sqrt{2}}{\pi} n_e E_e \cos\varphi_e
- \frac{3}{\pi} n_e X_{c,e} I_d,
\qquad \varphi_r=\alpha_r,\ \varphi_i=\gamma_i .
$$

$n_e$ is the number of six-pulse bridges and $X_{c,e}$ the commutation
reactance per bridge in ohms. The PWF percentage reactance is converted with
$X_c=(X_c[\%]/100)V_{\mathrm{sec,rated}}^2/S_{\mathrm{transformer}}$.
Multiplying kV by kA gives MW.

For link resistance $R_d$, the DC line equation is

$$
r_{\mathrm{line}} =
\frac{V_{d,r}-V_{d,i}-R_d I_d}{V_{\mathrm{nom}}}=0.
$$

The overlap angle $\mu_e$ and the reactive requirement follow from the
commutation equation and the exact LCC power factor:

$$
\cos(\varphi_e+\mu_e)=\cos\varphi_e-\frac{\sqrt{2}X_{c,e}I_d}{E_e},
$$

$$
P_{d,e}=V_{d,e}I_d,
\qquad
Q_{d,e}=|P_{d,e}|
\frac{2\mu_e+\sin2\varphi_e-\sin2(\varphi_e+\mu_e)}
{\cos2\varphi_e-\cos2(\varphi_e+\mu_e)}.
$$

ESCAPES maps these to AC bus injections using its generation-positive sign
convention:

$$
P_{r}^{\mathrm{dc,inj}}=-P_{d,r},
\qquad
P_{i}^{\mathrm{dc,inj}}=+P_{d,i},
\qquad
Q_{e}^{\mathrm{dc,inj}}=-Q_{d,e}.
$$

Thus $P_{d,r}-P_{d,i}=R_d I_d^2$ when the line equation is satisfied.

Each link contributes one line residual and one control residual per terminal,
for three residual equations in total:

$$
r_{P,e} =
\frac{V_{d,e}I_d-P_e^{\mathrm{sp}}}
{S_{\mathrm{base}}},
\qquad
r_{I,e} =
\frac{I_d-I_e^{\mathrm{sp}}}{S_{\mathrm{base}}/V_{\mathrm{nom}}},
$$

$$
r_{V,e} =
\frac{V_{d,t(e)}-V_e^{\mathrm{sp}}}{V_{\mathrm{nom}}},
\qquad
r_{\alpha,e} =
\frac{\varphi_e-\varphi_e^0}{90}.
$$

In $r_{V,e}$, $t(e)$ is the controlled DC terminal, which is not necessarily
the converter's own. For PWF, the pole's slack converter (`DCCV` `F`) holds
the voltage of the pole's type-1 `DCBA` bus. The other converter keeps its
`DCCV` power (`P`, MW) or current control (`C`, A converted to kA). The slack
converter's own `Vsp` is used only for mode changes and is not enforced.
Without a slack flag, the converter on the type-1 bus takes the voltage
control. NTW DCLINK control type 3 maps to rectifier constant power and
inverter control of the rectifier-side DC voltage (`VSPEC_KV`). Other NTW
control types are rejected. Disabled `DELO` links are excluded, and HiMVAr mode
fixes the tap at the HiMVAr value.

### DC quantities and per-unit bases

The AC network is solved in per-unit on the system base $S_{\mathrm{base}}$
(PWF `DCTE.BASE`, or the NTW header base). The LCC equations are not converted
to a separate DC per-unit system; they are evaluated in **physical units**, so
no DC voltage, current, or impedance base is needed to compute the converter
state:

| Quantity | Unit in the equations | Source conversion |
| --- | --- | --- |
| DC voltage $V_d$, setpoints $V^{\mathrm{sp}}$ | kV | PWF `DCBA.Vd` and NTW `VSPEC_KV` are already kV |
| DC current $I_d$, setpoints $I^{\mathrm{sp}}$ | kA | PWF `DCNV` rated current and `DCCV` current setpoints are A, divided by 1000 |
| DC power $P_d$, setpoints $P^{\mathrm{sp}}$ | MW | kV × kA = MW |
| Line resistance $R_d$ | Ω | PWF `DCLI.R`, NTW `RL_OHM`; Ω × kA = kV and Ω × kA² = MW |
| Commutation reactance $X_c$ | Ω per bridge | PWF: $X_c[\%]/100 \cdot V_{\mathrm{sec,rated}}^2/S_{\mathrm{transformer}}$; NTW `XTRFC_PU` already holds ohms |
| Valve-side voltage $E$ | kV | AC base kV × transformer ratio × $\lvert V_{\mathrm{ac}}\rvert$ (p.u.) / tap |
| Converter tap $a$, AC voltage $\lvert V_{\mathrm{ac}}\rvert$ | p.u. | HiMVAr taps written as integers (e.g. `975`) become 0.975 |
| Angles $\alpha$, $\gamma$, $\mu$ | degrees | — |

Per-unit enters only at two boundaries:

1. **AC/DC interface.** The converter powers are converted to AC injections on
   the system base, $P^{\mathrm{dc,inj}}/S_{\mathrm{base}}$ and
   $Q^{\mathrm{dc,inj}}/S_{\mathrm{base}}$, before they enter the AC mismatch
   equations.
2. **Residual scaling.** Each DC residual is divided by a base so that it is
   comparable with the AC mismatches in one Newton system: power residuals by
   $S_{\mathrm{base}}$, voltage residuals by the link's nominal DC voltage
   $V_{\mathrm{nom}}$ (PWF `DELO.V`, NTW `VNOM_KV`), current residuals by
   $S_{\mathrm{base}}/V_{\mathrm{nom}}$, and fixed-angle residuals by 90°. These
   are the common DC per-unit bases of Arrillaga and Watson
   ($P_{\mathrm{base}}=S_{\mathrm{base}}$,
   $I_{\mathrm{base}}=S_{\mathrm{base}}/V_{\mathrm{base}}$), applied to the
   residuals rather than to the stored quantities. The unified DC convergence
   test uses
   $\max(10^{-5}, \epsilon_P/S_{\mathrm{base}}, \epsilon_Q/S_{\mathrm{base}})$.

Because $V_{\mathrm{nom}}$ is per link, very different link scales share the
same residual magnitudes. The Alumar smelter links (`DELO.V` = 1 kV, about
265 kA) and the 800 kV Belo Monte poles (about 1.1 kA) both produce O(1)
scaled residuals. A DC voltage reported by ANAREDE in p.u. is
$V_d/V_{\mathrm{nom}}$; for example, 578.2 kV on a 600 kV link is 0.964 p.u.

Two PWF base fields are read but not used in the equations. `DCTE.DASE`
(default DC power base) equals `BASE` (100) in the supplied case, so using
$S_{\mathrm{base}}$ for the power residuals is numerically identical there.
`DELO.P` (the link's rated power) is kept as link data.

As a check of the units, the Alumar L1 link in ANAREDE carries 264,903.6 A
(264.9036 kA). The terminal voltages are 1.012 kV and 0.2938 kV, giving
1.012 × 264.9036 = 268.0 MW and 0.2938 × 264.9036 = 77.8 MW. The loss
0.00271 Ω × 264.9036² kA² = 190.2 MW matches the difference between the
terminal powers.

## Sequential approach

The sequential approach first solves every LCC link at the case's AC
voltages and uses those converter injections in the first AC solve. An AC-only
solve without converter injections is a different operating point and can be
infeasible for HVDC-dominated systems. At each coupling iteration it then
solves every LCC link at the current AC terminal voltages, adds the resulting
real/reactive injections to the terminal buses, and solves the AC network
again. The updated AC voltage state is used on the next link solve.
This follows the alternating AC/DC intent of the shared $P$, $Q$, DC workflow,
but each AC subproblem is solved with the full ESCAPES Newton–Raphson solver
rather than separate fast-decoupled P and Q passes.

For a link, its inner nonlinear least-squares problem solves

$$
\mathbf{r}_{\mathrm{link}}(I_d,u_r,u_i;V_r,V_i)
=
\begin{bmatrix}
r_{\mathrm{line}} &
r_{\mathrm{control},r} &
r_{\mathrm{control},i}
\end{bmatrix}^{T}
\simeq \mathbf{0}.
$$

The AC solve then solves

$$
\begin{bmatrix}
\Delta P_{\mathrm{nonref}} \\
\Delta Q_{\mathrm{PQ}}
\end{bmatrix}
=
\begin{bmatrix}
H & N \\
M & L
\end{bmatrix}
\begin{bmatrix}
\Delta\theta_{\mathrm{nonref}} \\
\Delta V_{\mathrm{PQ}}
\end{bmatrix},
$$

using the full polar-coordinate Newton Jacobian. Let $V^{(k)}$ be the AC
magnitude vector and $S_{\mathrm{dc}}^{(k)}$ the aggregate converter injections
in MW/MVAr. The outer stopping tests are

$$
\max_i |V_i^{(k)}-V_i^{(k-1)}| \le \epsilon,
\qquad
\|S_{\mathrm{dc}}^{(k)}-S_{\mathrm{dc}}^{(k-1)}\|_{\infty}
\le \epsilon S_{\mathrm{base}},
$$

and no tap, phase-shift, or switched-shunt control may have changed. The first
injection comparison is against the DC-first seed. If the case contains no active LCC links,
the method returns the AC solution without entering the coupling loop.

```mermaid
flowchart TD
    A["PowerFlowCase (PWF or NTW)"] --> B["Normalize available LCC terminals and controls"]
    B --> C["Initialize LTC taps, phase shifts, and shunt injections"]
    C --> D["Solve links at case AC voltages, then the<br/>AC Newton–Raphson with those injections"]
    D --> E{"Any active LCC links?"}
    E -- "No" --> Z["Return AC/DC result with AC solution"]
    E -- "Yes" --> F["At current AC terminal voltages, solve each link<br/>for Id and converter taps or angles"]
    F --> G["Calculate Pdc and Qdc terminal injections"]
    G --> H["Solve AC Newton–Raphson with converter injections<br/>using the previous AC state as the start"]
    H --> I["Measure bus-voltage and converter-injection changes"]
    I --> J["Apply one LTC, phase-shifter, and switched-shunt control step"]
    J --> K{"Voltage and injection tests pass<br/>and controls are unchanged?"}
    K -- "Yes" --> L["Re-solve links at final AC voltages; build result"]
    L --> Z
    K -- "No; iterations remain" --> F
    K -- "No; iteration limit reached" --> M["Raise convergence error"]
```

## Unified approach

The unified approach puts the AC state and each link's three DC variables into
one Newton solve. The combined state and zero equations are

$$
x =
\begin{bmatrix}
\theta_{\mathrm{nonref}} &
V_{\mathrm{PQ}} &
I_{d,1},u_{r,1},u_{i,1} &
\cdots
\end{bmatrix}^{T},
$$

$$
F(x)=
\begin{bmatrix}
\Delta P_{\mathrm{nonref}} \\
\Delta Q_{\mathrm{PQ}} \\
r_{\mathrm{line},1},r_{\mathrm{control},r,1},r_{\mathrm{control},i,1}\\
\vdots
\end{bmatrix}
=\mathbf{0}.
$$

For each link, converter injections depend on both AC terminal magnitudes and
the DC variables. Consequently the Jacobian has AC/DC coupling blocks:

$$
J =
\begin{bmatrix}
J_{\mathrm{AC}}+J_{\mathrm{AC},V_{\mathrm{term}}}
& J_{\mathrm{AC},x_{\mathrm{dc}}} \\
J_{\mathrm{dc},V_{\mathrm{term}}}
& J_{\mathrm{dc},x_{\mathrm{dc}}}
\end{bmatrix}.
$$

$J_{\mathrm{AC}}$ is the sparse polar AC Newton Jacobian. The terminal/DC
coupling derivatives are computed by centered finite differences of the
implemented link residuals and converter injections. With the AC Jacobian
defined for calculated injections and the DC residuals defined as physical
residuals, the Newton correction is assembled as

$$
J\Delta x =
\begin{bmatrix}
\Delta P_{\mathrm{nonref}} \\
\Delta Q_{\mathrm{PQ}} \\
-r_{\mathrm{dc}}
\end{bmatrix},
\qquad x^{(k+1)}=x^{(k)}+\lambda\Delta x.
$$

The line search halves $\lambda$ until the state is valid and the combined
residual decreases (or the minimum scale is reached). AC active and reactive
mismatches use the configured AC tolerances. DC residuals use

$$
\|r_{\mathrm{dc}}\|_{\infty}
\le \max\left(10^{-5},
\frac{\epsilon_P}{S_{\mathrm{base}}},
\frac{\epsilon_Q}{S_{\mathrm{base}}}\right).
$$

The link variables are seeded by solving each link at the starting AC
voltages. The angle warm start includes the seeded converter power, and each
later outer iteration starts from the previous solution. After the combined
Newton solve, converter taps that would leave their range are fixed at the
limit and switched to angle regulation, and discrete and phase controls are
updated. The outer unified loop repeats the combined solve until nothing
changes, or raises a convergence error when its iteration limit is exhausted.

```mermaid
flowchart TD
    A["PowerFlowCase (PWF or NTW)"] --> B["Normalize active LCC links and initialize controls"]
    B --> C["Build combined AC/DC state<br/>θnonref, VPQ, Id, ur, ui (seeded from a link solve)"]
    C --> D["Calculate AC injections, LCC terminal powers,<br/>and all AC/DC residuals"]
    D --> E{"AC mismatches and DC residuals<br/>within tolerance?"}
    E -- "No" --> F["Assemble sparse AC Jacobian and<br/>finite-difference AC/DC coupling blocks"]
    F --> G["Solve combined Newton correction"]
    G --> H["Backtracking line search for a valid<br/>residual-reducing state"]
    H --> C
    E -- "Yes" --> I["Enforce converter tap limits; update LTC,<br/>phase-shift, and switched-shunt controls"]
    I --> J{"Any control changed?"}
    J -- "Yes; iterations remain" --> C
    J -- "No" --> K["Build unified AC/DC result"]
    J -- "Yes; limit reached" --> L["Raise convergence error"]
```

## Shared transformer and shunt controls

Both approaches initialize control overrides from the case and update them
after an AC solve:

- **LTC transformer:** if the controlled bus voltage is outside its limits,
  move one discrete tap step,
  $\Delta a=(a_{\max}-a_{\min})/\max(N_{\mathrm{tap}},1)$, and clamp the tap
  to $[a_{\min},a_{\max}]$. The tap is on the from side
  ($V_{\mathrm{from}} = a V_{\mathrm{to}}$), so raising it lifts from-side
  voltages and lowers to-side voltages. A remote controlled bus is assigned to
  the side it reaches in fewer branches without passing through the
  transformer.
- **Phase-shifting transformer:** the controlled flow is the power leaving the
  measurement bus (`DCTR` `Ext`) into the branch. Within the active-power
  tolerance no correction is made. Otherwise
  $\Delta\phi=(P_{\mathrm{sp}}-P_{ij})/(\partial P_{ij}/\partial\phi)$, limited
  to $\pm5^\circ$ and clamped to the phase bounds. The first sensitivity is
  $$
  \frac{\partial P_{ij}}{\partial\phi}
  \approx
  -\frac{|V_i||V_j|}{x_{ij}}
  \cos(\theta_i-\theta_j-\phi)
  S_{\mathrm{base}}\frac{\pi}{180};
  $$
  later steps use the secant from the previous move, which includes the rest
  of the network's series impedance.
- **Switched shunt:** when the controlled voltage leaves its band, step
  reactive injection by an available bank increment and clamp the total to the
  range represented by the available banks.

LTCs and switched shunts are locked once they reverse direction, which stops
hunting when a step is wider than the voltage band. These are discrete or
external control updates, not extra continuous state variables in the AC/DC
Newton system.

## Convergence on the Brazilian `case01_flow.pwf` case

The full ONS case (12,617 buses, 15 available LCC links) converges with both
approaches. The sequential method takes 15 outer iterations, about 10–20 s,
and so does the unified method. The changes that made this possible were
found by comparing ESCAPES bus by bus and branch by branch with the ANAREDE
`DBAR`, `DLIN`, and HVDC result reports.

**Network model (PWF parser and AC solver)**

- *Switched shunts.* `DBSH` bus banks and line reactors (about 73 GVAr,
  mostly line reactors) are applied in every solve. A line reactor connects at
  its `Extr` bus and only while its circuit is in service.
- *DLIN circuit numbers* are read from columns 16–17, so circuits 10–99 keep
  their identity.
- *Disconnected buses.* A `DBAR` bus in state `D` is out of service, together
  with every branch, load, generator, and shunt attached to it.
- *Bypassed series compensators.* A `DCSC` with its bypass closed (`B = L`)
  is a zero-impedance connection, not an open circuit.
- *Phase-shift sign.* ANAREDE's positive `Phs` advances the from side; the
  model uses the MATPOWER convention, so `Phs` is negated, and the `DCTR`
  phase limits are negated and swapped. With converter injections fixed at
  ANAREDE's values, all compared branch flows then match within 3.4 MW.

**Newton–Raphson numerics**

- *SVC Jacobian.* SVC derivatives are placed in the reactive-mismatch rows.
  An SVC at a limit acts as a fixed susceptance at its own terminal.
- *Step limits (`DOPC STEP`).* The whole correction is scaled so that its
  largest angle or voltage component meets the limit. Clipping components
  independently rotates the Newton direction and stalls the line search.

**HVDC model**

- *Pole controls.* The slack converter holds the type-1 DC bus voltage, and
  converter taps regulate with angles at `Dsp`, as described above.
- *Converter equations.* These use the valve-side voltage $E_e$ with the tap
  dividing, the inverter commutation drop with a minus sign, and the exact
  $Q$ with overlap. At ANAREDE's AC voltages, currents, terminal powers,
  reactive powers, overlap angles, and taps match the ANAREDE converter report
  within report rounding.

**Outer-loop controls**

- LTC tap direction, anti-hunting locks, and PST secant updates with the
  measurement terminal, as described above.
- In the unified method, generator reactive limits persist when converter
  injections are added.

**Coupling strategy**

- The sequential method uses a DC-first seed instead of an AC-only first
  solve; without HVDC transfers the AC network alone cannot carry the case.
- The unified method uses seeded link variables, an angle warm start that
  includes converter power, and warm-started outer iterations. Inner solves
  then take a few Newton iterations instead of 26 from a cold start.

With `print_iterations=True`, the AC/DC solvers print one table with a row per
outer iteration. Each row holds the converged mismatches of that iteration's
AC solve and the largest angle and voltage changes from the previous row. The
solve time is available as `result.solve_time_seconds`.

Non-convergence is reported, not raised. Every solver (NR, fast-decoupled,
sequential, and unified) returns its last iterate with `result.converged` set
to `False` and the reason in `result.message`. With `print_iterations=True` it
also prints the iterations and a `Did not converge after … s: …` line.
Invalid input data and numerical failures, such as a singular Jacobian, still
raise `PowerFlowError`.

```python
from escapes import load_system
from escapes.solvers import NewtonRaphsonACPF

system = load_system("tests/data/pwf/case01_flow.pwf")
result = NewtonRaphsonACPF(
    max_iterations=20, print_iterations=True, approach="sequential"
).solve(system)
if result.converged:
    print(
        f"Converged in {result.iteration_count} iterations "
        f"in {result.solve_time_seconds:.2f} s."
    )
```

The NTW version of the case does not yet converge. Its line reactors are now
read from the `SHTF`/`SHTT` fields of `TRANSMISSION LINE` records, but its
continuous voltage-controlling shunts (`SHUNT` `TC = 2`) are still modeled as
fixed.

## Implementation and references

- AC/DC approach selection and public solver: [`nr.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/nr.py)
- Sequential coupling loop: [`sequential_acdc_nr.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/sequential_acdc_nr.py)
- Unified coupling loop: [`unified_acdc_nr.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/unified_acdc_nr.py)
- Shared terminal equations and control updates: [`_acdc.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/_acdc.py)
- Switched-shunt placement: [`_shunts.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/_shunts.py)
- Reference: J. Arrillaga and N. R. Watson, *Computer Modelling of Electrical Power Systems*, 2nd ed. (Wiley), Chapter 5, §5.3.2, Equations 5.29–5.35 and 5.51–5.67, and Figure 5.6.

These are AC/DC LCC load-flow methods. They do not imply that every PWF or NTW
case converges with both approaches; convergence depends on the case data,
control limits, and operating point.
