---
title: Newton–Raphson AC power flow
description: Polar-coordinate mismatch formulation and its ESCAPES implementation.
---

`NewtonRaphsonACPF` solves the nonlinear AC power-balance equations with a
full Newton update. It rebuilds the Jacobian at each non-converged iterate and
solves one coupled linear system for the angle and voltage corrections.

The equations below summarize the standard formulation in J. Arrillaga and
N. R. Watson, *Computer Modelling of Electrical Power Systems*, 2nd ed.
(Wiley), Chapter 4, §4.6 (especially Equations 4.21–4.27). The workflow
diagram is an original summary of the ESCAPES implementation, not a
reproduction of the book's figure.

## Network equations

With bus-voltage phasors $V_i$, current injections $I$, and bus-admittance
matrix $Y_{\text{bus}}$:

$$
I = Y_{\text{bus}} V,
\qquad
S_i = P_i + jQ_i = V_i I_i^*.
$$

Writing $Y_{ij}=G_{ij}+jB_{ij}$, $V_i=|V_i|\angle\theta_i$, and
$\theta_{ij}=\theta_i-\theta_j$, the calculated injections are:

$$
P_i = \sum_j |V_i||V_j|
\left(G_{ij}\cos\theta_{ij}+B_{ij}\sin\theta_{ij}\right),
$$

$$
Q_i = \sum_j |V_i||V_j|
\left(G_{ij}\sin\theta_{ij}-B_{ij}\cos\theta_{ij}\right).
$$

At each iteration, ESCAPES forms the specified-minus-calculated mismatch:

$$
\Delta P_i=P_i^{\mathrm{spec}}-P_i^{\mathrm{calc}},
\qquad
\Delta Q_i=Q_i^{\mathrm{spec}}-Q_i^{\mathrm{calc}}.
$$

The reference bus angle and magnitude are fixed. Every non-reference bus has
an active-power equation; only PQ buses add a reactive-power equation and a
voltage-magnitude unknown. PV-bus voltage magnitude and reference-bus voltage
are held at their specified values.

## Coupled Newton update

The polar-coordinate Jacobian is partitioned into derivatives with respect to
angle and magnitude:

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
\Delta |V|_{\mathrm{PQ}}
\end{bmatrix}.
$$

Here, $H=\partial P/\partial\theta$, $N=\partial P/\partial |V|$,
$M=\partial Q/\partial\theta$, and $L=\partial Q/\partial |V|$. ESCAPES
evaluates these derivatives from the current `Ybus`, voltage magnitudes,
angles, and calculated injections. It solves the linear system for the
correction, optionally scales the whole correction so that its largest angle
and voltage components respect the step limits (preserving the Newton
direction), and updates only the unknown state variables. Switched-shunt
(`DBSH`) banks are included in `Ybus` at their initial values; line reactors
connect at their extremity bus while their circuit is in service.

## Workflow

```mermaid
flowchart TD
    A["PowerFlowCase"] --> B["Resolve case constants, tolerances, and options"]
    B --> C["Index buses; assemble Ybus and specified P/Q"]
    C --> D["Initialize voltage magnitudes and angles"]
    D --> E["Calculate injections and apply generator Q limits"]
    E --> F{"P and Q mismatches within tolerance?"}
    F -- "Yes" --> G["Build ACPFResult and return"]
    F -- "No" --> H{"Maximum iterations reached?"}
    H -- "Yes" --> I["Raise convergence error"]
    H -- "No" --> J["Assemble full Jacobian H, N, M, L"]
    J --> K["Solve J times correction equals mismatch"]
    K --> L["Apply optional step limits"]
    L --> M["Update non-reference angles and PQ magnitudes"]
    M --> E
```

Reactive limits are enforced when enabled: if the reactive output required at
a PV bus falls outside its generator limits, the output is clamped and the bus
is treated as PQ for the remaining solve. The resulting Q mismatch is then
included in the state equations.

The solver checks the maximum active and reactive mismatch against their
per-unit tolerances. The API accepts physical MW/MVAr tolerance values and
normalizes them by the case MVA base. Invalid network states, singular
Jacobians, non-finite mismatches, and iteration exhaustion are surfaced as
solver errors rather than returned as converged results.

For LCC HVDC links, the same Newton solver can be coupled to the DC equations
using either a sequential or unified approach; see
[Sequential and unified AC/DC power flow](../acdc-power-flow/).

## Code and references

- Implementation: [`nr.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/nr.py)
- Settings and component normalization: [PWF parser](../backend/pwf-parser/) and [system models](../backend/system-model/)
- Algorithm reference: J. Arrillaga and N. R. Watson, *Computer Modelling of Electrical Power Systems*, 2nd ed. (Wiley), Chapter 4, §4.6, “Newton-Raphson method of solving Power Flow,” Equations 4.21–4.27.
