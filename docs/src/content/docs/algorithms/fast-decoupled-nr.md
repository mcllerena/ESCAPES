---
title: Fast-Decoupled Newton–Raphson
description: B-prime and B-double-prime AC power-flow solves in ESCAPES.
---

`FastDecoupledNewtonRaphsonACPF` approximates the full Newton system by
separating the active-power/angle and reactive-power/voltage updates. The
reduced matrices are assembled once for the case and reused across cycles.

The mathematical summary follows the fast-decoupled formulation in
J. Arrillaga and N. R. Watson, *Computer Modelling of Electrical Power
Systems*, 2nd ed. (Wiley), Chapter 4, §4.9, especially Equations 4.53–4.58.
The diagram below is written specifically for ESCAPES' sequential update and
convergence checks.

## Decoupled equations

For typical transmission operating points, active power is more sensitive to
angle than voltage magnitude, while reactive power is more sensitive to
voltage magnitude than angle. The fast-decoupled approximation neglects the
cross-coupling terms and uses voltage-normalized mismatches:

$$
\left[\frac{\Delta P}{|V|}\right]
=B'\left[\Delta\theta\right],
\qquad
\left[\frac{\Delta Q}{|V|}\right]
=B''\left[\Delta |V|\right].
$$

The angle system includes all non-reference buses; the voltage system includes
PQ buses. For a branch with series reactance $x_{ij}$, the basic $B'$
entries are:

$$
B'_{ij}=-\frac{1}{x_{ij}}\quad(i\ne j),
\qquad
B'_{ii}=\sum_{j\ne i}\frac{1}{x_{ij}}.
$$

The implementation adjusts these branch terms for real off-nominal tap ratios.
Its $B''$ is formed from the negative imaginary part of the branch-admittance
matrix and reduced to the PQ-bus subsystem. Phase-shift coupling is omitted
from these fixed matrices. Thus the matrices approximate the full
state-dependent Jacobian rather than re-evaluating it each cycle.

## Workflow

```mermaid
flowchart TD
    A["PowerFlowCase"] --> B["Resolve shared NR settings"]
    B --> C["Build Ybus, B-prime, and B-double-prime once"]
    C --> D["Initialize voltage state and evaluate P/Q"]
    D --> E["Apply reactive limits and record initial mismatches"]
    E --> F{"Both mismatch tolerances satisfied?"}
    F -- "Yes" --> G["Build FastDecoupledResult and return"]
    F -- "No" --> H["Compute delta-P divided by |V|"]
    H --> I["Solve reduced B-prime system for angle correction"]
    I --> J["Update non-reference angles"]
    J --> K["Recalculate injections and Q mismatch"]
    K --> L["Compute delta-Q divided by |V| on PQ buses"]
    L --> M["Solve reduced B-double-prime system"]
    M --> N["Update PQ voltage magnitudes"]
    N --> O["Recalculate injections and test convergence"]
    O --> P{"Converged?"}
    P -- "Yes" --> G
    P -- "No; cycles remain" --> H
    P -- "No; limit reached" --> Q["Raise convergence error"]
```

Each cycle uses the latest voltage and angle state: first it solves the
active-power subsystem and updates angles, then recalculates power before
solving the reactive subsystem and updating PQ voltage magnitudes. Optional
step limits and the same reactive-generation-limit handling used by the full NR
solver are applied. Convergence is checked against the shared active and
reactive per-unit mismatch tolerances.

The simplified linear systems are smaller and their coefficient matrices are
reused, but the decoupling is an approximation. Convergence behavior can differ
from full NR, particularly when transmission-network assumptions are poor.

## Code and references

- Implementation: [`fdnr.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/fdnr.py)
- Shared network, mismatch, and result helpers: [`nr.py`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/solvers/nr.py)
- Algorithm reference: J. Arrillaga and N. R. Watson, *Computer Modelling of Electrical Power Systems*, 2nd ed. (Wiley), Chapter 4, §4.9, “Decoupled Newton load flow,” Equations 4.53–4.58.
