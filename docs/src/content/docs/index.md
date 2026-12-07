---
title: ESCAPES documentation
description: Backend architecture and AC power-flow implementation notes.
---

ESCAPES is a Python power-system analysis backend. This documentation describes
the currently supported input path and the implementation of its AC power-flow
solvers.

## Current scope

- **Input:** schema-driven parsing of static ANAREDE PWF cases.
- **Network model:** typed buses, generators, loads, lines, transformers, PWF
  options, and program constants.
- **AC power flow:** full Newton–Raphson (NR) and Fast-Decoupled Newton–Raphson
  (FDNR).
- **Units:** power-flow values are stored in per-unit; the system can format
  unit-aware fields in per-unit or natural units.

The public static-parser interface currently exposes PWF parsing. Optimal power
flow, dispatch, contingency analysis, state estimation, and dynamic-stability
studies are outside the currently enabled workflow.

## Run a power flow

```python
from escapes import load_system
from escapes.solvers import (
    FastDecoupledNewtonRaphsonACPF,
    NewtonRaphsonACPF,
)

system = load_system("case.pwf")
nr_result = NewtonRaphsonACPF().solve(system)
fdnr_result = FastDecoupledNewtonRaphsonACPF().solve(system)
```

The two solvers share the PWF system model and result types. Their numerical
formulations and iteration workflows are documented in
[Newton–Raphson](./algorithms/newton-raphson/) and
[Fast-Decoupled NR](./algorithms/fast-decoupled-nr/).
