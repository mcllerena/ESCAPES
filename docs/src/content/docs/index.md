---
title: ESCAPES documentation
description: Backend architecture and AC power-flow implementation notes.
---

ESCAPES is a Python power-system analysis backend. This documentation describes
the currently supported input path and the implementation of its AC power-flow
solvers.

## Current scope

- **Input:** static ANAREDE PWF and NTW cases.
- **Network model:** typed buses, generators, loads, lines, and two-winding
  transformers; PWF options and program constants are retained where present.
- **AC power flow:** full Newton–Raphson (NR) and Fast-Decoupled Newton–Raphson
  (FDNR).
- **Units:** power-flow values are stored in per-unit; the system can format
  unit-aware fields in per-unit or natural units.

The public loader selects the PWF or NTW parser from the input file extension.
NTW import maps areas, buses, loads, generators, transmission lines,
two-winding transformers, FACTS devices, series capacitors, DC links, and line
mutual impedances. Area records create `Area` and `AreaInterchange` components
linked to their buses. NTW FACTS records use `FACTSDevices`, distinct from the
PWF FACTS models, and NTW DC-link terminal data is retained on
`TwoTerminalLCCLine`.
The switched-shunt section becomes `SwitchedShunt` controllers with typed
`BusShuntBank` stages; bus-level shunt admittance is retained on `ACBus`.
NTW substation coordinates are attached to buses as `GeographicInfo`
supplemental attributes using each bus's substation reference.
ZIP loads are aggregated at nominal voltage; non-zero transformer shunts,
three-winding transformers, and other unsupported electrical equipment sections
are rejected rather than silently omitted.
Optimal power flow, dispatch, contingency analysis, state estimation, and
dynamic-stability studies are outside the currently enabled workflow.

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

The two solvers share the ESCAPES power-system model and result types. They use
case constants and options where present; otherwise, solver defaults apply. Their
numerical formulations and iteration workflows are documented in
[Newton–Raphson](./algorithms/newton-raphson/) and
[Fast-Decoupled NR](./algorithms/fast-decoupled-nr/).
