---
title: System models and units
description: Component relationships, unit storage, settings, and solver outputs.
---

PWF and NTW parsing produce the format-neutral `PowerFlowCase`, an
[`infrasys.System`](https://github.com/NREL/infrasys) subclass. It owns typed
ESCAPES components and provides a single context for querying buses, generators,
loads, and branches. Both parsers produce this same type because their
format-specific details are either represented by components or retained in
component metadata.
The component definitions are under
[`src/escapes/models/static`](https://github.com/mcllerena/ESCAPES/tree/main/src/escapes/models/static).

## Component graph

| Component | Role in the AC network |
| --- | --- |
| `ACBus` | Numbered node, bus type, voltage magnitude/angle, and voltage limits |
| `Generator` | Generator attached to a bus, including active/reactive output and limits |
| `Load` | Active/reactive demand attached to a bus |
| `Line` | Two-terminal branch with series impedance and charging susceptance |
| `Transformer2W` | Branch with tap ratio, phase shift, tap limits, and controlled bus |
| `ProgramConstant` | Numeric PWF `DCTE` setting used by a solver |
| `PowerFlowOption` | Activated/deactivated PWF `DOPC` option |

Generators and loads reference their owning bus directly. Lines and
transformers reference both terminal buses. `PowerFlowCase.add_components()`
adds these objects to the common system rather than copying the relationships
into separate solver-only structures.

## Per-unit storage and display

Power-flow quantities are stored as ordinary numeric per-unit values. PWF
physical powers are divided by the case MVA base during parsing. Model fields
use `r2x_core.Unit` metadata to associate those scalars with their bases, so the
same stored value can be displayed in per-unit or natural units.

`PowerFlowCase.units` defaults to `UnitSystem.PER_UNIT`. Setting it to
`UnitSystem.NATURAL_UNITS` changes display formatting (for example p.u. active
power to MW); it does not rewrite component values. `DEVICE_BASE` is also
available for unit-aware fields that have a device base.

Power limits are represented by individually annotated minimum/maximum fields.
For example, `Generator.min_reactive_power` and
`Generator.max_reactive_power` remain unit-aware scalar fields. The grouped
`Generator.reactive_power_limits` property returns a `MinMax` view, preserving
convenient access such as:

```python
q_min = generator.reactive_power_limits.min
q_max = generator.reactive_power_limits.max
```

The scalar fields are the stored model data; the `MinMax` value is a computed
convenience view.

## Solver settings and results

Both AC solvers read the case base, tolerances, iteration limits, and applicable
options from `ProgramConstant` and `PowerFlowOption` components. Constructor
arguments can override supported settings. Physical mismatch tolerances are
converted to per-unit before comparison.

`NewtonRaphsonACPF.solve()` and
`FastDecoupledNewtonRaphsonACPF.solve()` return immutable result records for
bus voltages/injections, generator outputs, line and transformer flows,
iteration metrics, and reactive-limit events. The solvers do not update the
input bus voltage and angle fields; the converged values live in the result.
See the algorithm pages for the exact iteration steps:

- [Newton–Raphson](../algorithms/newton-raphson/)
- [Fast-Decoupled NR](../algorithms/fast-decoupled-nr/)
