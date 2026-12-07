---
title: System models and units
description: Component relationships, unit storage, settings, and solver outputs.
---

PWF and NTW parsing produce the format-neutral `PowerFlowCase`, an
[`infrasys.System`](https://github.com/NREL/infrasys) subclass. It owns typed
ESCAPES components and provides a single context for querying buses, generators,
loads, branches, shunts, compensators, and DC equipment. Both parsers produce
this same type so network models can be queried through a common API.
The component definitions are under
[`src/escapes/models/static`](https://github.com/mcllerena/ESCAPES/tree/main/src/escapes/models/static).

## Component graph

| Component | Role in the AC network |
| --- | --- |
| `ACBus` | Numbered node, bus type, voltage magnitude/angle, voltage limits, and bus shunt admittance |
| `GeographicInfo` | GeoJSON point attached to each bus using its NTW substation reference |
| `Generator` | Generator attached to a bus, including active/reactive output and limits |
| `Load` | Active/reactive demand attached to a bus |
| `Line` | Two-terminal branch with series impedance and charging susceptance |
| `Transformer2W` | Two-winding transformer with its fixed tap ratio |
| `LTCTransformer` | Transformer classified by explicit tap limits or a terminal base-voltage difference over 5 kV; tap-control data is optional |
| `PhaseShiftingTransformer` | Transformer with its phase-shift angle |
| `SwitchedShunt` / `BusShuntBank` / `LineShuntBank` | Switched-shunt controller and its typed bus- or line-connected bank steps |
| `Area` / `AreaInterchange` | Bus aggregation and its active-power interchange settings |
| `ControllableSeriesCompensator` | Controllable series compensation on an AC branch |
| `StaticVARCompensator` | Static reactive-power compensation at an AC bus |
| `TransformerControl` | Voltage/phase control settings for a transformer |
| `DCBus` | DC network node, polarity, voltage, and link association |
| `ConverterStation` / `ConverterControl` | LCC converter electrical properties and controls |
| `TwoTerminalLCCLine` / `DCLineData` | PWF DC line endpoints and converter pair; NTW DCLINK records retain both AC converter terminals on the line |
| `FACTSDevices` | NTW FACTS-section device record and its AC bus references |
| `SeriesCapacitor` | NTW series-capacitor branch, ratings, breaker states, and terminal shunts |
| `LineMutualImpedance` | NTW mutual impedance between two identified AC-line sections |
| `ProgramConstant` | Numeric PWF `DCTE` setting used by a solver |
| `PowerFlowOption` | Activated/deactivated PWF `DOPC` option |

Generators and loads reference their owning bus directly. Lines and
transformers reference both terminal buses, and buses and interchange settings
reference their shared `Area` objects. `PowerFlowCase.add_components()` adds
these objects to the common system rather than copying the relationships into
separate solver-only structures.

Both PWF and NTW parsers use a difference greater than 5 kV between terminal
nominal voltage bases as a heuristic for classifying a branch as an
`LTCTransformer`; non-zero phase-shifting transformers retain their dedicated
type. `TransformerControl` is a separate component for control settings and is
not another name for `LTCTransformer`.

PWF parsing resolves the DC links through `DCBus.dc_link_number`, connects
converter stations to their AC/DC/neutral buses, and associates each
`TwoTerminalLCCLine` with its rectifier, inverter, controls, and link data.
PWF `TransformerControl` components reference the matching transformer by
terminal buses and circuit; in the Brazilian case, these controls correspond to
phase-shifting transformers rather than LTC transformers.
These components are parsed and queryable but are not yet included in the AC
Newton–Raphson or fast-decoupled solver equations.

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
