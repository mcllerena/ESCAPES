---
title: PWF parser
description: How fixed column PWF input becomes a system.
---

Use the public `load_system()` API to load a supported system file:

```python
from escapes import load_system

system = load_system("case.pwf")
```

It selects the parser from the file extension. PWF and NTW are supported;
this page describes the `.pwf` and `.ntw`  parsing. Its internal parser separates
lexical reading from model construction: `read()` produces schema-shaped
records, while `parse()` resolves references and creates a `PowerFlowCase`.

## Parsing pipeline

```mermaid
flowchart TD
    A["PWF path"] --> B["Read text as Latin-1"]
    B --> C["Identify section codes and terminators"]
    C --> D{"Special record layout?"}
    D -- "DCTE / DOPC" --> E["Parse mnemonic/value pairs"]
    D -- "DBSH" --> F["Parse controllers and nested FBAN bank records"]
    D -- "Other schema sections" --> G["Slice fields by configured columns"]
    E --> H
    F --> H
    G --> H
    H["PWFDocument: schema-shaped records and retained raw sections"]
    H --> I["Resolve BASE, voltage groups, and network references"]
    I --> J["Build AC, shunt, compensator, and DC components"]
    J --> K["Validate references and normalize powers"]
    K --> L["PowerFlowCase, default unit display: per-unit"]
```

## Reading records

The parser loads field order, column spans, defaults, and field descriptions from
[`pwf_schema.json`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/config/pwf_schema.json).
Column spans are 1-based and inclusive in the schema. `read()` converts those
spans into Python slices, applies configured defaults, and uses the schema
description to recognize implicit decimal places. Text is read with the
Latin-1 encoding used by the PWF input path.

Section codes select the active record layout. `99999` closes a section and
`FIM` ends the file. The `DCTE` and `DOPC` sections are parsed as key/value pairs. `DBSH` is parsed
as switched-shunt controllers with their nested bank records, delimited by
`FBAN`. The `DCAR` marker is retained as an unmodeled section rather than being
mistaken for a DGER generator record.

Malformed field values, invalid pair records, missing buses, duplicate bus
numbers, and unsupported bus-type codes raise `PWFParseError` with the source
path and relevant field or section.

## Building the network

`parse()` currently maps the network records as follows:

| PWF section | ESCAPES representation |
| --- | --- |
| `DBAR` | `ACBus` records and bus-level generation/load when no detailed record supersedes it |
| `DGEI` | Generator groups with per-unit output and operating limits |
| `DGER` | Generator active-power limits and available machine/participation data |
| `DCAI` | Detailed loads |
| `DLIN` | `Line`, `Transformer2W`, `PhaseShiftingTransformer`, or `LTCTransformer`, based on terminal voltage levels, tap limits, and phase shift |
| `DBSH` | `SwitchedShunt` controllers with typed `BusShuntBank` and `LineShuntBank` banks |
| `DCSC` | `ControllableSeriesCompensator` |
| `DCER` | `StaticVARCompensator` |
| `DCTR` | `TransformerControl`, linked to its matching two-winding transformer by terminal buses and circuit |
| `DCBA`, `DELO` | `DCBus` and `DCLineData` |
| `DCNV`, `DCCV` | `ConverterStation` and its `ConverterControl` |
| `DCLI` | `TwoTerminalLCCLine`, linked to its DC buses, converters, controls, and link data |
| `DARE` | `Area` and its `AreaInterchange` settings, linked to buses by area number |
| `DGBT`, `DGLT` | Voltage bases and voltage limits |
| `DCTE`, `DOPC` | `ProgramConstant` and `PowerFlowOption` solver inputs |

Bus references are resolved to the actual `ACBus` instances in the new system.
When detailed `DGEI` or `DCAI` records exist for a bus, the corresponding
aggregate `DBAR` values are not added again; this prevents double-counting.
Branch resistance and reactance percentages are converted to per-unit values.
Generator, load, branch-susceptance, and rating values are normalized using the
PWF `DCTE.BASE` value, or the configured default when `BASE` is absent.

Branches with terminal nominal voltage bases differing by more than 5 kV are
classified as `LTCTransformer` unless they have a non-zero phase shift. This is
a voltage-level heuristic; it does not assert that tap-changing equipment was
explicitly specified in the input. Explicit tap limits also identify an
`LTCTransformer`.

Source conventions are converted to the model as follows:

- `DLIN` circuit numbers occupy columns 16–17 (`Nc`).
- `DLIN.Phs` is negated, and the `DCTR` phase limits are negated and swapped:
  ANAREDE's positive phase shift advances the from side, whereas the model
  uses the MATPOWER convention.
- A `DBAR` bus in state `D` is out of service, and every branch, load,
  generator, shunt, and converter station attached to it is taken out of
  service too.

The Brazilian `case01_flow.pwf` also exercises 1,679 DBSH controllers with 1,217
bus shunt banks and 675 line shunt banks, 10 phase-shifting transformers, 2,248
tap-limit LTC transformers, and 4,861 branches classified as LTC transformers
by the voltage-level heuristic (7,109 total), 167 areas with 167 interchange
records, 126 series
compensators, 48 static VAR compensators, and 17 two-terminal LCC links with
their 34 converter stations and controls. These components are available in the
system model. The AC solvers apply the switched shunts, and the sequential and
unified AC/DC solvers model the LCC links; see
[AC/DC power flow](../algorithms/acdc-power-flow/). DTPF transfer constraints
are read as PWF records but are not yet represented as system components.

The parser assembles components into `PowerFlowCase`, whose default display mode is
per-unit. Unit display can be changed to natural units without changing the
stored per-unit model values; see [system models](./system-model/).

## Supported boundary

`load_system()` is the public system-loading API. PWF parser classes and
functions are implementation details; NTW is also supported through the same
format-neutral `PowerFlowCase` model.
