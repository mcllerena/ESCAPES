---
title: PWF parser
description: How fixed-width ANAREDE PWF input becomes an ESCAPES system.
---

Use the public `load_system()` API to load a supported system file:

```python
from escapes import load_system

system = load_system("case.pwf")
```

It selects the parser from the file extension. PWF and NTW are supported;
this page describes ANAREDE `.pwf` parsing. Its internal parser separates
lexical reading from model construction: `read()` produces schema-shaped
records, while `parse()` resolves references and creates a `PowerFlowCase`.

## Parsing pipeline

```mermaid
flowchart TD
    A["PWF path"] --> B["Read text as Latin-1"]
    B --> C["Identify section codes and terminators"]
    C --> D{"Pair section?"}
    D -- "DCTE / DOPC" --> E["Parse mnemonic/value pairs"]
    D -- "Other schema sections" --> F["Slice fields by configured columns"]
    E --> G["PWFDocument: records plus retained raw sections"]
    F --> G
    G --> H["Resolve BASE and voltage groups"]
    H --> I["Build buses, generators, loads, and branches"]
    I --> J["Validate references and normalize powers"]
    J --> K["PowerFlowCase, default unit display: per-unit"]
```

## Reading records

The parser loads field order, column spans, defaults, and field descriptions from
[`pwf_schema.json`](https://github.com/mcllerena/ESCAPES/blob/main/src/escapes/config/pwf_schema.json).
Column spans are 1-based and inclusive in the schema. `read()` converts those
spans into Python slices, applies configured defaults, and uses the schema
description to recognize implicit decimal places. Text is read with the
Latin-1 encoding used by the PWF input path.

Section codes select the active record layout. `99999` closes a section and
`FIM` ends the file. The `DCTE` and `DOPC` sections are parsed as key/value
pairs; unmodeled or specially structured sections can remain available as raw
lines in `PWFDocument.raw_sections`.

Malformed field values, invalid pair records, missing buses, duplicate bus
numbers, and unsupported bus-type codes raise `PWFParseError` with the source
path and relevant field or section.

## Building the network

`parse()` currently maps the core records as follows:

| PWF section | ESCAPES representation |
| --- | --- |
| `DBAR` | `ACBus` records and bus-level generation/load when no detailed record supersedes it |
| `DGEI` | Generator groups with per-unit output and operating limits |
| `DCAI` | Detailed loads |
| `DLIN` | `Line` or `Transformer2W`, based on voltage-level change, tap, and phase shift |
| `DGBT`, `DGLT`, `DARE` | Voltage bases, voltage limits, and area labels for buses |
| `DCTE`, `DOPC` | `ProgramConstant` and `PowerFlowOption` solver inputs |

Bus references are resolved to the actual `ACBus` instances in the new system.
When detailed `DGEI` or `DCAI` records exist for a bus, the corresponding
aggregate `DBAR` values are not added again; this prevents double-counting.
Branch resistance and reactance percentages are converted to per-unit values.
Generator, load, branch-susceptance, and rating values are normalized using the
PWF `DCTE.BASE` value, or the configured default when `BASE` is absent.

The parser assembles components into `PowerFlowCase`, whose default display mode is
per-unit. Unit display can be changed to natural units without changing the
stored per-unit model values; see [system models](./system-model/).

## Supported boundary

`load_system()` is the public system-loading API. PWF parser classes and
functions are implementation details; NTW is also supported through the same
format-neutral `PowerFlowCase` model.
