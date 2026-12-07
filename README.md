# ESCAPES
Electrical Systems Computational Analysis, Planning &amp; Engineering Suite.

Toolkit for electric power system analysis and planning, bringing network studies and engineering workflows together in one suite. It currently supports AC and DC power flow, with optimal power flow, economic dispatch, unit commitment, contingency analysis, and state estimation in development. Future roadmap capabilities include renewable generation forecasting, stability studies, hosting-capacity analysis, and network planning tools.

## Backend Infrastructure

The suite incorporates [r2x-core](https://github.com/NatLabRockies/r2x-core), [infrasys](https://github.com/NatLabRockies/infrasys), and [infrastore](https://github.com/NatLabRockies/infrastore) as backend infrastructure.

**r2x-core** units handling is provided through its `Unit` annotations and `HasPerUnit` / `HasUnits` mixins to validate unit-aware fields and convert values between physical and per-unit representations using declared base quantities. `UnitSystem` and `set_unit_system()` control value display. See the [unit conversion guide](https://natlabrockies.github.io/r2x-core/how-tos/convert-units/) and [r2x-core API reference](https://natlabrockies.github.io/r2x-core/references/api/) for details.

```python
from typing import Annotated

from infrasys import Component
from r2x_core.units import HasPerUnit, Unit


class Generator(HasPerUnit, Component):
    base_power: Annotated[float, Unit("MVA")]
    active_power: Annotated[float, Unit("pu", base="base_power")]


generator = Generator(
    name="Gen1",
    base_power=100.0,
    active_power={"value": 80.0, "unit": "MVA"},
)
print(generator.active_power)  # 0.8 pu
```

**infrasys** provides typed components and a data store for component attributes and time-series data. It validates unit-aware quantities with Pint and supports JSON serialization and restoration of systems, with extension points for custom component models and data migrations. See the [infrasys documentation](https://github.com/NatLabRockies/infrasys/tree/main/docs) for details.

```python
from infrasys import Component, System


class Bus(Component):
    voltage: float


system = System(name="demo-grid")
system.add_components(Bus(name="bus-1", voltage=1.05))
system.to_json("demo-grid.json")
```

**infrastore** provides time-series storage for energy-system simulations, backed by HDF5 and SQLite. It offers bindings for Rust, Python, Julia, gRPC, and the command line. See the [infrastore project](https://github.com/NatLabRockies/infrastore) for details.

```python
from datetime import datetime, timedelta, timezone

import numpy as np
from infrastore import OwnerCategory, SingleTimeSeries, Store

store = Store.create(in_memory=True)
load = SingleTimeSeries(
    datetime(2026, 1, 1, tzinfo=timezone.utc),
    timedelta(hours=1),
    np.array([100.0, 110.0, 105.0, 98.0]),
    "system_load",
    units="MW",
)

series_id = store.add_time_series(
    owner_id=1,
    owner_type="Grid",
    owner_category=OwnerCategory.Component,
    time_series=load,
)
stored_load = store.read_by_id(series_id)
```

## Feature Roadmap

Summarizing roadmap for ESCAPES capabilities by status: currently available, actively in development, and planned for future work.

| <font color="#22863a">AVAILABLE</font> | <font color="#b08800">IN DEVELOPMENT</font> | <font color="#0366d6">PLANNED</font> |
|:---:|:---:|:---:|
| - AC Power flow<br>&nbsp;&nbsp;- Newton Raphson (NR)<br>&nbsp;&nbsp;- Fast Decoupled NR<br>&nbsp;&nbsp;- Robust Power Flow<br>- DC Power Flow | - Optimal power flow<br>- Economic Dispatch<br>- Unit Commitment<br>- Contingency analysis (N-1)<br>- State estimation | - Load forecasting<br>- Stability Analysis<br>- Hosting capacity |



## Data Sources

Public datasets and benchmarks to provide power-system models, grid frequency measurements, and optimization test cases for development and evaluation.

| Category | Resource | Link |
|---|---|---|
| Grid data | OpenEI Data | [Visit OpenEI](https://data.openei.org/) |
| Grid data | Texas A&M Electric Grid Test Cases | [Browse test cases](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/) |
| Grid data | Grid Model Data | [View the collection](https://github.com/open-energy-transition/Awesome-Grid-Model-Data) |
| Frequency data | Power Grid Frequency | [View the project](https://github.com/LRydin/Power-Grid-Frequency) |
| ARPA-E Grid Optimization Challenge | GOLL NLP | [View the repository](https://github.com/gollnlp/gollnlp) |
| ARPA-E Grid Optimization Challenge | GOC3Benchmark.jl | [View the benchmark](https://github.com/lanl-ansi/GOC3Benchmark.jl) |
| ARPA-E Grid Optimization Challenge | Data Utilities | [View Utilities](https://github.com/GOCompetition/C3DataUtilities) |

## Development

Install the project and development tools with `python -m pip install -e ".[dev]"`, then install the Git hooks with `prek install`. Run all configured checks with:

```shell
prek run --all-files
```

### PWF import

The PWF parser returns a `PWFSystem`. Its `units` setting defaults to `UnitSystem.PER_UNIT`;
`Generator` and `Load` power values are stored in per-unit, using the PWF `DCTE.BASE`
value (100 MVA when omitted). Their public power fields use names such as `active_power`
and `min_reactive_power`. Generator/load `bus` fields and branch `from_bus`/`to_bus`
fields hold `ACBus` references, not bus numbers; transformers also use an `ACBus`
reference for `controlled_bus`. `UnitSystem.NATURAL_UNITS` displays per-unit fields in
natural units.

```python
from escapes.parsers.static import parse_pwf
from escapes.system import UnitSystem

system = parse_pwf("tests/data/pwf/d_9nodes.pwf")
system.units = UnitSystem.NATURAL_UNITS
```
