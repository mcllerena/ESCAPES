"""Run AC power flow solvers on test cases."""

from pathlib import Path

from escapes.parsers.static import parse_pwf
from escapes.printing import (
    get_bus_results,
    get_gen_results,
    get_line_results,
    get_transformer_results,
)
from escapes.solvers import FastDecoupledNewtonRaphsonACPF

case_path = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "pwf" / "d_9nodes.pwf"
)
system = parse_pwf(case_path)
result = FastDecoupledNewtonRaphsonACPF(
    max_iterations=20,
    tolerance=1e-6,
    print_iterations=True,
).solve(system)

print(f"\nConverged in {result.iteration_count} iteration(s).")
base_power_mva = result.settings.base_power_mva
bus_results = get_bus_results(result.buses, base_power_mva=base_power_mva)
gen_results = get_gen_results(result.generators, base_power_mva=base_power_mva)
line_results = get_line_results(result.lines, base_power_mva=base_power_mva)
transformer_results = get_transformer_results(
    result.transformers,
    base_power_mva=base_power_mva,
)
