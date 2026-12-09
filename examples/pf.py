"""Run AC power flow solvers on test cases."""

from pathlib import Path

from escapes import export_results, load_system
from escapes.solvers import NewtonRaphsonACPF

case_path = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "pwf" / "case01_flow.pwf"
)
system = load_system(case_path)
solver = NewtonRaphsonACPF(
    max_iterations=20,
    tolerance=1e-6,
    print_iterations=True,
    approach="unified",
)
result = solver.solve(system)
if result.converged:
    print(
        f"\nConverged in {result.iteration_count} iteration(s) "
        f"in {result.solve_time_seconds:.2f} s."
    )

# Default name: "{case_name}_sol_{solver}_results.xlsx" in the working directory.
# Pass output_path="my_results.xlsx" (or a directory) to choose the file.
export_results(system, result)
