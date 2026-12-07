from pathlib import Path

from escapes.models.static import ACBus, Generator, Line, Load, Transformer
from escapes.parsers.static import parse_pwf

case_path = (
    Path(__file__).resolve().parents[1] / "tests" / "data" / "pwf" / "d_9nodes.pwf"
)
system = parse_pwf(case_path)
system.info()

buses = [n for n in system.get_components(ACBus)]
gens = [n for n in system.get_components(Generator)]
lines = [n for n in system.get_components(Line)]
loads = [n for n in system.get_components(Load)]
transformers = [n for n in system.get_components(Transformer)]