"""Run the synthetic ground-truth benchmark (5 experiments x N seeds).

    python tools/run_benchmark.py            # writes results/simulation/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vislam.simulation import run_benchmark  # noqa: E402

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "simulation"
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    res = run_benchmark(out, seeds=tuple(range(n)))
    print("written", out / "benchmark.json")
