"""Warm up and verify a real GPU before starting long official shards."""
import os
from pathlib import Path
import numpy as np
import time
import torch
from ase.build import bulk
from matbench_discovery.calculators import load_calculator
from matbench_discovery.enums import Model


def main():
    calc, runtime = load_calculator(Model.crystalfold, device="cuda", dtype="float32")
    atoms = bulk("Si", "diamond", a=5.43)
    # Exercise changing coordinates during graph replay, not just a repeated geometry.
    for step in range(12):
        atoms.positions[0, 0] += .0001
        actual = calc.predict([atoms])
        tensors = calc.tensors([atoms],False)
        reference = calc.forward(tensors).cpu().numpy()[0]
        row = np.concatenate((actual[0],actual[1].ravel(),actual[2].ravel()))
        if not np.allclose(row,reference,rtol=3e-4,atol=3e-5):
            if not calc.use_capture:
                raise RuntimeError("CrystalFold eager and reference predictions disagree")
            calc.use_capture=False
            calc.graphs.clear()
            Path(os.environ["CF_CAPTURE_FALLBACK"]).touch()
            plain = calc.predict([atoms])
            np.testing.assert_allclose(np.concatenate((plain[0],plain[1].ravel(),plain[2].ravel())),
                                       reference,rtol=3e-4,atol=3e-5)
            print("Using eager inference after replay comparison",flush=True)
    start = time.monotonic()
    for _ in range(40): calc.predict([atoms])
    print(f"{runtime['hardware']} · {40/(time.monotonic()-start):.1f} small-crystal force calls/s "
          f"· CUDA graphs cached: {len(calc.graphs)} · torch {torch.__version__}",flush=True)


if __name__ == "__main__":
    main()
