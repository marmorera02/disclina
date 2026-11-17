"""Demo of the integrated capsid profile: PDB id -> geometry, moduli, shape, mechanics.

Usage: python -m uv run python examples/profile_demo.py 7VIK [6CGR ...]
Writes data/profiles.json.
"""
import os

os.environ.setdefault("XLA_FLAGS",
                      "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4")
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    pdbs = [p.upper() for p in sys.argv[1:]] or ["7VIK"]
    out = {}
    for pdb in pdbs:
        from disclina.capsid.profile import mechanical_profile

        t0 = time.perf_counter()
        p = mechanical_profile(pdb)
        dt = time.perf_counter() - t0
        print(p.summary())
        print(f"  [{dt:.0f}s]\n")
        d = asdict(p)
        d["seconds"] = dt
        out[pdb] = d
    f = ROOT / "data" / "profiles.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(out)
    f.write_text(json.dumps(old, indent=1, default=str))
    print("wrote", f)


if __name__ == "__main__":
    main()
