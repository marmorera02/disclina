"""Command line: disclina predict | search | gui"""

from __future__ import annotations

import argparse
import sys


def _progress(msg: str) -> None:
    print(f"  ... {msg}", file=sys.stderr, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="disclina", description="Capsid mechanics from structure.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="predict faceting and AFM results for a capsid")
    p.add_argument("source", nargs="?", help="PDB id (e.g. 7VIK) or path to a .cif/.pdb file")
    p.add_argument(
        "--blind", action="store_true", help="ignore published measurements of this virus"
    )
    p.add_argument(
        "--E", type=float, dest="E_GPa", help="shell Young's modulus in GPa (your value)"
    )
    p.add_argument(
        "--k", type=float, dest="k_N_per_m", help="your measured AFM spring constant, N/m"
    )
    p.add_argument("--quick", action="store_true", help="fewer indentation runs (faster)")
    p.add_argument("--no-afm", action="store_true", help="faceting only")
    p.add_argument("--html", help="write a self-contained report page (with 3D view)")
    p.add_argument("--json", help="write all numbers to a JSON file")
    d = p.add_argument_group("describe a capsid without a structure")
    d.add_argument("--lattice", choices=["kagome", "triangular"], help="kagome = two proteins")
    d.add_argument("--T", type=int, help="triangulation number")
    d.add_argument("--R", type=float, dest="R_nm", help="radius, nm")
    d.add_argument("--h", type=float, dest="h_nm", help="wall thickness, nm")
    d.add_argument(
        "--rho", type=float, help="minor-protein stiffness relative to the major protein"
    )
    d.add_argument("--pressurised", action="store_true", help="genome packed under pressure")
    d.add_argument("--supported", action="store_true", help="enveloped or scaffold-supported shell")

    s = sub.add_parser("search", help="find capsid entries by virus, protein, accession or PDB id")
    s.add_argument("query", nargs="+")

    g = sub.add_parser("gui", help="open the point-and-click interface in your browser")
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--no-browser", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "gui":
        from .server import serve

        serve(a.port, not a.no_browser)
        return 0
    if a.cmd == "search":
        from .predict import search

        for h in search(" ".join(a.query)):
            print(f"{h['pdb']:6s} {h['title'][:70]}  [{h['organism']}]")
        return 0

    from .predict import predict

    if a.lattice:
        if not (a.T and a.R_nm and a.h_nm):
            ap.error("describing a capsid needs --lattice, --T, --R and --h")
        design = dict(
            lattice=a.lattice,
            T=a.T,
            R_nm=a.R_nm,
            h_nm=a.h_nm,
            rho=a.rho,
            E_GPa=a.E_GPa,
            k_N_per_m=a.k_N_per_m,
            pressurised=a.pressurised,
            supported=a.supported,
        )
        rep = predict(design=design, afm=not a.no_afm, quick=a.quick, progress=_progress)
    elif a.source:
        rep = predict(
            a.source,
            blind=a.blind,
            E_GPa=a.E_GPa,
            k_N_per_m=a.k_N_per_m,
            afm=not a.no_afm,
            quick=a.quick,
            progress=_progress,
        )
    else:
        ap.error("give a PDB id or file, or describe a capsid with --lattice")
    print(rep.summary())
    if a.json:
        print("wrote", rep.save_json(a.json))
    if a.html:
        print("wrote", rep.save_html(a.html))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
