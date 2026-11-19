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

    t = sub.add_parser(
        "tube", help="mechanics of a rolled lattice: helical tube, filament, nanotube"
    )
    t.add_argument(
        "--lattice",
        default="kagome",
        choices=["triangular", "honeycomb", "kagome", "3.12.12", "4.6.12", "snub"],
    )
    t.add_argument("--n", type=int, required=True, help="chiral vector component along a1")
    t.add_argument("--m", type=int, default=0, help="component along a2 (0 or n: achiral)")
    t.add_argument("--length", type=float, dest="length_nm", default=200.0, help="nm")
    t.add_argument("--a", type=float, dest="a_nm", default=5.0, help="tile edge length, nm")
    t.add_argument("--h", type=float, dest="h_nm", default=2.0, help="wall thickness, nm")
    t.add_argument("--E", type=float, dest="E_GPa", default=1.0, help="wall Young's modulus, GPa")
    t.add_argument("--rho", type=float, default=1.0, help="minor / major protein stiffness")
    t.add_argument("--buckling", action="store_true", help="also compress until it buckles")
    t.add_argument("--json", help="write all numbers to a JSON file")

    h = sub.add_parser(
        "helix", help="lattice and tube rigidities of a helical assembly from a PDB entry"
    )
    h.add_argument("source", help="PDB id of a helical assembly (EMDB-linked for small models)")
    h.add_argument("--E", type=float, dest="E_GPa", default=1.0, help="wall modulus, GPa (prior)")
    h.add_argument("--length", type=float, dest="length_nm", help="modelled length, nm")
    h.add_argument("--buckling", action="store_true", help="also compress until it buckles")
    h.add_argument(
        "--contact-stiffness",
        action="store_true",
        help="experimental: bond stiffnesses from the structure's contacts instead of equal",
    )
    h.add_argument(
        "--rigid",
        action="store_true",
        help="rigid-body contact network instead of the shell model: any width, even rods",
    )
    h.add_argument(
        "--k-unit",
        type=float,
        dest="k_unit",
        help="--rigid: unit-spring constant, N/m (default: calibrated to B-factors for the "
        "cutoff, with a band)",
    )
    h.add_argument("--ratios-only", action="store_true", help="--rigid: no absolute values")
    h.add_argument("--json", help="write all numbers to a JSON file")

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
    if a.cmd == "tube":
        import dataclasses
        import json

        from .tubes import tube_response

        r = tube_response(
            a.lattice, a.n, a.m, a.length_nm, a.a_nm, a.h_nm, a.E_GPa, a.rho,
            buckling=a.buckling, progress=_progress,
        )
        print(r.summary())
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(dataclasses.asdict(r), fh, indent=1)
            print("wrote", a.json)
        return 0
    if a.cmd == "helix":
        import dataclasses
        import json

        if a.rigid:
            import dataclasses
            import json

            from .helix import predict_rigid

            rr = predict_rigid(a.source, k_unit_N_per_m=a.k_unit, absolute=not a.ratios_only)
            print(rr.summary())
            if a.json:
                with open(a.json, "w") as fh:
                    json.dump(dataclasses.asdict(rr), fh, indent=1)
                print("wrote", a.json)
            return 0
        from .helix import predict_helical

        an, r = predict_helical(
            a.source, E_GPa=a.E_GPa, length_nm=a.length_nm, buckling=a.buckling,
            progress=_progress, structure_stiffness=a.contact_stiffness,
        )
        print(an.summary())
        if r is not None:
            print(r.summary())
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(
                    dict(
                        analysis=dataclasses.asdict(an) if an.lattice is None else {
                            k: v for k, v in dataclasses.asdict(an).items() if k != "lattice"},
                        tube=None if r is None else dataclasses.asdict(r),
                    ),
                    fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
                )
            print("wrote", a.json)
        return 0 if an.ok else 1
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
