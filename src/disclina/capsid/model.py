"""Final shape model for any icosahedral capsid.

    from disclina.capsid.model import predict
    out = predict("7VIK")      # downloads the entry, detects the lattice, predicts faceting

Model: triangular network at subunit resolution (mesh (2h, 2k)), Foppl-von Karman number
gamma = 12 (1 - nu^2) (R/h)^2 from the major-protein geometry, DNA pressure prior, and an
internal support (radial springs, K = 10^4) for enveloped shells and procapsids/proheads.
"""

from __future__ import annotations

import numpy as np

from .pipeline import analyse

NU = 1.0 / 3.0
K_SUPPORT = 1.0e4
E_GPA = (0.5, 1.0, 2.0)
SUPPORT_WORDS = ("procapsid", "prohead")
ENVELOPED_WORDS = ("dengue", "zika", "encephalitis", "flavi", "binjari", "usutu", "spondweni",
                   "donggang", "langat", "tbev", "denv", "zikv", "chikungunya", "sindbis",
                   "alphavirus", "mayaro", "getah", "barmah", "equine", "west nile",
                   "yellow fever")

_MODELS: dict = {}


def _model(hk):
    if hk not in _MODELS:
        import jax
        import jax.numpy as jnp

        from ..energy.model import EnergyModel
        from ..geometry.triangulate import build_shell

        s = build_shell("triangular", *hk)
        m = EnergyModel(s)
        n, A = s.N, 4 * np.pi * s.R0**2 / s.N

        def total(x, kr, *args):
            X = x.reshape(n, 3)
            r = jnp.linalg.norm(X - X.mean(axis=0), axis=1)
            return m.raw_energy(x, *args) + 0.5 * kr * A * jnp.sum((r - s.R0) ** 2)

        _MODELS[hk] = (s, m, jax.jit(jax.value_and_grad(total)))
    return _MODELS[hk]


def relax_shape(gamma: float, p_tilde: float, K: float, mesh: tuple[int, int]):
    """Relaxed shell for given gamma, dimensionless pressure and support. Returns (zeta, X)."""
    from scipy.optimize import minimize as sp_minimize

    from ..analysis.observables import faceting
    from ..energy.assign import Params
    from ..energy.model import Stiffness

    s, _, vg = _model(tuple(mesh))
    Y, k1 = 2 / np.sqrt(3), np.sqrt(3) / 2
    X = s.X0 + 1e-3 * np.random.default_rng(0).standard_normal(s.X0.shape)
    ladder = [(g, 0.0) for g in np.geomspace(min(20.0, gamma), gamma, 8)]
    ladder += [(gamma, f) for f in (0.25, 0.5, 0.75, 1.0)] if p_tilde else []
    for g, f in ladder:
        kl = Y * s.R0**2 / (g * k1)
        st = Stiffness.from_params(s, Params(kappa_large=kl, p=f * p_tilde * kl * k1 / s.R0**3))
        kr = K * kl * k1 / s.R0**4
        res = sp_minimize(lambda x, st=st, kr=kr: tuple(map(np.asarray, vg(x, kr, *st.args()))),
                          X.ravel(), jac=True, method="L-BFGS-B",
                          options=dict(maxiter=20000, gtol=1e-6, ftol=1e-15, maxcor=30))
        X = res.x.reshape(-1, 3)
    return faceting(X)["zeta"], X


def supported(title: str) -> bool:
    t = title.lower()
    return any(w in t for w in SUPPORT_WORDS + ENVELOPED_WORDS)


def predict(pdb: str, keep_shapes: bool = False) -> dict:
    """Full pipeline + final model for one PDB entry."""
    a = analyse(pdb)
    inp = a["inputs"]
    R, h = inp["E0"]["R"] * 1e-10, inp["E0"]["h_eff"] * 1e-10
    gamma = 12 * (1 - NU**2) * (R / h) ** 2
    K = K_SUPPORT if supported(inp["title"]) else 0.0
    mesh = (2 * inp["hk"][0], 2 * inp["hk"][1])
    combos = [(0.0, None)] + [(p, E) for p in inp["p_prior"] if p for E in E_GPA]
    zetas, shapes = [], []
    for p, E in combos:
        pt = p * 1e6 * R**3 / (E * 1e9 * h**3 / (12 * (1 - NU**2))) if p else 0.0
        z, X = relax_shape(gamma, pt, K, mesh)
        zetas.append(z)
        if keep_shapes:
            shapes.append(dict(p_MPa=p, E_GPa=E, X=X))
    return dict(pdb=inp["pdb"], title=inp["title"], lattice=inp["lattice"], hk=inp["hk"],
                T=inp["T"], R_nm=R * 1e9, h_nm=h * 1e9, gamma=gamma, support_K=K,
                zeta_band=(min(zetas), float(np.median(zetas)), max(zetas)),
                zeta_measured=a["zeta"], shapes=shapes)
