"""Rolled tubes: geometry, open-shell energy, end-ring loads against thin-shell theory."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from disclina.energy.assign import Params, edge_stiffness
from disclina.energy.model import EnergyModel, Stiffness
from disclina.geometry.tilings import TILINGS
from disclina.geometry.triangulate import TILING_EDGE, build_shell
from disclina.geometry.tube import chiral_vector, roll
from disclina.solve.homogenize import effective_moduli
from disclina.solve.loads import drive_tube
from disclina.solve.minimize import relax

LATTICES = list(TILINGS)


def _interior(g, margin=3.0):
    z = g.X[:, 2]
    return (z > margin) & (z < g.length - margin)


# ------------------------------------------------------------------ geometry
@pytest.mark.parametrize("name", LATTICES)
@pytest.mark.parametrize("nm", [(6, 0), (4, 4), (5, 2)])
def test_roll_is_the_tiling(name, nm):
    g = roll(name, *nm, 14.0)
    t = g.tiling
    # every interior site has the coordination of the planar tiling
    deg = np.bincount(g.edges.ravel(), minlength=len(g.X))
    inner = _interior(g, 4.0)
    assert inner.sum() > 10 and np.all(deg[inner] == t.degree)
    # only polygons of the planar tiling, and no polygon wraps around the tube
    assert set(g.face_ngon.tolist()) <= set(t.face_types)
    # bonds have exactly unit length in the unrolled plane (wrap-around taken into account)
    Cn = np.linalg.norm(chiral_vector(t, *nm))
    d = g.uv[g.edges[:, 1]] - g.uv[g.edges[:, 0]]
    d[:, 0] -= Cn * np.rint(d[:, 0] / Cn)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-9)
    assert g.R0 == pytest.approx(Cn / (2 * np.pi))
    assert np.allclose(np.linalg.norm(g.X[:, :2], axis=1), g.R0)


@pytest.mark.parametrize("name", LATTICES)
def test_shell_is_an_annulus(name):
    s = build_shell(roll(name, 5, 2, 12.0))
    assert s.is_open
    # open cylinder: Euler characteristic 0, two free rims
    assert s.N - len(s.edges) + len(s.tris) == 0
    rim = s.boundary_halfedges
    assert len(rim) == int(s.edge_is_boundary.sum()) > 0
    assert np.all(s.edge_kind[s.edge_is_boundary] == TILING_EDGE)
    # every interior edge carries a hinge, rim edges do not
    assert len(s.dihedrals) == len(s.edges) - len(rim)


def _screw_maps_onto_itself(g, a):
    """Translation of the tiling by the lattice vector a, as a screw motion of the tube."""
    Cn = np.linalg.norm(chiral_vector(g.tiling, g.n, g.m))
    c_hat = chiral_vector(g.tiling, g.n, g.m) / Cn
    t_hat = np.array([-c_hat[1], c_hat[0]])
    phi = 2 * np.pi * (a @ c_hat) / Cn
    dz = a @ t_hat
    inner = _interior(g, 4.0)
    X = g.X[inner]
    c, s = np.cos(phi), np.sin(phi)
    Y = np.c_[c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1], X[:, 2] + dz]
    return np.max(cKDTree(g.X).query(Y)[0])


@pytest.mark.parametrize("name", ["kagome", "snub", "4.6.12"])
def test_tube_has_helical_symmetry(name):
    """The lattice translations act on the tube as screw motions (proper rotations plus a shift)."""
    g = roll(name, 5, 2, 30.0)
    assert _screw_maps_onto_itself(g, g.tiling.a1) < 1e-9
    assert _screw_maps_onto_itself(g, g.tiling.a2) < 1e-9


def _congruent(A, B, zA, zB, win=5.0):
    """Do the central windows of two node sets coincide after a rotation about z and a shift?"""
    a = A[np.abs(A[:, 2] - zA) < win]
    a0 = a[np.argmin(np.abs(a[:, 2] - zA))]
    tree = cKDTree(B)
    cand = B[np.abs(B[:, 2] - zB) < 1.0]
    for b0 in cand:
        phi = np.arctan2(b0[1], b0[0]) - np.arctan2(a0[1], a0[0])
        c, s = np.cos(phi), np.sin(phi)
        Y = np.c_[c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1], a[:, 2] + b0[2] - a0[2]]
        if np.max(tree.query(Y)[0]) < 1e-6:
            return True
    return False


def test_only_proper_rotations_chirality():
    """Mirroring an (n, m) tube gives the (m, n) tube, never (n, m) itself: nothing is mirrored."""
    mirror = np.array([-1.0, 1.0, 1.0])
    L = 30.0
    a, b = roll("kagome", 5, 2, L), roll("kagome", 2, 5, L)
    assert a.chiral and b.chiral
    Xa = a.X * mirror
    assert _congruent(Xa, b.X, L / 2, L / 2)
    assert not _congruent(Xa, a.X, L / 2, L / 2)
    # achiral wrappings are their own mirror image
    z = roll("kagome", 6, 0, L)
    assert _congruent(z.X * mirror, z.X, L / 2, L / 2)
    # the snub lattice is chiral even for (6, 0)
    s = roll("snub", 6, 0, L)
    assert not _congruent(s.X * mirror, s.X, L / 2, L / 2)


def test_tube_validation():
    with pytest.raises(ValueError):
        roll("triangular", 2, 0, 10.0)  # circumference 2: a bond would wrap twice
    with pytest.raises(ValueError):
        roll("kagome", 1, 0, 10.0)  # circumference 2
    with pytest.raises(ValueError):
        roll("triangular", 0, 0, 10.0)


# ------------------------------------------------------------------ open-shell energy
def test_rim_stiffness_is_half():
    s = build_shell(roll("triangular", 8, 0, 8.0))
    k = edge_stiffness(s, Params())
    assert np.allclose(k[s.edge_is_boundary], 0.5)
    assert np.allclose(k[~s.edge_is_boundary], 1.0)


def test_open_shell_energy():
    s = build_shell(roll("kagome", 5, 2, 12.0))
    m = EnergyModel(s)
    prm = Params.from_dimensionless(gamma_nom=400, R0=s.R0, rho=0.8, p_tilde=5.0)
    st = Stiffness.from_params(s, prm)
    # the capped volume does not depend on where the tube sits
    v0 = m.parts(s.X0, st)["volume"]
    assert v0 > 0
    assert m.parts(s.X0 + [3.0, -2.0, 5.0], st)["volume"] == pytest.approx(v0, rel=1e-12)
    # exact gradient (with pressure) against a central difference
    rng = np.random.default_rng(1)
    X = s.X0 + 1e-2 * rng.standard_normal(s.X0.shape)
    d = rng.standard_normal(X.shape)
    h = 1e-6
    fd = (m.energy(X + h * d, st) - m.energy(X - h * d, st)) / (2 * h)
    assert fd == pytest.approx(float(m.value_and_grad(X, st)[1] @ d.ravel()), rel=1e-6)
    # rigid motions cost nothing
    th = 0.3
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    assert m.energy(X @ Rz.T + [1.0, 2.0, 3.0], st) == pytest.approx(m.energy(X, st), rel=1e-10)


def test_inward_tube_refused():
    s = build_shell(roll("triangular", 8, 0, 8.0))
    import dataclasses

    flipped = dataclasses.replace(s, tris=s.tris[:, ::-1].copy())
    with pytest.raises(ValueError):
        EnergyModel(flipped)


# ------------------------------------------------------------------ loads vs thin-shell theory
def test_tube_rigidities_match_continuum():
    """Axial, bending and torsional rigidity of a thin cylinder from the homogenised moduli
    (no fitting): EA = 2 pi R Y, EI = pi R^3 Y, GJ = pi R^3 Y / (1 + nu)."""
    s = build_shell(roll("triangular", 20, 0, 30.0))
    m = EnergyModel(s)
    prm = Params.from_dimensionless(gamma_nom=300.0, R0=s.R0, rho=1.0)
    X = relax(m, prm, perturb=0.0).X
    mod = effective_moduli("triangular", prm)
    Y, nu = mod["Y"], mod["nu"]
    R = float(np.mean(np.linalg.norm(X[:, :2], axis=1)))
    small = np.linspace(0.0, 0.02, 4)[1:]
    pull = drive_tube(m, prm, X, "pull", small)
    L = pull.L_free
    assert pull.stiffness() * L == pytest.approx(2 * np.pi * R * Y, rel=0.05)
    bend = drive_tube(m, prm, X, "bend", small)
    assert bend.stiffness() * L == pytest.approx(np.pi * R**3 * Y, rel=0.06)
    twist = drive_tube(m, prm, X, "twist", small)
    assert twist.stiffness() * L == pytest.approx(np.pi * R**3 * Y / (1 + nu), rel=0.05)
    # pushing mirrors pulling up to the second-order (strain ~ 2 %) asymmetry
    push = drive_tube(m, prm, X, "push", -small)
    assert push.stiffness() == pytest.approx(pull.stiffness(), rel=0.01)


def test_drive_tube_input_checks():
    s = build_shell(roll("triangular", 8, 0, 8.0))
    m = EnergyModel(s)
    prm = Params.from_dimensionless(gamma_nom=100.0, R0=s.R0)
    with pytest.raises(ValueError):
        drive_tube(m, prm, s.X0, "tz", [0.01], free=("tz",))
    with pytest.raises(ValueError):
        drive_tube(m, prm, s.X0, "nonsense", [0.01])


# ------------------------------------------------------------------ physical entry point
def test_tube_response_units_and_gamma():
    from disclina.tubes import tube_response

    a_nm, h_nm, E = 4.0, 1.5, 2.0
    r = tube_response("triangular", 10, 0, length_nm=48, a_nm=a_nm, h_nm=h_nm, E_GPa=E)
    # slenderness from the physical wall, recorded as nominal and effective (equal for the
    # single-protein triangular lattice)
    assert r.gamma_eff == pytest.approx(12 * (1 - 1 / 9) * (r.R_nm / h_nm) ** 2, rel=1e-6)
    assert r.gamma_nom == pytest.approx(r.gamma_eff, rel=1e-3)
    # the physical axial stiffness is 2 pi R E h up to the lattice's own deviation from theory
    assert r.EA_N == pytest.approx(2 * np.pi * r.R_nm * 1e-9 * E * 1e9 * h_nm * 1e-9
                                   * r.ratios["EA"], rel=0.02)
    assert all(0.9 < v < 1.1 for v in r.ratios.values())
    assert r.persistence_um == pytest.approx(r.EI_Nm2 / (1.380649e-23 * 298) * 1e6)
    assert not r.chiral
    assert roll("triangular", 9, 2, 8.0).chiral  # (9, 2) winds around the axis


def test_tube_response_two_protein_hits_target_gamma():
    from disclina.tubes import tube_response

    r = tube_response("kagome", 6, 0, length_nm=60, a_nm=5.0, h_nm=2.0, E_GPa=1.0, rho=0.5)
    assert r.gamma_eff == pytest.approx(12 * (1 - 1 / 9) * (r.R_nm / 2.0) ** 2, rel=1e-6)
    assert r.rho == 0.5
    assert r.gamma_nom != pytest.approx(r.gamma_eff, rel=1e-3)  # nominal and effective differ


def test_indent_tube_from_the_side():
    """A tube lying on the substrate, pressed along x: smooth, monotonic, direction validated."""
    from disclina.solve.indent import indent, symmetry_axis

    s = build_shell(roll("triangular", 12, 0, 12.0))
    m = EnergyModel(s)
    prm = Params.from_dimensionless(gamma_nom=200.0, R0=s.R0)
    X = relax(m, prm, perturb=0.0).X
    r = indent(m, prm, X, axis=np.array([1.0, 0.0, 0.0]), depth_max_frac=0.15, n_steps=5)
    assert r.force[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(r.force) > 0) and r.spring_constant() > 0
    with pytest.raises(ValueError):
        symmetry_axis(np.zeros(3))
    assert np.allclose(symmetry_axis([0, 3, 4]), [0, 0.6, 0.8])


# ------------------------------------------------------------------ strained (oblique) lattices
def _basis(sx=1.0, sy=1.0, shear=0.0):
    return np.array([sx, 0.0]), np.array([sx * (0.5 + shear), sy * np.sqrt(3) / 2])


def test_strained_tube_geometry_and_rest_lengths():
    a1, a2 = _basis(1.0, 1.3, 0.2)
    g = roll("triangular", 12, 0, 14.0, basis=(a1, a2))
    assert g.strained and g.R0 == pytest.approx(12 * np.linalg.norm(a1) / (2 * np.pi))
    s = build_shell(g)
    # tile edges have exactly the three strained bond lengths: no pre-stress
    lens = {round(float(np.linalg.norm(v)), 6) for v in (a1, a2, a2 - a1)}
    assert {round(float(x), 6) for x in s.edge_l0} <= lens
    # the ideal lattice is untouched (same topology, same counts as an unstrained tube)
    g0 = roll("triangular", 12, 0, 14.0)
    assert len(roll("triangular", 12, 0, 14.0, basis=(g0.tiling.a1, g0.tiling.a2)).edges) \
        == len(g0.edges)
    # degree of every interior site is still 6 and the lattice orientation is protected
    deg = np.bincount(g.edges.ravel(), minlength=len(g.X))
    assert np.all(deg[(g.X[:, 2] > 3) & (g.X[:, 2] < 11)] == 6)
    with pytest.raises(ValueError):
        roll("triangular", 12, 0, 14.0, basis=(a1, np.array([a2[0], -a2[1]])))  # a mirror image


def test_strained_tube_matches_cauchy_born_theory():
    """Orthotropic thin-shell rigidities from the Cauchy-Born tensor of the strained network."""
    from disclina.solve.homogenize import triangular_network_tensor

    a1, a2 = _basis(1.0, 1.3)
    g = roll("triangular", 16, 0, 22.0, basis=(a1, a2))
    s = build_shell(g)
    m = EnergyModel(s)
    prm = Params.from_dimensionless(gamma_nom=300.0, R0=g.R0)
    X = relax(m, prm, perturb=0.0).X
    T = triangular_network_tensor(a1, a2)
    Yz = T["C22"] - T["C12"] ** 2 / T["C11"]
    R = float(np.mean(np.linalg.norm(X[:, :2], axis=1)))
    small = np.linspace(0.0, 0.02, 4)[1:]
    pull = drive_tube(m, prm, X, "pull", small)
    L = pull.L_free
    assert pull.stiffness() * L == pytest.approx(2 * np.pi * R * Yz, rel=0.05)
    assert drive_tube(m, prm, X, "bend", small).stiffness() * L == pytest.approx(
        np.pi * R**3 * Yz, rel=0.06)
    assert drive_tube(m, prm, X, "twist", small).stiffness() * L == pytest.approx(
        2 * np.pi * R**3 * T["C66"], rel=0.05)
    # the unstrained network reproduces the isotropic values of the homogenisation module
    T0 = triangular_network_tensor([1.0, 0.0], [0.5, np.sqrt(3) / 2])
    assert T0["C22"] - T0["C12"] ** 2 / T0["C11"] == pytest.approx(2 / np.sqrt(3))
    assert T0["C66"] == pytest.approx(np.sqrt(3) / 4)


def test_oblique_lattice_couples_stretch_and_twist():
    """A sheared lattice makes a tube twist when it is stretched; the amount follows from the
    compliance of the anisotropic shell, and an unsheared lattice does not twist."""
    from disclina.solve.homogenize import triangular_network_tensor
    from disclina.solve.loads import end_rings

    free = ("tx", "ty", "wx", "wy", "wz")
    out = {}
    for shear in (0.0, 0.3):
        a1, a2 = _basis(shear=shear)
        g = roll("triangular", 16, 0, 22.0, basis=(a1, a2))
        s = build_shell(g)
        m = EnergyModel(s)
        prm = Params.from_dimensionless(gamma_nom=300.0, R0=g.R0)
        X = relax(m, prm, perturb=0.0).X
        bot, top = end_rings(X)
        L = float(X[top, 2].min() - X[bot, 2].max())
        R = float(np.mean(np.linalg.norm(X[:, :2], axis=1)))
        dz = np.array([0.02 * L])
        res = drive_tube(m, prm, X, "pull", dz, free=free)
        S = triangular_network_tensor(a1, a2)["S"]
        out[shear] = (res.pose[0, 5], S[2, 1] / S[1, 1] * dz[0] / R)
    assert abs(out[0.0][0]) < 1e-4  # no coupling without shear
    assert out[0.3][0] == pytest.approx(out[0.3][1], rel=0.05) and out[0.3][1] != 0


def test_strained_tube_round_trip_through_lattice_recovery():
    """The lattice measured back from the node positions is the strained lattice that was rolled."""
    from disclina.capsid.helical import (
        HelicalLattice,
        fit_axis,
        lattice_from_positions,
        lattice_relation,
        unroll,
    )

    a1, a2 = _basis(1.0, 1.1, 0.25)
    g = roll("triangular", 10, 3, 24.0, basis=(a1, a2))
    pt, w = fit_axis(g.X)
    x, z, r = unroll(g.X, pt, w)
    L = lattice_from_positions(x, z, 2 * np.pi * r)
    assert L.ok and L.commensurate
    # the recovered lattice lives in the tube frame (circumference along x): rotate the basis there
    C = 10 * a1 + 3 * a2
    th = -np.arctan2(C[1], C[0])
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ref = HelicalLattice(status="lattice", a1=Rm @ a1, a2=Rm @ a2)
    assert lattice_relation(L, ref)[0] == "equal"


# ------------------------------------------------------------------ per-direction bond stiffness
def test_edge_classes_of_a_triangular_tube():
    import dataclasses

    s = build_shell(roll("triangular", 12, 0, 12.0))
    cls = s.edge_class
    assert cls is not None and set(np.unique(cls)) == {0, 1, 2}
    # an (n, 0) tube: a1 bonds run around the circumference, the other two are symmetric
    assert abs(int((cls == 1).sum()) - int((cls == 2).sum())) <= 12
    # relative stiffness multiplies exactly the edges of its class
    k0 = edge_stiffness(s, Params())
    k1 = edge_stiffness(s, Params(k_class=(2.0, 1.0, 0.5)))
    for c, f in enumerate((2.0, 1.0, 0.5)):
        assert np.allclose(k1[cls == c], f * k0[cls == c])
    # other tilings carry no classes and refuse k_class
    sk = build_shell(roll("kagome", 6, 0, 8.0))
    assert sk.edge_class is None
    with pytest.raises(ValueError):
        edge_stiffness(sk, Params(k_class=(1.0, 1.0, 1.0)))
    assert dataclasses.replace(s).edge_class is not None


def test_anisotropic_bond_stiffness_matches_cauchy_born():
    from disclina.solve.homogenize import triangular_network_tensor
    from disclina.solve.loads import end_rings

    a1, a2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    free = ("tx", "ty", "wx", "wy", "wz")
    g = roll("triangular", 16, 0, 22.0)
    s = build_shell(g)
    m = EnergyModel(s)
    for k_class, twist_expected in (((1.4, 0.8, 0.8), False), ((1.5, 0.6, 0.9), True)):
        prm = Params.from_dimensionless(gamma_nom=300.0, R0=g.R0, k_class=k_class)
        X = relax(m, prm, perturb=0.0).X
        T = triangular_network_tensor(a1, a2, k=k_class)
        bot, top = end_rings(X)
        L = float(X[top, 2].min() - X[bot, 2].max())
        R = float(np.mean(np.linalg.norm(X[:, :2], axis=1)))
        Yz = T["C22"] - T["C12"] ** 2 / T["C11"]
        small = np.linspace(0.0, 0.02, 4)[1:]
        pull = drive_tube(m, prm, X, "pull", small * L)
        assert pull.stiffness() * L == pytest.approx(2 * np.pi * R * Yz, rel=0.05)
        if not twist_expected:  # symmetric about the axis: orthotropic formulas apply
            assert abs(T["C16"]) < 1e-12 and abs(T["C26"]) < 1e-12
            assert drive_tube(m, prm, X, "twist", small).stiffness() * L == pytest.approx(
                2 * np.pi * R**3 * T["C66"], rel=0.05)
        else:  # unsymmetric: stretching twists the tube, by the compliance of the anisotropic shell
            S = T["S"]
            dz = np.array([0.02 * L])
            res = drive_tube(m, prm, X, "pull", dz, free=free)
            assert S[2, 1] != 0
            assert res.pose[0, 5] == pytest.approx(S[2, 1] / S[1, 1] * dz[0] / R, rel=0.06)
