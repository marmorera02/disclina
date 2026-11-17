"""Tile-and-glue capsid model (elastic capsomer model).

Every polygon of the folded lattice becomes an independent protein *tile*: its corners are
private nodes, shrunk toward the tile centre so that a narrow gap of width g separates
neighbouring tiles. Tiles are thin elastic plates (triangulated with a centre node):

    stretch spring  k_s     = (sqrt3/2) E_s h_s                     (Y = E h for the network)
    hinge stiffness kappa_s = (2/sqrt3) E_s h_s^3 / (12 (1 - nu^2))  (plate bending modulus)

The gap between two tiles is bridged by a *glue strip*: two springs across the gap plus two
diagonals, so the interface resists both pulling apart and sliding. Glue springs follow a Morse
potential: harmonic with stiffness k_glue near rest, softening and breaking at the maximum
force F_max. The glue has (almost) no bending stiffness, so strips act as hinges.

Small holes where several tiles meet are closed by stiffness-free patches, only so the
enclosed volume is well defined. Pressure enters as -p V, whose gradient is exactly the
follower load p * area * normal on every facet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from ..geometry.icosa import FoldedGraph, fold
from ..geometry.tilings import circumradius
from ..geometry.triangulate import DEFAULT_SPECIES, SPECIES, sphere_radius
from . import terms

NU = 1.0 / 3.0
TILE, STRIP, HOLE = 0, 1, 2
RIM, SPOKE, GLUE_N, GLUE_D = 0, 1, 2, 3


def apothem(n: int) -> float:
    return 1.0 / (2.0 * np.tan(np.pi / n))


@dataclass(frozen=True)
class GlueShell:
    X0: np.ndarray
    R0: float
    gap: float
    node_tile: np.ndarray  # tile index per node (centres included)
    tile_species: np.ndarray
    tile_type: np.ndarray
    tile_is_corner: np.ndarray
    tile_nodes: list  # corner node ids per tile (CCW from outside)
    tile_center: np.ndarray  # centre node or -1
    springs: np.ndarray  # (S, 2)
    spring_kind: np.ndarray  # RIM / SPOKE / GLUE_N / GLUE_D
    spring_l0: np.ndarray
    spring_tile: np.ndarray  # tile for RIM/SPOKE, -1 for glue
    spring_pair: np.ndarray  # (S, 2) tiles bridged by glue, -1 otherwise
    tris: np.ndarray
    tri_kind: np.ndarray
    tri_owner: np.ndarray  # tile id for TILE triangles, -1 otherwise
    dihedrals: np.ndarray  # (D, 4)
    dihedral_class: np.ndarray  # 0 inside a tile, 1 glue hinge, 2 touches a hole (free)
    dihedral_tile: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return len(self.X0)

    @property
    def glue(self) -> np.ndarray:
        return (self.spring_kind == GLUE_N) | (self.spring_kind == GLUE_D)


def build_glue_shell(lattice: str | FoldedGraph, h: int | None = None, k: int | None = None,
                     gap: float = 0.1, species_map: dict[int, str] | None = None) -> GlueShell:
    fg = lattice if isinstance(lattice, FoldedGraph) else fold(lattice, h, k)
    smap = species_map or DEFAULT_SPECIES[fg.tiling.name]
    R0 = sphere_radius(fg.tiling.A, fg.T)
    Xs = fg.X / np.linalg.norm(fg.X, axis=1, keepdims=True) * R0
    faces = fg.faces
    ftype = fg.face_type
    shrink = {int(t): 1.0 - 0.5 * gap / apothem(int(t)) for t in np.unique(ftype)}

    nodes, node_tile, tile_nodes, tile_center = [], [], [], []
    corner_of = {}  # (tile, lattice vertex) -> node
    for p, f in enumerate(faces):
        c = Xs[f].mean(axis=0)
        s = shrink[int(ftype[p])]
        ids = []
        for v in f:
            corner_of[(p, int(v))] = len(nodes)
            ids.append(len(nodes))
            nodes.append(c + s * (Xs[v] - c))
            node_tile.append(p)
        tile_nodes.append(ids)
        if len(f) > 3:
            tile_center.append(len(nodes))
            nodes.append(c)
            node_tile.append(p)
        else:
            tile_center.append(-1)
    X0 = np.array(nodes)
    X0 = X0 / np.linalg.norm(X0, axis=1, keepdims=True) * np.linalg.norm(X0, axis=1,
                                                                         keepdims=True).mean()
    X0 *= R0 / np.linalg.norm(X0, axis=1).mean()

    springs, kind, l0, stile, spair = [], [], [], [], []
    tris, tkind, towner = [], [], []
    for p, _f in enumerate(faces):
        t = int(ftype[p])
        s = shrink[t]
        ids = tile_nodes[p]
        n = len(ids)
        for i in range(n):
            springs.append((ids[i], ids[(i + 1) % n]))
            kind.append(RIM)
            l0.append(s)
            stile.append(p)
            spair.append((-1, -1))
        if tile_center[p] >= 0:
            c = tile_center[p]
            for i in range(n):
                springs.append((c, ids[i]))
                kind.append(SPOKE)
                l0.append(s * circumradius(t))
                stile.append(p)
                spair.append((-1, -1))
                tris.append((c, ids[i], ids[(i + 1) % n]))
                tkind.append(TILE)
                towner.append(p)
        else:
            tris.append(tuple(ids))
            tkind.append(TILE)
            towner.append(p)

    # glue strips: face A has edge (u, v) CCW, face B has (v, u)
    edge_face = {}
    for p, f in enumerate(faces):
        for i in range(len(f)):
            edge_face[(int(f[i]), int(f[(i + 1) % len(f)]))] = p
    for (u, v), A in edge_face.items():
        B = edge_face[(v, u)]
        if A > B:
            continue
        sA, sB = shrink[int(ftype[A])], shrink[int(ftype[B])]
        Au, Av, Bu, Bv = (corner_of[(A, u)], corner_of[(A, v)], corner_of[(B, u)],
                          corner_of[(B, v)])
        straight = np.hypot(0.5 * (sA - sB), gap)
        diag = np.hypot(0.5 * (sA + sB), gap)
        for a, b, kk, ll in ((Au, Bu, GLUE_N, straight), (Av, Bv, GLUE_N, straight),
                             (Av, Bu, GLUE_D, diag), (Au, Bv, GLUE_D, diag)):
            springs.append((a, b))
            kind.append(kk)
            l0.append(ll)
            stile.append(-1)
            spair.append((A, B))
        tris += [(Av, Au, Bu), (Av, Bu, Bv)]
        tkind += [STRIP, STRIP]
        towner += [-1, -1]

    # hole patches around every lattice vertex (corners in CCW order around the vertex)
    vfaces: dict[int, list[int]] = {}
    for p, f in enumerate(faces):
        for v in f:
            vfaces.setdefault(int(v), []).append(p)
    for v, ps in vfaces.items():
        nrm = Xs[v] / np.linalg.norm(Xs[v])
        e1 = np.cross(nrm, [0.3, 0.5, 0.8])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        ang = []
        for p in ps:
            d = X0[corner_of[(p, v)]] - Xs[v]
            ang.append(np.arctan2(d @ e2, d @ e1))
        ring = [corner_of[(ps[i], v)] for i in np.argsort(ang)]
        for i in range(1, len(ring) - 1):
            tris.append((ring[0], ring[i], ring[i + 1]))
            tkind.append(HOLE)
            towner.append(-1)

    tris = np.array(tris, dtype=np.int64)
    tkind = np.array(tkind)
    towner = np.array(towner)
    half = {}
    for t, (a, b, c) in enumerate(tris):
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            if (x, y) in half:
                raise RuntimeError("glue shell not oriented")
            half[(int(x), int(y))] = (t, int(z))
    dih, dcls, dtile = [], [], []
    for (x, y), (t1, z1) in half.items():
        if x > y:
            continue
        if (y, x) not in half:
            raise RuntimeError("glue shell not closed")
        t2, z2 = half[(y, x)]
        dih.append((x, y, z1, z2))
        if HOLE in (tkind[t1], tkind[t2]):
            dcls.append(2)
            dtile.append(-1)
        elif tkind[t1] == TILE and tkind[t2] == TILE and towner[t1] == towner[t2]:
            dcls.append(0)
            dtile.append(towner[t1])
        else:
            dcls.append(1)
            dtile.append(-1)
    species = np.array([SPECIES.index(smap[int(t)]) for t in ftype])
    meta = dict(lattice=fg.tiling.name, h=fg.h, k=fg.k, T=fg.T, A=fg.tiling.A, R0=R0, gap=gap)
    return GlueShell(
        X0=X0, R0=R0, gap=gap, node_tile=np.array(node_tile), tile_species=species,
        tile_type=ftype.copy(), tile_is_corner=fg.face_is_corner.copy(), tile_nodes=tile_nodes,
        tile_center=np.array(tile_center), springs=np.array(springs, dtype=np.int64),
        spring_kind=np.array(kind), spring_l0=np.array(l0), spring_tile=np.array(stile),
        spring_pair=np.array(spair), tris=tris, tri_kind=tkind, tri_owner=towner,
        dihedrals=np.array(dih, dtype=np.int64), dihedral_class=np.array(dcls),
        dihedral_tile=np.array(dtile), meta=meta,
    )


@dataclass(frozen=True)
class GlueParams:
    """Material parameters in units: tile edge a = 1, (E h)_large = 2/sqrt3 so k_large = 1.

    h, E per species (index LARGE, SMALL, VOID); glue: stiffness k_glue (per spring, at rest)
    and the maximum force F_max a glue spring transmits before it breaks.
    """

    h: tuple = (0.4, 0.4, 0.4)
    E_rel: tuple = (1.0, 1.0, 1.0)  # E_s / E_large
    # Glue per interface type. A float applies to every pair; a dict maps pair labels
    # "LL", "LS", "SS", "LV", "SV", "VV" (L = large, S = small, V = void) to values, with
    # missing pairs falling back to the "default" key.
    k_glue: float | dict = 1.0
    F_max: float | dict = 0.2
    kappa_glue_rel: float = 1e-3  # glue hinge stiffness / large-tile hinge stiffness
    p: float = 0.0

    def glue_value(self, which: str, pair: str) -> float:
        v = getattr(self, which)
        if isinstance(v, dict):
            return float(v.get(pair, v["default"]))
        return float(v)

    def tile_k(self, s: int) -> float:
        Eh_large = 2.0 / np.sqrt(3.0)
        E_large = Eh_large / self.h[0]
        return np.sqrt(3.0) / 2.0 * E_large * self.E_rel[s] * self.h[s]

    def tile_kappa(self, s: int) -> float:
        E_large = (2.0 / np.sqrt(3.0)) / self.h[0]
        D = E_large * self.E_rel[s] * self.h[s] ** 3 / (12.0 * (1.0 - NU**2))
        return 2.0 / np.sqrt(3.0) * D

    # Morse V = D (1 - exp(-alpha x))^2: stiffness 2 D alpha^2, max force D alpha / 2
    # => alpha = k / (4 F_max), D = 8 F_max^2 / k
    def morse_alpha(self, pair: str = "LL") -> float:
        return self.glue_value("k_glue", pair) / (4.0 * self.glue_value("F_max", pair))

    def morse_D(self, pair: str = "LL") -> float:
        return 8.0 * self.glue_value("F_max", pair) ** 2 / self.glue_value("k_glue", pair)

    def r_break(self, pair: str = "LL") -> float:
        """Extension beyond rest length at which the glue force is maximal (inflection)."""
        return np.log(2.0) / self.morse_alpha(pair)


class GlueModel:
    def __init__(self, shell: GlueShell):
        self.shell = shell
        if float(terms.volume(jnp.asarray(shell.X0), jnp.asarray(shell.tris))) <= 0:
            raise ValueError("glue shell triangles are not outward oriented")
        S = jnp.asarray(shell.springs)
        glue = jnp.asarray(shell.glue)
        D = jnp.asarray(shell.dihedrals)
        T = jnp.asarray(shell.tris)
        l0 = jnp.asarray(shell.spring_l0)
        n = shell.N

        def parts(x, k, kap, mD, ma, p):
            X = x.reshape(n, 3)
            L = terms.edge_lengths(X, S)
            dl = L - l0
            harm = 0.5 * k * dl**2
            morse = mD * (1.0 - jnp.exp(-ma * dl)) ** 2
            e_spring = jnp.sum(jnp.where(glue, morse, harm))
            e_bend = terms.bending(X, D, kap)
            v = terms.volume(X, T)
            return e_spring, e_bend, v

        def energy(x, k, kap, mD, ma, p):
            es, eb, v = parts(x, k, kap, mD, ma, p)
            return es + eb - p * v

        self.raw_energy = energy
        self._parts = jax.jit(parts)
        self._vg = jax.jit(jax.value_and_grad(energy))
        self._e = jax.jit(energy)

    def stiffness(self, prm: GlueParams):
        sh = self.shell
        k = np.zeros(len(sh.springs))
        tile_sp = np.where(sh.spring_tile >= 0, sh.tile_species[np.maximum(sh.spring_tile, 0)], 0)
        for s in range(3):
            k[(~sh.glue) & (tile_sp == s)] = prm.tile_k(s)
        mD = np.ones(len(sh.springs))
        ma = np.ones(len(sh.springs))
        labels = self.glue_pair_labels()
        for lab in set(labels[sh.glue]):
            m = sh.glue & (labels == lab)
            k[m] = prm.glue_value("k_glue", lab)
            mD[m] = prm.morse_D(lab)
            ma[m] = prm.morse_alpha(lab)
        kap = np.zeros(len(sh.dihedrals))
        dsp = sh.tile_species[np.maximum(sh.dihedral_tile, 0)]
        for s in range(3):
            kap[(sh.dihedral_class == 0) & (dsp == s)] = prm.tile_kappa(s)
        kap[sh.dihedral_class == 1] = prm.kappa_glue_rel * prm.tile_kappa(0)
        return _Args(jnp.asarray(k), jnp.asarray(kap), jnp.asarray(mD), jnp.asarray(ma),
                     float(prm.p))

    def glue_pair_labels(self) -> np.ndarray:
        """Interface type per spring ("LS" etc. for glue, "" for tile springs)."""
        sh = self.shell
        code = np.array(["L", "S", "V"])
        out = np.full(len(sh.springs), "", dtype=object)
        g = sh.glue
        sp = np.sort(sh.tile_species[sh.spring_pair[g]], axis=1)
        out[g] = np.char.add(code[sp[:, 0]], code[sp[:, 1]])
        return out

    def r_break(self, prm: GlueParams) -> np.ndarray:
        """Break extension for every glue spring, in the order of glue_extension()."""
        labels = self.glue_pair_labels()[self.shell.glue]
        return np.array([prm.r_break(lab) for lab in labels])

    def energy(self, x, st) -> float:
        return float(self._e(jnp.ravel(x), *st.args()))

    def value_and_grad(self, x, st):
        e, g = self._vg(jnp.ravel(x), *st.args())
        return float(e), np.asarray(g)

    def parts(self, x, st) -> dict:
        s, b, v = self._parts(jnp.ravel(x), *st.args())
        return dict(E_stretch=float(s), E_bend=float(b), volume=float(v))

    def glue_extension(self, X: np.ndarray) -> np.ndarray:
        sh = self.shell
        L = np.linalg.norm(X[sh.springs[:, 1]] - X[sh.springs[:, 0]], axis=1)
        return (L - sh.spring_l0)[sh.glue]


@dataclass(frozen=True)
class _Args:
    k: jnp.ndarray
    kappa: jnp.ndarray
    mD: jnp.ndarray  # Morse depth per spring (unused for tile springs)
    ma: jnp.ndarray  # Morse alpha per spring
    p: float

    def args(self):
        return self.k, self.kappa, self.mD, self.ma, self.p
