"""S5 A regression: single disclination disk buckles near the literature threshold."""

import numpy as np
import pytest

from disclina.geometry.disk import disk_disclination


def test_disk_mesh():
    X0, edges, dihedrals = disk_disclination(6)
    # sites: apex + 5 sectors of N(N+1)/2
    assert len(X0) == 1 + 5 * 6 * 7 // 2
    # apex has coordination 5
    assert int(np.sum(edges == 0)) == 5
    # the flat embedding stretches tangentially (angle scaled 6/5): radial bonds stay 1,
    # tangential chords reach ~1.2 -- that stretch is the disclination's in-plane strain
    d = np.linalg.norm(X0[edges[:, 1]] - X0[edges[:, 0]], axis=1)
    assert d.min() > 1.0 - 1e-9 and d.max() < 1.25
    # interior edges have two triangles: Euler check V - E + F = 1 for a disk
    n_tri = 5 * 6 * 6  # 5 sectors, N^2 triangles each
    assert len(X0) - len(edges) + n_tri == 1


@pytest.mark.slow
def test_disk_buckling_threshold():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from disk_disclination import threshold

    g, _ = threshold(12)
    # Seung & Nelson 1988 quote ~154 for the continuum disk; the discrete N=12 disk with the
    # 0.01 R amplitude criterion lands slightly below and rises with N (133 -> 143 for 12 -> 20)
    assert 110.0 < g < 170.0
