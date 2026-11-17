"""Unit tests for the H3 face-rotation observable."""

import numpy as np

from disclina.analysis.observables import face_rotation
from disclina.geometry.triangulate import build_shell


def test_reference_and_dilation_give_zero():
    s = build_shell("kagome", 1, 1)
    fr = face_rotation(s, s.X0)
    assert abs(fr["mean"]) < 1e-12 and fr["std"] < 1e-12
    fr = face_rotation(s, 1.07 * s.X0)
    assert abs(fr["mean"]) < 1e-12 and fr["std"] < 1e-12


def test_rigid_rotation_cancels_in_the_mean():
    s = build_shell("snub", 2, 1)
    t = np.radians(3.0)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    fr = face_rotation(s, s.X0 @ R.T)
    # faces near +z rotate +, near -z rotate -: mean over the shell cancels
    assert abs(fr["mean"]) < 0.02 * t
    assert fr["std"] > 0.1 * t  # but individual faces do see the rotation


def test_single_face_twist_is_detected():
    s = build_shell("kagome", 2, 1)
    t = np.radians(2.0)
    X = np.array(s.X0)
    # rotate one hexagon's vertices about its centre direction; its angle must read ~t
    f = int(np.where((s.face_type == 6) & ~s.face_is_corner)[0][0])
    verts = s.faces[f]
    c = s.X0[verts].mean(axis=0)
    n = c / np.linalg.norm(c)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    X[verts] = c + (s.X0[verts] - c) @ R.T
    fr = face_rotation(s, X)
    assert abs(fr["angles"][f] - t) < 0.05 * t
