"""Elastic network models: physics sanity checks."""
import numpy as np
import pytest

from fgsd.dynamics import (anm_hessian, cumulative_overlap, displacement, modes, motion_class,
                           overlaps, rmsd_after_projection, rtb_modes, screw)
from fgsd.rcsb import fetch_cif
from fgsd.structure import load_chain, random_rotation


@pytest.fixture(scope="module")
def ubq():
    return load_chain(fetch_cif("1UBQ"), "A", name="1UBQ.A").ca


def test_anm_has_six_zero_modes(ubq):
    H = anm_hessian(ubq)
    assert np.allclose(H, H.T)
    w = np.linalg.eigvalsh(H)
    assert np.sum(np.abs(w) < 1e-6) == 6                      # rigid translations + rotations
    assert w[6] > 1e-4
    t = np.tile([1.0, 0, 0], len(ubq))                         # a rigid translation costs nothing
    assert np.abs(H @ t).max() < 1e-9


def test_rtb_modes_are_rigid_within_blocks(ubq):
    blocks = [np.arange(0, 38), np.arange(38, 76)]
    w, v = rtb_modes(ubq, blocks)
    assert v.shape[1] == 6                                     # 2 blocks: 12 dofs − 6 rigid = 6
    assert np.allclose(v.T @ v, np.eye(6), atol=1e-8)          # orthonormal in Cartesian space
    for k in range(6):
        d = v[:, k].reshape(-1, 3)
        for idx in blocks:
            r = ubq[idx] - ubq[idx].mean(0)
            # rigid motion: d = v + ω × r, linear in (v, ω); fit and check the residual
            A = np.zeros((3 * len(idx), 6))
            for i, ri in enumerate(r):
                A[3 * i:3 * i + 3, :3] = np.eye(3)
                A[3 * i:3 * i + 3, 3:] = np.array([[0, ri[2], -ri[1]], [-ri[2], 0, ri[0]], [ri[1], -ri[0], 0]])
            x, *_ = np.linalg.lstsq(A, d[idx].ravel(), rcond=None)
            assert np.abs(A @ x - d[idx].ravel()).max() < 1e-8


def test_overlap_recovers_a_planted_mode(ubq):
    w, v = modes(anm_hessian(ubq))
    b = ubq + 3.0 * v[:, 2].reshape(-1, 3)                      # move along mode 3
    d, rmsd = displacement(ubq, b)
    assert rmsd > 0.2
    assert overlaps(v[:, :10], d)[2] > 0.95
    assert cumulative_overlap(v, d, 10) > 0.95
    assert rmsd_after_projection(ubq, d, v, 10) < 0.3 * rmsd


def test_screw_measures_a_hinge(ubq):
    rng = np.random.default_rng(0)
    fixed, moving = np.arange(0, 38), np.arange(38, 76)
    th = np.radians(30)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    pivot = ubq[37]
    b = ubq.copy()
    b[moving] = (ubq[moving] - pivot) @ Rz.T + pivot           # rotate domain 2 by 30° about z
    R = random_rotation(rng)                                    # and move everything arbitrarily
    b = b @ R.T + 5.0
    s = screw(ubq, b, fixed, moving)
    assert abs(s["angle"] - 30) < 0.5 and s["rigid_fit_rmsd"] < 1e-6
    assert abs(abs(np.array(s["axis"]) @ [0, 0, 1]) - 1) < 1e-6
    assert motion_class(s) == "hinge"


def test_screw_path_interpolates_and_recovers_motion():
    from fgsd.dynamics import rotation, screw_params, screw_transform
    rng = np.random.default_rng(1)
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    point = rng.normal(size=3) * 5
    R = rotation(axis, 40.0)
    t = point - R @ point + 2.0 * axis                         # 40° about the axis, 2 Å slide
    p = screw_params(R, t)
    assert abs(p["angle"] - 40.0) < 1e-6 and abs(p["slide"] - 2.0) < 1e-6
    R1, t1 = screw_transform(p, 1.0)
    assert np.allclose(R1, R) and np.allclose(t1, t)
    R0, t0 = screw_transform(p, 0.0)
    assert np.allclose(R0, np.eye(3)) and np.allclose(t0, 0)
    Rh, th = screw_transform(p, 0.5)                           # half the motion, twice, is the motion
    assert np.allclose(Rh @ Rh, R) and np.allclose(Rh @ th + th, t)


def test_rigid_domains_finds_interleaved_domains(ubq):
    from fgsd.dynamics import rigid_domains, rotation
    a = ubq.copy()
    moving = np.r_[0:20, 50:76]                                # non-contiguous domain
    b = a.copy()
    c = a[moving].mean(0)
    b[moving] = (a[moving] - c) @ rotation([0, 0, 1], 30).T + c + 1.0
    start = [np.arange(0, 38), np.arange(38, 76)]               # wrong contiguous guess
    lab = rigid_domains(a, b, start)
    assert len(set(lab[moving])) == 1 and lab[moving][0] >= 0
    rest = np.setdiff1d(np.arange(76), moving)
    assert len(set(lab[rest])) == 1 and lab[rest][0] != lab[moving][0]


def test_debye_length():
    from fgsd.md import debye_kappa
    assert abs(1 / debye_kappa(0.15) - 7.85) < 0.1             # ≈ 8 Å at physiological salt
