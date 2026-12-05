"""Elastic network models at residue and domain level, and comparison with observed motions.

* ANM (anisotropic network model; Atilgan et al. 2001): Cα atoms joined by identical springs
  within a cutoff. The Hessian's lowest non-zero modes are the collective motions the network
  finds easiest.
* RTB (rotations–translations of blocks; Tama, Sanejouand et al. 2000): the same Hessian, but
  each block (a domain) may only move rigidly. Projecting onto 6 rigid-body degrees of freedom
  per block gives a small Hessian whose modes are pure domain motions. Blocks can be any
  residue sets: CATH domains, fgsd generators, random segments.
* Comparison with an observed change A → B: overlap between a mode and the displacement
  vector (Tama & Sanejouand 2001), and the cumulative overlap of the first k modes.
* Domain motion between two structures as a screw (rotation angle, axis, translation along it),
  with the hinge/shear distinction of Gerstein, Lesk & Chothia (1994).

All coordinates are Cα arrays of shape (N, 3); mode vectors have length 3N, ordered x1,y1,z1,…
"""
from __future__ import annotations

import numpy as np

from .structure import kabsch


# --------------------------------------------------------------------------- networks

def anm_hessian(ca: np.ndarray, cutoff: float = 15.0, gamma: float = 1.0) -> np.ndarray:
    """3N×3N ANM Hessian: a spring of stiffness `gamma` between every Cα pair within `cutoff` Å."""
    n = len(ca)
    d = ca[:, None, :] - ca[None, :, :]                  # (n, n, 3)
    r2 = (d ** 2).sum(-1)
    contact = (r2 < cutoff ** 2) & ~np.eye(n, dtype=bool)
    H = np.zeros((3 * n, 3 * n))
    with np.errstate(invalid="ignore", divide="ignore"):
        blocks = -gamma * d[:, :, :, None] * d[:, :, None, :] / r2[:, :, None, None]   # (n, n, 3, 3)
    blocks[~contact] = 0.0
    for i in range(n):
        H[3 * i:3 * i + 3, :] = blocks[i].transpose(1, 0, 2).reshape(3, 3 * n)
    for i in range(n):
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] = -blocks[i].sum(0)
    return H


def modes(H: np.ndarray, n_zero: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors (columns) sorted ascending, with the `n_zero` rigid-body
    modes of the whole molecule removed."""
    w, v = np.linalg.eigh(H)
    return w[n_zero:], v[:, n_zero:]


def rtb_projection(ca: np.ndarray, blocks: list[np.ndarray]) -> np.ndarray:
    """3N × 6B matrix with orthonormal columns: the rigid translations and rotations (about the
    block's centroid) of every block. Residues in no block are held fixed."""
    n = len(ca)
    cols = []
    for idx in blocks:
        idx = np.asarray(idx)
        c = ca[idx].mean(0)
        basis = np.zeros((3 * n, 6))
        for k in range(3):                               # translations
            basis[3 * idx + k, k] = 1.0
        for k in range(3):                               # rotations: e_k × (r − c)
            e = np.zeros(3); e[k] = 1.0
            disp = np.cross(e, ca[idx] - c)
            for a in range(3):
                basis[3 * idx + a, 3 + k] = disp[:, a]
        q, r = np.linalg.qr(basis)
        keep = np.abs(np.diag(r)) > 1e-8 * max(1.0, np.abs(np.diag(r)).max())   # drop degenerate dofs
        cols.append(q[:, keep])
    return np.hstack(cols)


def rtb_modes(ca: np.ndarray, blocks: list[np.ndarray], cutoff: float = 15.0,
              gamma: float = 1.0, H: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Domain-level modes: the ANM Hessian projected onto rigid motions of the blocks.
    Returns eigenvalues and Cartesian mode vectors (orthonormal columns), whole-molecule
    rigid-body modes removed. With B blocks there are at most 6B − 6 internal modes."""
    if H is None:
        H = anm_hessian(ca, cutoff, gamma)
    P = rtb_projection(ca, blocks)
    w, v = np.linalg.eigh(P.T @ H @ P)
    vc = P @ v
    return w[6:], vc[:, 6:]


# --------------------------------------------------------------------------- comparison

def displacement(ca_a: np.ndarray, ca_b: np.ndarray) -> tuple[np.ndarray, float]:
    """Displacement from A to B after optimally superposing B onto A, as a 3N vector, and the
    RMSD between them."""
    R, t = kabsch(ca_b, ca_a)
    b = ca_b @ R.T + t
    d = (b - ca_a).ravel()
    return d, float(np.sqrt(((b - ca_a) ** 2).sum(1).mean()))


def overlaps(vecs: np.ndarray, d: np.ndarray) -> np.ndarray:
    """|cos| between each mode (column) and the displacement vector."""
    dn = d / np.linalg.norm(d)
    return np.abs(vecs.T @ dn) / np.linalg.norm(vecs, axis=0)


def cumulative_overlap(vecs: np.ndarray, d: np.ndarray, k: int) -> float:
    """Fraction (as a cosine) of the displacement captured by the first k modes:
    sqrt(sum of squared overlaps). 1 = the change lies entirely in their span."""
    o = overlaps(vecs[:, :k], d)
    return float(np.sqrt((o ** 2).sum()))


def rmsd_after_projection(ca_a: np.ndarray, d: np.ndarray, vecs: np.ndarray, k: int) -> float:
    """RMSD to B left after moving A optimally within the span of the first k modes (linear)."""
    V = vecs[:, :k]
    c = V.T @ d                                          # modes are orthonormal
    resid = d - V @ c
    return float(np.sqrt((resid.reshape(-1, 3) ** 2).sum(1).mean()))


# --------------------------------------------------------------------------- domain motion

def screw(ca_a: np.ndarray, ca_b: np.ndarray, fixed: np.ndarray, moving: np.ndarray) -> dict:
    """Motion of one domain relative to another between two structures.

    Superpose B onto A on the `fixed` domain, then fit the rigid transform taking the `moving`
    domain from A to B. Returns its rotation angle (degrees), axis, translation along the axis
    (Å), and how much the moving domain's own fit leaves (RMSD, Å: low = moved rigidly)."""
    R0, t0 = kabsch(ca_b[fixed], ca_a[fixed])
    b = ca_b @ R0.T + t0
    R, t = kabsch(ca_a[moving], b[moving])
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    w, v = np.linalg.eig(R)
    axis = np.real(v[:, np.argmin(np.abs(w - 1))])
    axis /= np.linalg.norm(axis)
    moved = ca_a[moving] @ R.T + t
    fit = float(np.sqrt(((moved - b[moving]) ** 2).sum(1).mean()))
    # translation along the axis = component of the centroid's displacement along it
    c0, c1 = ca_a[moving].mean(0), b[moving].mean(0)
    along = float(abs((c1 - c0) @ axis))
    return {"angle": angle, "axis": axis.tolist(), "translation_along_axis": along,
            "centroid_shift": float(np.linalg.norm(c1 - c0)), "rigid_fit_rmsd": fit}


def motion_class(s: dict, hinge_angle: float = 15.0) -> str:
    """Hinge vs shear, after Gerstein, Lesk & Chothia: a hinge rotates the domain substantially
    (≥ `hinge_angle`) about an axis; a shear is a small rotation and slide along a packed
    interface; below 3° and 1 Å the domains effectively didn't move relative to each other."""
    if s["angle"] < 3 and s["centroid_shift"] < 1.0:
        return "none"
    return "hinge" if s["angle"] >= hinge_angle else "shear"


# --------------------------------------------------------------------------- rigid domains and screw paths

def rigid_domains(a: np.ndarray, b: np.ndarray, blocks: list[np.ndarray], n_iter: int = 20,
                  core_cut: float = 1.0, min_run: int = 5) -> np.ndarray:
    """Refine a starting partition into domains that each move rigidly between A and B.

    Alternates between fitting one rigid transform per domain and reassigning every residue to
    the transform that moves it best (two-transform k-means, so domains may be non-contiguous,
    as in maltose-binding protein's interleaved lobes); runs shorter than `min_run` residues are
    merged into the preceding run. Returns a label per residue: the domain index, or −1 for
    residues that no transform moves to within `core_cut` Å (hinges and floppy loops)."""
    lab = np.full(len(a), -1)
    for k, idx in enumerate(blocks):
        lab[np.asarray(idx)] = k
    nd = len(blocks)
    for _ in range(n_iter):
        res = np.full((nd, len(a)), np.inf)
        for k in range(nd):
            m = lab == k
            if m.sum() >= 4:
                R, t = kabsch(a[m], b[m])
                res[k] = np.linalg.norm(a @ R.T + t - b, axis=1)
        new = res.argmin(0)
        starts = np.flatnonzero(np.diff(np.concatenate([[-1], new])) != 0)
        ends = np.concatenate([starts[1:], [len(new)]])
        for s, e in zip(starts, ends):
            if e - s < min_run:
                new[s:e] = new[s - 1] if s > 0 else new[min(e, len(new) - 1)]
        if np.array_equal(new, lab):
            break
        lab = new
    out = lab.copy()
    for k in range(nd):
        m = lab == k
        R, t = kabsch(a[m], b[m])
        out[m & (np.linalg.norm(a @ R.T + t - b, axis=1) > core_cut)] = -1
    return out


def rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.radians(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def screw_params(R: np.ndarray, t: np.ndarray) -> dict:
    """The rigid motion x → R x + t as a screw: rotation `angle` (degrees) about a unit `axis`
    through `point`, plus a slide `slide` (Å) along the axis (Chasles' theorem)."""
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    w, v = np.linalg.eig(R)
    axis = np.real(v[:, np.argmin(np.abs(w - 1))])
    axis /= np.linalg.norm(axis)
    if angle > 1e-6:                     # orient the axis so the rotation is positive about it
        if np.allclose(rotation(axis, angle), R, atol=1e-4) is False:
            axis = -axis
    slide = float(axis @ t)
    point = np.linalg.lstsq(np.eye(3) - R, t - slide * axis, rcond=None)[0]
    return {"angle": angle, "axis": axis, "point": point, "slide": slide}


def screw_transform(p: dict, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Fraction `s` of the screw motion `p` (0 = identity, 1 = the full motion, values outside
    [0, 1] extrapolate along the same helical path). Returns R, t for x → R x + t."""
    R = rotation(p["axis"], s * p["angle"])
    t = p["point"] - R @ p["point"] + s * p["slide"] * p["axis"]
    return R, t
