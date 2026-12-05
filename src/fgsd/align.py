"""Pairwise local matching by iterated subtraction.

For chains A, B: superpose with US-align, keep residue pairs that coincide within
tolerance (CA distance and backbone-frame rotation), call that set a *match* (one rigid
transform = one shared part instance), remove it from both chains, and repeat on the
remainders. Each pair therefore yields a list of (A-residues, B-residues, R, t): the
shared component under its own frame. What is left over is A∖B and B∖A.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .structure import Chain, kabsch, process_pool, write_pdb

USALIGN = os.environ.get("USALIGN") or shutil.which("USalign") or "USalign"


@dataclass
class Params:
    ca_cut: float = 2.0        # Å, CA distance after superposition
    angle_cut: float = 45.0    # degrees, backbone-frame rotation difference
    min_run: int = 4           # matched runs shorter than this are dropped as noise
    min_match: int = 25        # a match must have at least this many residues
    max_iter: int = 6          # max matches per pair
    refine_iter: int = 3


@dataclass
class Match:
    a: str
    b: str
    idx_a: np.ndarray
    idx_b: np.ndarray
    R: np.ndarray
    t: np.ndarray
    rmsd: float
    level: int = 0       # 0 = strict tolerance, 1 = relaxed second pass


def usalign(A: Chain, B: Chain) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Return aligned (i, j) index pairs and the transform taking A onto B."""
    with tempfile.TemporaryDirectory() as d:
        pa, pb, pm = (os.path.join(d, x) for x in ("a.pdb", "b.pdb", "m.txt"))
        write_pdb(A, pa); write_pdb(B, pb)
        out = subprocess.run([USALIGN, pa, pb, "-m", pm, "-mol", "prot"],
                             capture_output=True, text=True, check=True).stdout
        rows = [l.split() for l in Path(pm).read_text().splitlines() if l[:1] in "012" and len(l.split()) == 5]
    M = np.array([[float(x) for x in r[1:]] for r in rows[:3]])
    t, R = M[:, 0], M[:, 1:]
    lines = out.splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith('(":"'))
    sa, sb = lines[k + 1], lines[k + 3]
    pairs, i, j = [], 0, 0
    for ca, cb in zip(sa, sb):
        if ca != "-" and cb != "-":
            pairs.append((i, j))
        i += ca != "-"; j += cb != "-"
    assert i == len(A) and j == len(B), (i, len(A), j, len(B))
    return pairs, R, t


def _rot_angle(R_rel: np.ndarray) -> np.ndarray:
    tr = np.trace(R_rel, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def _keep_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    out = mask.copy()
    i, L = 0, len(mask)
    while i < L:
        if mask[i]:
            j = i
            while j < L and mask[j]:
                j += 1
            if j - i < min_run:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def coincide(A: Chain, B: Chain, pairs: np.ndarray, R: np.ndarray, t: np.ndarray, p: Params) -> np.ndarray:
    """Boolean mask over `pairs`: which aligned pairs coincide within tolerance under (R, t)."""
    ia, ib = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(A.ca[ia] @ R.T + t - B.ca[ib], axis=1)
    Fa, Fb = A.frames()[ia], B.frames()[ib]
    ang = _rot_angle(np.einsum("nji,jk,nkl->nil", Fb, R, Fa))
    return (d < p.ca_cut) & (ang < p.angle_cut)


RELAXED = Params(ca_cut=3.0, angle_cut=70.0)


def _subtract(A: Chain, B: Chain, remA: np.ndarray, remB: np.ndarray, p: Params, level: int,
              max_iter: int) -> tuple[list[Match], np.ndarray, np.ndarray]:
    matches = []
    for _ in range(max_iter):
        if len(remA) < p.min_match or len(remB) < p.min_match:
            break
        sa, sb = A.subset(remA), B.subset(remB)
        pairs, R, t = usalign(sa, sb)
        if len(pairs) < p.min_match:
            break
        pairs = np.array(pairs)
        for _ in range(p.refine_iter):
            ok = coincide(sa, sb, pairs, R, t, p)
            if ok.sum() < 3:
                break
            R, t = kabsch(sa.ca[pairs[ok, 0]], sb.ca[pairs[ok, 1]])
        ok = coincide(sa, sb, pairs, R, t, p)
        # drop short runs (contiguous in the original chain A numbering)
        order = np.argsort(pairs[:, 0])
        pairs, ok = pairs[order], ok[order]
        ok = _keep_runs(ok, p.min_run)
        if ok.sum() < p.min_match:
            break
        ka, kb = remA[pairs[ok, 0]], remB[pairs[ok, 1]]
        d = np.linalg.norm(A.ca[ka] @ R.T + t - B.ca[kb], axis=1)
        matches.append(Match(A.name, B.name, ka, kb, R, t, float(np.sqrt((d ** 2).mean())), level))
        remA = np.setdiff1d(remA, ka)
        remB = np.setdiff1d(remB, kb)
    return matches, remA, remB


def local_matches(A: Chain, B: Chain, p: Params = Params(), relaxed: Params | None = None) -> list[Match]:
    """Iterated subtraction at strict tolerance `p`. If `relaxed` is given and the pair already
    shares a strict match, subtraction continues on the leftovers at the relaxed tolerance
    (level-1 matches), recovering parts that differ by conformational change (e.g. an
    inactive kinase N-lobe) without letting unrelated pairs match loosely."""
    remA, remB = np.arange(len(A)), np.arange(len(B))
    matches, remA, remB = _subtract(A, B, remA, remB, p, 0, p.max_iter)
    if relaxed is not None and matches:
        more, _, _ = _subtract(A, B, remA, remB, relaxed, 1, max(p.max_iter - len(matches), 1))
        matches += more
    return matches


def _job(args):
    A, B, p, relaxed = args
    return local_matches(A, B, p, relaxed)


def all_pairs(chains: list[Chain], p: Params = Params(), workers: int | None = None,
              relaxed: Params | None = None, pairs: list[tuple[str, str]] | None = None,
              progress: int = 0) -> list[Match]:
    """Subtract every pair, or only the given (name, name) pairs from a prefilter."""
    from concurrent.futures import ProcessPoolExecutor
    by = {c.name: c for c in chains}
    if pairs is None:
        jobs = [(chains[i], chains[j], p, relaxed)
                for i in range(len(chains)) for j in range(i + 1, len(chains))]
    else:
        jobs = [(by[a], by[b], p, relaxed) for a, b in pairs if a in by and b in by]
    out, done = [], 0
    with process_pool(workers) as ex:
        for ms in ex.map(_job, jobs, chunksize=4):
            out += ms
            done += 1
            if progress and (done % progress == 0 or done == len(jobs)):
                print(f"\r  subtract {done}/{len(jobs)} pairs, {len(out)} matches",
                      end="", flush=True)
    if progress:
        print()
    return out
