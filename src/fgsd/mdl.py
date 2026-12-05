"""Minimum description length for choosing the resolution λ without annotations.

Encode every chain as a word over a generator dictionary:

    DL = Σ_g  len(g) · b_res                       dictionary (one representative per generator)
       + Σ_segments (log2 |G| + b_pose)            one symbol + one rigid placement per instance
       + Σ_shared instances  unexplained · b_res   residues no other member of g accounts for

where a residue is *explained* if some rigid match pairs it with a residue lying in another
instance of the same generator. Private generators (one instance) are paid for once, in
the dictionary. Fine λ gives many short generators and pays in symbols and placements;
coarse λ gives few generators whose instances contain unmatched inserts and pays in residuals.

Default bit costs: a residue's backbone frame to ~0.5 Å / 15° is ~20 bits; a rigid pose
(3 rotation + 3 translation parameters at ~10 bits each) is ~60 bits, about 3 residues.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .align import Match
from .decompose import Decomposition, decompose, simplify
from .structure import Chain


@dataclass
class DL:
    lam: float
    total: float
    dictionary: float
    symbols: float
    residual: float
    n_generators: int
    n_segments: int


def residue_generators(chains: list[Chain], dec: Decomposition) -> dict[str, np.ndarray]:
    out = {c.name: np.full(len(c), -1) for c in chains}
    for s in dec.segments:
        out[s.chain][s.start:s.end] = s.generator
    return out


def description_length(chains: list[Chain], matches: list[Match], dec: Decomposition,
                       b_res: float = 20.0, b_pose: float = 60.0, lam: float = float("nan")) -> DL:
    gen = residue_generators(chains, dec)
    shared = set(dec.shared())
    explained = {c.name: np.zeros(len(c), bool) for c in chains}
    for m in matches:
        ga, gb = gen[m.a][m.idx_a], gen[m.b][m.idx_b]
        same = (ga == gb) & np.isin(ga, list(shared))
        explained[m.a][m.idx_a[same]] = True
        explained[m.b][m.idx_b[same]] = True

    n_gen = len(dec.generators)
    dictionary = sum(float(np.median([dec.segments[i].size for i in segs])) for segs in dec.generators.values()) * b_res
    symbols = len(dec.segments) * (math.log2(max(n_gen, 2)) + b_pose)
    residual = 0.0
    for s in dec.segments:
        if s.generator in shared:
            residual += float((~explained[s.chain][s.start:s.end]).sum()) * b_res
    return DL(lam, dictionary + symbols + residual, dictionary, symbols, residual, n_gen, len(dec.segments))


def select_lambda(chains: list[Chain], matches: list[Match], lams=(10, 20, 30, 60, 90, 120, 180, 250, 350, 500),
                  b_res: float = 20.0, b_pose: float = 60.0, **kw) -> tuple[float, list[DL]]:
    rows = []
    for lam in lams:
        dec = simplify(decompose(chains, matches, lam=lam, **kw))
        rows.append(description_length(chains, matches, dec, b_res, b_pose, lam))
    best = min(rows, key=lambda r: r.total)
    return best.lam, rows
