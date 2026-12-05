"""Does the decomposition put functional residues in particular generators?

For each generator g, the observed statistic is the density of annotated residues inside
its instances:  (annotated residues in instances of g) / (residues in instances of g).

Two independent null models, both preserving what the question should control for:

* "window"  - replace each instance by a random segment of the *same length* in the *same
  chain*. Controls for segment length, chain length and how many annotated residues each
  chain has. This is the null the enrichment claim needs.
* "shift"   - keep the segments, circularly shift each chain's annotation mask. Controls
  for the fact that annotated residues are themselves clustered in sequence.

p-values are one-sided (enrichment) and corrected across generators with Benjamini-Hochberg.
By default they are *exact*: under either null each instance's annotated count takes one
value per window position (or per shift) with equal probability, so the null distribution of
the total is the convolution of those per-instance distributions. That removes the floor of
a permutation test (with N draws and m tests, BH can never go below about m/N). The
permutation version is kept (method="perm") as a cross-check.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .annotate import Sites
from .decompose import Decomposition
from .structure import Chain


@dataclass
class Enrichment:
    generator: int
    n_instances: int
    n_chains: int
    mean_len: float
    total_res: int
    n_annotated: int
    density: float
    null_density: float
    enrichment: float
    p_window: float
    p_shift: float
    q_window: float = float("nan")
    label: str = ""
    captured: float = 0.0        # share of all annotated residues in the set that this generator holds
    freedom: float = 0.0         # mean (chain_len - seg_len)/chain_len: positional room the null had
    meta: dict = field(default_factory=dict)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        q[i] = prev
    return q


def _convolve_all(pmfs: list[np.ndarray]) -> np.ndarray:
    """Distribution of a sum of independent counts, by pairwise (tree) convolution."""
    from scipy.signal import fftconvolve
    if not pmfs:
        return np.array([1.0])
    pmfs = list(pmfs)
    while len(pmfs) > 1:
        nxt = []
        for k in range(0, len(pmfs) - 1, 2):
            a, b = pmfs[k], pmfs[k + 1]
            c = np.convolve(a, b) if min(len(a), len(b)) < 64 else fftconvolve(a, b)
            c = np.clip(c, 0, None)
            nxt.append(c / c.sum())
        if len(pmfs) % 2:
            nxt.append(pmfs[-1])
        pmfs = nxt
    return pmfs[0]


def _pmf(counts: np.ndarray) -> np.ndarray:
    return np.bincount(counts.astype(int)) / len(counts)


def _window_pmf(cum: np.ndarray, L: int, w: int) -> np.ndarray:
    starts = np.arange(0, max(L - w, 0) + 1)
    return _pmf(cum[starts + w] - cum[starts])


def _shift_pmf(a: np.ndarray, w: int) -> np.ndarray:
    L = len(a)
    ext = np.concatenate([[0], np.cumsum(np.concatenate([a, a]))])
    i = np.arange(L)
    return _pmf(ext[i + w] - ext[i])


def _tail(pmf: np.ndarray, k: int) -> float:
    return float(pmf[k:].sum()) if k < len(pmf) else 0.0


def _instances(dec: Decomposition, g: int) -> list[tuple[str, int, int]]:
    return [(dec.segments[i].chain, dec.segments[i].start, dec.segments[i].end)
            for i in dec.generators[g]]


def enrichment(chains: list[Chain], dec: Decomposition, sites: dict[str, Sites],
               kind: str = "catalytic", n_null: int = 2000, min_instances: int = 3,
               min_chains: int = 3, seed: int = 0, labels: dict[int, str] | None = None,
               min_freedom: float = 0.2, method: str = "exact",
               min_annotated_chains: int = 0) -> list[Enrichment]:
    """Generators whose instances leave less than `min_freedom` of the chain free are
    dropped: a segment that fills its chain makes the window null identical to the
    observation, so the test would be vacuous rather than negative.

    `min_annotated_chains` is an independent filter (Bourgon et al. 2010): only generators
    with at least this many instances in chains carrying *any* annotation are tested. The
    filter depends only on which chains a generator occupies, not on where annotated
    residues fall within them, so under either null it is independent of the p-value and BH
    remains valid; it removes tests that could never reach significance."""
    rng = np.random.default_rng(seed)
    ann = {c.name: (sites[c.name].catalytic if kind == "catalytic" else sites[c.name].binding)
           for c in chains if c.name in sites}
    lengths = {c.name: len(c) for c in chains}
    total_annotated = sum(int(a.sum()) for a in ann.values())
    cum = {name: np.concatenate([[0], np.cumsum(a)]) for name, a in ann.items()}

    rows = []
    for g, members in dec.generators.items():
        inst = [(ch, s, e) for ch, s, e in _instances(dec, g) if ch in ann]
        if len(inst) < min_instances or len({ch for ch, _, _ in inst}) < min_chains:
            continue
        if min_annotated_chains and len({ch for ch, _, _ in inst if cum[ch][-1] > 0}) < min_annotated_chains:
            continue
        free = float(np.mean([(lengths[ch] - (e - s)) / lengths[ch] for ch, s, e in inst]))
        if free < min_freedom:
            continue
        tot = sum(e - s for _, s, e in inst)
        if tot == 0:
            continue
        obs_n = sum(int(cum[ch][e] - cum[ch][s]) for ch, s, e in inst)
        dens = obs_n / tot

        if method == "exact":
            wp, sp, mean_null = [], [], 0.0
            for ch, s, e in inst:
                if cum[ch][-1] == 0:          # no annotation in this chain: count is always 0
                    continue
                pw = _window_pmf(cum[ch], lengths[ch], e - s)
                wp.append(pw)
                sp.append(_shift_pmf(ann[ch], e - s))
                mean_null += float((np.arange(len(pw)) * pw).sum())
            null_mean = mean_null / tot
            p_w = _tail(_convolve_all(wp), obs_n) if obs_n > 0 else 1.0
            p_s = _tail(_convolve_all(sp), obs_n) if obs_n > 0 else 1.0
        else:
            # permutation version: null 1 = same-length window, null 2 = circular shift
            null_w = np.zeros(n_null)
            for ch, s, e in inst:
                L, w = lengths[ch], e - s
                starts = rng.integers(0, max(L - w, 0) + 1, size=n_null)
                null_w += cum[ch][starts + w] - cum[ch][starts]
            null_w /= tot
            null_s = np.zeros(n_null)
            for ch, s, e in inst:
                a = ann[ch]
                L = len(a)
                sh = rng.integers(0, L, size=n_null)
                idx = (np.arange(s, e)[None, :] + sh[:, None]) % L
                null_s += a[idx].sum(1)
            null_s /= tot
            null_mean = float(null_w.mean())
            p_w = (1 + int((null_w >= dens).sum())) / (1 + n_null)
            p_s = (1 + int((null_s >= dens).sum())) / (1 + n_null)

        rows.append(Enrichment(
            generator=g, n_instances=len(inst), n_chains=len({c for c, _, _ in inst}),
            mean_len=float(np.mean([e - s for _, s, e in inst])), total_res=tot,
            n_annotated=obs_n, density=dens, null_density=null_mean,
            enrichment=dens / max(null_mean, 1e-12),
            p_window=max(p_w, 1e-300), p_shift=max(p_s, 1e-300),
            captured=obs_n / max(total_annotated, 1),
            freedom=float(np.mean([(lengths[ch] - (e - s)) / lengths[ch] for ch, s, e in inst])),
            label=(labels or {}).get(g, "")))

    q = bh(np.array([r.p_window for r in rows])) if rows else np.array([])
    for r, qi in zip(rows, q):
        r.q_window = float(qi)
    rows.sort(key=lambda r: (r.q_window, -r.enrichment))
    return rows


def concentration(chains: list[Chain], dec: Decomposition, sites: dict[str, Sites],
                  kind: str = "catalytic") -> dict:
    """How concentrated are annotated residues across generators?

    Reports the share of annotated residues held by the most enriched generators, and the
    share of all residues those generators occupy - a decomposition that merely cut the
    chains into big pieces would capture annotations in proportion to size.
    """
    ann = {c.name: (sites[c.name].catalytic if kind == "catalytic" else sites[c.name].binding)
           for c in chains if c.name in sites}
    per_gen_ann, per_gen_res = {}, {}
    for g in dec.generators:
        for ch, s, e in _instances(dec, g):
            if ch not in ann:
                continue
            per_gen_ann[g] = per_gen_ann.get(g, 0) + int(ann[ch][s:e].sum())
            per_gen_res[g] = per_gen_res.get(g, 0) + (e - s)
    tot_ann = sum(per_gen_ann.values())
    tot_res = sum(per_gen_res.values())
    order = sorted(per_gen_ann, key=lambda g: -per_gen_ann[g])
    curve = []
    ca = cr = 0
    for g in order:
        ca += per_gen_ann[g]
        cr += per_gen_res[g]
        curve.append({"generators": len(curve) + 1, "frac_annotated": ca / max(tot_ann, 1),
                      "frac_residues": cr / max(tot_res, 1)})
    return {"total_annotated": tot_ann, "total_residues": tot_res,
            "n_generators_with_annotation": sum(v > 0 for v in per_gen_ann.values()),
            "curve": curve[:40]}
