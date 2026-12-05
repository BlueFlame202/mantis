"""Compare a decomposition with CATH domain annotations, against random baselines."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .decompose import Decomposition, residue_labels
from .structure import Chain


def cath_labels(chain: Chain, ann: list[tuple[str, int, int]]) -> np.ndarray:
    """Per-residue CATH domain index (-1 = unannotated). Discontinuous pieces with the
    same name and that are listed as separate features stay separate domains, except that
    pieces with identical names are merged (CATH lists discontinuous domains this way)."""
    names = sorted({n for n, _, _ in ann})
    lab = np.full(len(chain), -1)
    for n, b, e in ann:
        lab[(chain.seq_ids >= b) & (chain.seq_ids <= e)] = names.index(n)
    return lab


def cath_names(chain: Chain, ann) -> np.ndarray:
    out = np.array([""] * len(chain), dtype=object)
    for n, b, e in ann:
        out[(chain.seq_ids >= b) & (chain.seq_ids <= e)] = n
    return out


def _boundaries(lab: np.ndarray) -> np.ndarray:
    return np.nonzero(lab[1:] != lab[:-1])[0] + 1


def boundary_f1(pred: np.ndarray, true: np.ndarray, tol: int = 10) -> tuple[int, int, int]:
    bp, bt = _boundaries(pred), _boundaries(true)
    tp_p = sum(np.any(np.abs(bt - b) <= tol) for b in bp)
    tp_t = sum(np.any(np.abs(bp - b) <= tol) for b in bt)
    return tp_p, len(bp), tp_t, len(bt)


def random_segmentation(L: int, k: int, min_len: int, rng) -> np.ndarray:
    if k <= 1 or L < k * min_len:
        return np.zeros(L, dtype=int)
    free = L - k * min_len
    cuts = np.sort(rng.integers(0, free + 1, size=k - 1))
    sizes = np.diff(np.concatenate([[0], cuts, [free]])) + min_len
    return np.repeat(np.arange(k), sizes)


def evaluate(chains: list[Chain], dec: Decomposition, ann: dict, min_len: int = 15,
             n_random: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    per_chain, rand_means = [], np.zeros(n_random)
    bf = np.zeros(4)
    rbf = np.zeros(4)
    for c in chains:
        a = ann.get(c.name, {}).get("CATH", [])
        if not a:
            continue
        true = cath_labels(c, a)
        pred = residue_labels(c, dec)
        keep = true >= 0
        ari = adjusted_rand_score(true[keep], pred[keep])
        k = len(set(pred))
        rs = np.array([adjusted_rand_score(true[keep], random_segmentation(len(c), k, min_len, rng)[keep])
                       for _ in range(n_random)])
        rand_means += rs
        f = boundary_f1(pred, true); bf += f
        rbf += boundary_f1(random_segmentation(len(c), k, min_len, rng), true)
        per_chain.append({"chain": c.name, "n_segments": k, "n_cath": len(set(true[keep])),
                          "ari": ari, "random_ari_mean": rs.mean(), "word": dec.words[c.name]})
    obs = np.mean([r["ari"] for r in per_chain])
    rand_means /= len(per_chain)
    p = (1 + (rand_means >= obs).sum()) / (1 + n_random)

    # purity of shared generators with respect to CATH domain names
    cname = {c.name: cath_names(c, ann.get(c.name, {}).get("CATH", [])) for c in chains}
    purity = {}
    for g, segs in dec.shared().items():
        labs = []
        for i in segs:
            s = dec.segments[i]
            names = [n for n in cname[s.chain][s.start:s.end] if n]
            labs.append(Counter(names).most_common(1)[0][0] if names else "(none)")
        top, n = Counter(labs).most_common(1)[0]
        purity[g] = {"label": top, "purity": n / len(labs), "n": len(labs),
                     "chains": sorted({dec.segments[i].chain for i in segs}),
                     "mean_len": float(np.mean([dec.segments[i].size for i in segs]))}

    total = sum(len(c) for c in chains)
    shared_res = sum(dec.segments[i].size for segs in dec.shared().values() for i in segs)
    return {
        "per_chain": per_chain,
        "mean_ari": obs, "random_mean_ari": float(rand_means.mean()), "p_value": p,
        "boundary": {"precision": bf[0] / max(bf[1], 1), "recall": bf[2] / max(bf[3], 1),
                     "random_precision": rbf[0] / max(rbf[1], 1), "random_recall": rbf[2] / max(rbf[3], 1)},
        "n_chains": len(chains), "n_generators": len(dec.generators),
        "n_shared_generators": len(dec.shared()), "n_segments": len(dec.segments),
        "frac_residues_in_shared": shared_res / total,
        "generators": purity,
    }
