"""Do rigid-block (domain-level) elastic networks predict real conformational changes, and do
fgsd's blocks work as well as curated domains?

For each protein in the hinge panel (structures cached by experiments.hinges.run):
  1. pick the two structures that differ most over well-ordered core residues (a real change)
  2. from ONE structure, compute low-frequency modes with
       ANM          every residue free (baseline)
       RTB fgsd     blocks = fgsd decomposition segments (λ=250 and λ=60), learned from other proteins
       RTB CATH     blocks = CATH domains
       RTB random   same number of contiguous blocks at random positions (200 draws; the null)
       RTB oracle   best contiguous rigid partition of the actual change (an upper bound: it sees B)
  3. score how well the modes point towards the OTHER structure: best single-mode overlap and
     cumulative overlap of the first 6 modes (6 = the number of internal modes 2 blocks have, so
     every model is compared on the same budget)
  4. classify the observed motion as hinge or shear from the oracle's 2-block split.
Both directions (A→B and B→A) are predicted and reported.

    micromamba run -n fgsd python -m experiments.domain_dynamics.run
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

from fgsd.dynamics import (anm_hessian, cumulative_overlap, displacement, modes, motion_class,
                           overlaps, rmsd_after_projection, rtb_modes, screw)
from fgsd.structure import kabsch

from ..paths import RESULTS

HINGES = RESULTS / "hinges"
OUT = RESULTS / "domain_dynamics"
K = 6                     # mode budget for cumulative overlap
MIN_BLOCK = 15            # residues
N_RANDOM = 200
CUTOFF = 15.0             # Å, ANM spring cutoff


# --------------------------------------------------------------------------- the change A ↔ B

def ca_by_position(s: dict) -> dict[int, np.ndarray]:
    return {int(p): s["ca"][i] for i, p in enumerate(s["pos"]) if p >= 0}


def pick_pair(data: dict, mode: str = "states", min_cov: float = 0.85, core_frac: float = 0.9,
              trim: int = 5, cluster_cut: float = 2.0, min_cluster: int = 3):
    """Choose the conformational change A ↔ B, using Cα RMSD over core positions (observed in
    ≥ 90% of well-covered structures, minus `trim` residues at each end of the core range).

    mode="states" (default): average-linkage clusters at `cluster_cut` Å; A and B are the
    medoids of the two most populated clusters (with ≥ `min_cluster` members each). This
    compares typical states and is robust to one-off engineered constructs.
    mode="extreme": the single most different pair."""
    structs = data["structures"]
    cov = np.array([(s["pos"] >= 0).sum() for s in structs])
    cand = [s for s, c in zip(structs, cov) if c >= min_cov * cov.max()]
    maps = [ca_by_position(s) for s in cand]
    counts = {}
    for m in maps:
        for p in m:
            counts[p] = counts.get(p, 0) + 1
    core = sorted(p for p, n in counts.items() if n >= core_frac * len(cand))
    core = core[trim:len(core) - trim]
    n = len(cand)
    D = np.full((n, n), np.nan)
    for i in range(n):
        D[i, i] = 0.0
        for j in range(i + 1, n):
            common = [p for p in core if p in maps[i] and p in maps[j]]
            if len(common) < 0.9 * len(core):
                continue
            a = np.array([maps[i][p] for p in common]); b = np.array([maps[j][p] for p in common])
            R, t = kabsch(b, a)
            D[i, j] = D[j, i] = float(np.sqrt((((b @ R.T + t) - a) ** 2).sum(1).mean()))
    Dz = np.where(np.isnan(D), np.nanmax(D) * 2, D)               # incomparable pairs: far apart
    info = {}
    if mode == "states":
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        lab = fcluster(linkage(squareform(Dz, checks=False), "average"), cluster_cut, "distance")
        sizes = sorted(((np.sum(lab == c), c) for c in set(lab)), reverse=True)
        big = [c for sz, c in sizes if sz >= min_cluster][:2]
        if len(big) < 2:
            return None
        med = []
        for c in big:
            mem = np.nonzero(lab == c)[0]
            med.append(int(mem[np.argmin(Dz[np.ix_(mem, mem)].sum(1))]))
        i, j = med
        r = float(Dz[i, j])
        info = {"cluster_sizes": [int(sz) for sz, c in sizes[:5]], "n_clusters": len(sizes),
                "state_sizes": [int(np.sum(lab == c)) for c in big]}
    else:
        i, j = np.unravel_index(np.nanargmax(np.where(np.isnan(D), -1, D)), D.shape)
        r = float(D[i, j])
    common = sorted(p for p in maps[i] if p in maps[j])        # all shared positions, not just core
    a = np.array([maps[i][p] for p in common]); b = np.array([maps[j][p] for p in common])
    return cand[i]["name"], cand[j]["name"], np.array(common), a, b, r, info


# --------------------------------------------------------------------------- blocks

def blocks_from_cuts(positions: np.ndarray, cuts: list[int], min_block: int = MIN_BLOCK) -> list[np.ndarray]:
    """Contiguous blocks (indices into `positions`) separated at the given UniProt cut positions;
    blocks shorter than min_block are merged into their left neighbour (or right, at the start)."""
    idx_cuts = sorted({int(np.searchsorted(positions, c)) for c in cuts if positions[0] < c <= positions[-1]})
    edges = [0] + idx_cuts + [len(positions)]
    segs = [(edges[k], edges[k + 1]) for k in range(len(edges) - 1) if edges[k + 1] > edges[k]]
    merged = []
    for s, e in segs:
        if merged and (e - s < min_block or merged[-1][1] - merged[-1][0] < min_block):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_block:
        last = merged.pop(); merged[-1] = (merged[-1][0], last[1])
    return [np.arange(s, e) for s, e in merged]


def random_blocks(n: int, k: int, rng, min_block: int = MIN_BLOCK) -> list[np.ndarray]:
    free = n - k * min_block
    cuts = np.sort(rng.integers(0, free + 1, size=k - 1))
    sizes = np.diff(np.concatenate([[0], cuts, [free]])) + min_block
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return [np.arange(edges[i], edges[i + 1]) for i in range(k)]


def oracle_blocks(a: np.ndarray, b: np.ndarray, k: int, min_block: int = MIN_BLOCK, step: int = 2):
    """Best contiguous partition into k rigid blocks for the change A→B: minimises the summed
    squared residual of fitting each block from A to B by its own rigid transform (exact DP over
    cut positions every `step` residues). Uses the answer, so it's an upper bound for blocks."""
    n = len(a)
    pos = list(range(0, n, step)) + [n]
    m = len(pos)

    def cost(i, j):
        s, e = pos[i], pos[j]
        R, t = kabsch(a[s:e], b[s:e])
        return float((((a[s:e] @ R.T + t) - b[s:e]) ** 2).sum())
    INF = float("inf")
    best = np.full((k + 1, m), INF); back = np.zeros((k + 1, m), int)
    best[0, 0] = 0.0
    seg_cost = {}
    for kk in range(1, k + 1):
        for j in range(1, m):
            for i in range(0, j):
                if pos[j] - pos[i] < min_block or best[kk - 1, i] == INF:
                    continue
                c = seg_cost.get((i, j))
                if c is None:
                    c = seg_cost[(i, j)] = cost(i, j)
                if best[kk - 1, i] + c < best[kk, j]:
                    best[kk, j] = best[kk - 1, i] + c; back[kk, j] = i
    edges, j = [m - 1], m - 1
    for kk in range(k, 0, -1):
        j = back[kk, j]; edges.append(j)
    edges = [pos[e] for e in reversed(edges)]
    return [np.arange(edges[i], edges[i + 1]) for i in range(k)]


# --------------------------------------------------------------------------- scoring

def score(vecs: np.ndarray, d: np.ndarray, ca: np.ndarray) -> dict:
    k = min(K, vecs.shape[1])
    o = overlaps(vecs[:, :max(k, min(10, vecs.shape[1]))], d)
    return {"best_overlap": float(o.max()), "best_mode": int(o.argmax()) + 1,
            "cum_overlap": cumulative_overlap(vecs, d, k), "n_modes_used": k,
            "rmsd_left": rmsd_after_projection(ca, d, vecs, k)}


def evaluate(ca: np.ndarray, other: np.ndarray, block_sets: dict, rng) -> dict:
    d, rmsd = displacement(ca, other)
    H = anm_hessian(ca, CUTOFF)
    out = {"rmsd": rmsd, "models": {}}
    w, v = modes(H)
    out["models"]["ANM (all residues)"] = score(v, d, ca)
    for name, blocks in block_sets.items():
        if blocks is None or len(blocks) < 2:
            continue
        w, v = rtb_modes(ca, blocks, H=H)
        r = score(v, d, ca)
        r["n_blocks"] = len(blocks)
        out["models"][name] = r
        if name.startswith("RTB fgsd") or name == "RTB CATH":
            null = []
            for _ in range(N_RANDOM):
                rb = random_blocks(len(ca), len(blocks), rng)
                _, vr = rtb_modes(ca, rb, H=H)
                null.append(score(vr, d, ca)["cum_overlap"])
            null = np.array(null)
            r["random_cum_overlap_mean"] = float(null.mean())
            r["random_cum_overlap_p95"] = float(np.percentile(null, 95))
            r["p_vs_random"] = float((1 + (null >= r["cum_overlap"]).sum()) / (1 + len(null)))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="states", choices=["states", "extreme"],
                    help="compare the two most populated states (default) or the most different pair")
    args = ap.parse_args()
    summary_h = json.loads((HINGES / "summary.json").read_text())
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"K": K, "pairs": args.pairs, "proteins": {}}
    for acc, prot in summary_h["proteins"].items():
        data = pickle.loads((HINGES / "cache" / f"{acc}.pkl").read_bytes())
        picked = pick_pair(data, mode=args.pairs)
        if picked is None:
            print(f"{prot['name']}: fewer than two populated conformational states, skipped", file=sys.stderr)
            continue
        na, nb, positions, a, b, core_rmsd, state_info = picked
        if core_rmsd < 1.5:
            print(f"{prot['name']}: largest core change only {core_rmsd:.2f} Å, skipped", file=sys.stderr)
            continue
        sets = {}
        for src in ("fgsd λ=250", "fgsd λ=60", "CATH"):
            if prot["cuts"].get(src):
                bl = blocks_from_cuts(positions, prot["cuts"][src])
                sets[f"RTB {src}" if src != "CATH" else "RTB CATH"] = bl if len(bl) >= 2 else None
        nref = max([len(v) for v in sets.values() if v] + [2])
        sets[f"RTB oracle ({nref} blocks)"] = oracle_blocks(a, b, nref)
        o2 = oracle_blocks(a, b, 2)
        big, small = (o2[0], o2[1]) if len(o2[0]) >= len(o2[1]) else (o2[1], o2[0])
        mot = screw(a, b, big, small)
        entry = {"name": prot["name"], "A": na, "B": nb, "n_residues": len(positions),
                 "core_rmsd": core_rmsd, "states": state_info,
                 "blocks": {k: ([[int(positions[x[0]]) + 1, int(positions[x[-1]]) + 1] for x in v] if v else None)
                            for k, v in sets.items()},
                 "motion_2block": {**mot, "class": motion_class(mot),
                                   "blocks": [[int(positions[x[0]]) + 1, int(positions[x[-1]]) + 1] for x in o2]},
                 "A_to_B": {k: v for k, v in evaluate(a, b, sets, rng).items()},
                 "B_to_A": {k: v for k, v in evaluate(b, a, sets, rng).items()}}
        result["proteins"][acc] = entry
        print(f"{prot['name']:28s} {na} ↔ {nb}  RMSD {entry['A_to_B']['rmsd']:.1f} Å (core {core_rmsd:.1f}); "
              f"2-block motion: {mot['angle']:.0f}° {entry['motion_2block']['class']}", file=sys.stderr)
        for direction in ("A_to_B", "B_to_A"):
            for m, r in entry[direction]["models"].items():
                extra = (f"  random {r['random_cum_overlap_mean']:.2f} (95% {r['random_cum_overlap_p95']:.2f}), "
                         f"p={r['p_vs_random']:.3f}") if "p_vs_random" in r else ""
                nb_ = f" [{r['n_blocks']} blocks]" if "n_blocks" in r else ""
                print(f"   {direction} {m:24s}{nb_:12s} best {r['best_overlap']:.2f} (mode {r['best_mode']}), "
                      f"cum@{r['n_modes_used']} {r['cum_overlap']:.2f}, RMSD left {r['rmsd_left']:.1f}{extra}",
                      file=sys.stderr)
    out = OUT / f"summary_{args.pairs}.json"
    out.write_text(json.dumps(result, indent=1, default=float))
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
