"""End-to-end pilot: fetch -> pairwise iterated subtraction -> decomposition -> evaluation.

    micromamba run -n fgsd python -m experiments.pilot.run --workers 4
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from fgsd.align import RELAXED, Params, all_pairs
from fgsd.decompose import Decomposition, decompose, simplify
from fgsd.evaluate import evaluate
from fgsd.mdl import select_lambda
from fgsd.rcsb import CIF_DIR
from fgsd.structure import load_chain, write_pdb

from ..paths import RESULTS as OUT
from .chains import ANN_FILE, PILOT, fetch_pilot


def link_density(dec: Decomposition, matches) -> dict[int, float]:
    """Fraction of member pairs of each shared generator joined by a direct rigid match.
    Low density means the generator is held together by chains of links (non-transitivity)."""
    seg_at = {}
    for i, s in enumerate(dec.segments):
        seg_at.setdefault(s.chain, []).append((s.start, s.end, i))
    def seg(chain, idx):
        return {i for a, b, i in seg_at[chain] for r in idx[:: max(1, len(idx) // 8)] if a <= r < b}
    linked = set()
    for m in matches:
        for sa in seg(m.a, m.idx_a):
            for sb in seg(m.b, m.idx_b):
                linked.add((min(sa, sb), max(sa, sb)))
    out = {}
    for g, mem in dec.shared().items():
        n = len(mem)
        pairs = [(min(a, b), max(a, b)) for k, a in enumerate(mem) for b in mem[k + 1:]
                 if dec.segments[a].chain != dec.segments[b].chain]
        out[g] = sum(p in linked for p in pairs) / max(len(pairs), 1)
    return out


def load_matches(chains, p: Params, relaxed: bool, recompute: bool, workers: int | None = None):
    OUT.mkdir(exist_ok=True)
    cache = OUT / f"matches_ca{p.ca_cut}_mm{p.min_match}{'_relaxed' if relaxed else ''}.pkl"
    if cache.exists() and not recompute:
        return pickle.loads(cache.read_bytes())
    t0 = time.time()
    matches = all_pairs(chains, p, workers=workers, relaxed=RELAXED if relaxed else None)
    cache.write_bytes(pickle.dumps(matches))
    n1 = sum(getattr(m, "level", 0) == 1 for m in matches)
    print(f"{len(matches)} rigid matches ({n1} relaxed) over {len(chains)*(len(chains)-1)//2} pairs "
          f"in {time.time()-t0:.0f}s")
    return matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", default="auto", help="segment penalty, or 'auto' to choose by MDL")
    ap.add_argument("--min-len", type=int, default=15)
    ap.add_argument("--cover", type=float, default=0.5)
    ap.add_argument("--ca-cut", type=float, default=2.0)
    ap.add_argument("--min-match", type=int, default=25)
    ap.add_argument("--together", type=float, default=0.8, help="co-occurrence merge threshold (>=1 disables)")
    ap.add_argument("--relaxed", action="store_true", help="second subtraction pass at 3 Å / 70° for pairs with a strict match")
    ap.add_argument("--cluster", default="coherent", choices=["coherent", "components", "leiden"])
    ap.add_argument("--resolution", type=float, default=0.5, help="Leiden CPM resolution")
    ap.add_argument("--b-pose", type=float, default=60.0, help="MDL bits per rigid placement")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="processes to use (default: all cores)")
    args = ap.parse_args()

    ann = json.loads(ANN_FILE.read_text()) if ANN_FILE.exists() else fetch_pilot() # ANN_FILE = annotations file (see the data folder)
    print([(i.split('.')[0], i.split('.')[1]) for i in PILOT])
    chains = [load_chain(CIF_DIR / f"{i.split('.')[0]}.cif", i.split(".")[1], name=i) for i in PILOT]
    for c in chains:
        c.meta["label"] = PILOT[c.name]

    p = Params(ca_cut=args.ca_cut, min_match=args.min_match)
    matches = load_matches(chains, p, args.relaxed, args.recompute, args.workers)
    kw = dict(min_len=args.min_len, cover=args.cover, cluster=args.cluster, resolution=args.resolution,
              workers=args.workers)

    mdl_rows = None
    if args.lam == "auto":
        lam, mdl_rows = select_lambda(chains, matches, b_pose=args.b_pose, **kw)
        print("MDL over λ (bits, lower is better):")
        for r in mdl_rows:
            print(f"  λ={r.lam:<5g} DL={r.total/1000:6.1f}k  generators={r.n_generators:<3d} segments={r.n_segments}"
                  f"{'   <- chosen' if r.lam == lam else ''}")
    else:
        lam = float(args.lam)

    raw = decompose(chains, matches, lam=lam, **kw)
    r0 = evaluate(chains, raw, ann, min_len=args.min_len)
    dec = simplify(raw, together=args.together) if args.together < 1 else raw
    res = evaluate(chains, dec, ann, min_len=args.min_len)
    res["lam"] = lam
    res["raw"] = {k: r0[k] for k in ("n_segments", "n_generators", "n_shared_generators", "mean_ari",
                                      "random_mean_ari", "p_value", "boundary")}
    if mdl_rows:
        res["mdl"] = [r.__dict__ for r in mdl_rows]
    dens = link_density(dec, matches)
    for g, v in res["generators"].items():
        v["link_density"] = dens[g]

    frag = OUT / "generators"
    frag.mkdir(exist_ok=True)
    for f in frag.glob("*.pdb"):
        f.unlink()
    by = {c.name: c for c in chains}
    for g, segs in dec.shared().items():
        s = max((dec.segments[i] for i in segs), key=lambda s: s.size)
        c = by[s.chain]
        write_pdb(c.subset(np.arange(s.start, s.end)), frag / f"g{g:02d}_{s.chain}_{s.start}-{s.end}.pdb",
                  residue_numbers=c.seq_ids[s.start:s.end])

    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"\nλ={lam:g}  chains={res['n_chains']} segments={res['n_segments']} generators={res['n_generators']} "
          f"(shared={res['n_shared_generators']}), residues in shared parts={res['frac_residues_in_shared']:.2f}")
    print(f"ARI vs CATH: {res['mean_ari']:.3f}  random-segmentation baseline: {res['random_mean_ari']:.3f}  "
          f"p={res['p_value']:.4f}")
    b = res["boundary"]
    print(f"boundary (±10 res) precision {b['precision']:.2f} recall {b['recall']:.2f} | "
          f"random {b['random_precision']:.2f}/{b['random_recall']:.2f}")
    print("\nshared generators:")
    for g, v in res["generators"].items():
        print(f"  g{g:<3d} n={v['n']:<3d} len~{v['mean_len']:<5.0f} purity={v['purity']:.2f} "
              f"links={v['link_density']:.2f}  {v['label'][:40]}")
    print("\nwords (chain = product of generators):")
    for r in res["per_chain"]:
        print(f"  {r['chain']:8s} {PILOT[r['chain']]:15s} ARI={r['ari']:+.2f}  {' · '.join(f'g{g}' for g in r['word'])}")


if __name__ == "__main__":
    main()
