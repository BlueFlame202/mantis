"""How many real shared parts does the Foldseek prefilter throw away?

Sample pairs Foldseek rejected, run the same iterated subtraction on them, and compare the
hit rate with the pairs it kept.
"""
import json, pickle, random
from collections import defaultdict
import numpy as np
from experiments.stage_b.run import load_set
from fgsd.align import Params, all_pairs


if __name__ == "__main__":

    chains, _ = load_set()
    by = {c.name: c for c in chains}
    fam = {c.name: c.meta["families"][0] for c in chains}
    kept = {tuple(sorted(p)) for p in json.load(open("results/stage_b/pairs_full.json"))}
    ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))
    hit_pairs = {tuple(sorted((m.a, m.b))) for m in ms}
    print(f"kept pairs: {len(kept)}; kept pairs with >=1 rigid match: {len(hit_pairs)} ({100*len(hit_pairs)/len(kept):.1f}%)")

    names = sorted(by)
    random.seed(0)
    within, across = set(), set()
    while len(within) < 300 or len(across) < 300:
        a, b = random.sample(names, 2)
        p = tuple(sorted((a, b)))
        if p in kept:
            continue
        (within if fam[a] == fam[b] else across).add(p) if len(within if fam[a] == fam[b] else across) < 300 else None
    for label, pairs in (("within-family", sorted(within)), ("across-family", sorted(across))):
        m = all_pairs(chains, Params(), workers=8, pairs=pairs)
        got = defaultdict(int)
        for x in m:
            got[tuple(sorted((x.a, x.b)))] += len(x.idx_a)
        sizes = np.array(list(got.values()))
        print(f"rejected {label}: {len(pairs)} sampled, {len(got)} gave a rigid match "
              f"({100*len(got)/len(pairs):.1f}%); matched residues median "
              f"{np.median(sizes) if len(sizes) else 0:.0f}, max {sizes.max() if len(sizes) else 0}")
