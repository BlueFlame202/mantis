"""What kind of matches does the prefilter lose? Size and secondary structure vs kept ones."""
import json, pickle, random
from collections import Counter
import numpy as np
from experiments.stage_b.run import load_set
from fgsd.align import Params, all_pairs
from fgsd.structure import ss_class

def runs_ss(m):
    """SS class of each contiguous matched run in chain A, weighted by run length."""
    idx = np.sort(m.idx_a); out = Counter()
    br = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    for r in br:
        out[ss_class(by[m.a], r[0], r[-1] + 1)] += len(r)
    return out

def summary(label, mm):
    sizes = np.array([len(m.idx_a) for m in mm])
    ss = Counter()
    for m in mm: ss += runs_ss(m)
    tot = sum(ss.values())
    print(f"{label:28s} n={len(mm):6d} size median {np.median(sizes):4.0f} p90 {np.percentile(sizes,90):4.0f} | "
          + "  ".join(f"{k} {100*v/tot:4.1f}%" for k, v in ss.most_common()))


if __name__ == "__main__":

    chains, _ = load_set()
    by = {c.name: c for c in chains}
    fam = {c.name: c.meta["families"][0] for c in chains}
    kept = {tuple(sorted(p)) for p in json.load(open("results/stage_b/pairs_full.json"))}
    ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))

    random.seed(1)
    summary("kept pairs (all matches)", random.sample(ms, 5000))
    names = sorted(by); rej = set()
    while len(rej) < 400:
        a, b = random.sample(names, 2)
        p = tuple(sorted((a, b)))
        if p not in kept and fam[a] == fam[b]:
            rej.add(p)
    lost = all_pairs(chains, Params(), workers=8, pairs=sorted(rej))
    summary("rejected within-family", lost)
