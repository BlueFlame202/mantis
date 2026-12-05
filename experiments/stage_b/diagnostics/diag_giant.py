"""Is the biggest generator coherent (members superpose on a central member) or chained?"""
import pickle, sys
from collections import Counter, defaultdict
import numpy as np
from experiments.stage_b.run import load_set
from fgsd.decompose import decompose
from fgsd.align import Params, _subtract
P = Params(min_match=5, min_run=3, max_iter=1)

def coincide_frac(i, j):
    a, b = segs[i], segs[j]
    A = by[a.chain].subset(np.arange(a.start, a.end))
    B = by[b.chain].subset(np.arange(b.start, b.end))
    m, _, _ = _subtract(A, B, np.arange(len(A)), np.arange(len(B)), P, 0, 1)
    n = len(m[0].idx_a) if m else 0
    return min(n / len(A), n / len(B))


if __name__ == "__main__":

    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    chains, _ = load_set()
    by = {c.name: c for c in chains}
    fam = {c.name: c.meta["families"][0] for c in chains}
    ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))
    dec = decompose(chains, ms, lam=lam, min_len=15)
    segs = dec.segments
    cover = 0.5
    deg = defaultdict(int)
    for (s, t), n in dec.links.items():
        if n >= cover * segs[s].size and n >= cover * segs[t].size:
            deg[s] += 1; deg[t] += 1

    rng = np.random.default_rng(0)
    sizes = sorted(dec.generators.items(), key=lambda kv: -len(kv[1]))
    for g, mem in sizes[:4]:
        med = max(mem, key=lambda i: deg[i])
        sample = rng.choice([i for i in mem if i != med], size=min(150, len(mem) - 1), replace=False)
        f = np.array([coincide_frac(med, j) for j in sample])
        fams = Counter(fam[segs[i].chain] for i in mem)
        print(f"g{g}: {len(mem)} instances, families {dict(fams.most_common(4))}")
        print(f"   medoid {segs[med].chain}[{segs[med].start}:{segs[med].end}] degree {deg[med]}")
        print(f"   members coinciding with medoid on >=50%: {(f>=0.5).mean():.2f}   median coverage {np.median(f):.2f}")
        sf = Counter(fam[segs[j].chain] for j, x in zip(sample, f) if x >= 0.5)
        nf = Counter(fam[segs[j].chain] for j, x in zip(sample, f) if x < 0.5)
        print(f"   coinciding by family {dict(sf)} | not coinciding {dict(nf)}")
