"""Secondary-structure type of the biggest generators (CA(i,i+3) distance: helix ~5 Å, strand ~10 Å)."""
import pickle
from collections import Counter
import numpy as np
from experiments.stage_b.run import load_set
from fgsd.decompose import decompose, simplify

def ss(seg):
    ca = by[seg.chain].ca[seg.start:seg.end]
    if len(ca) < 4: return "?"
    d = np.linalg.norm(ca[3:] - ca[:-3], axis=1)
    h, e = (d < 6.0).mean(), (d > 9.0).mean()
    return "helix" if h > 0.8 else "strand" if e > 0.8 else "mixed"


if __name__ == "__main__":

    chains, _ = load_set()
    by = {c.name: c for c in chains}
    fam = {c.name: c.meta["families"][0] for c in chains}
    ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))

    for lam, ml in [(60, 15), (20, 8)]:
        d = simplify(decompose(chains, ms, lam=lam, min_len=ml))
        sh = sorted(d.shared().items(), key=lambda kv: -len(kv[1]))
        print(f"--- λ={lam} min_len={ml}")
        for g, mem in sh[:8]:
            t = Counter(ss(d.segments[i]) for i in mem).most_common(2)
            f = Counter(fam[d.segments[i].chain] for i in mem)
            print(f"  g{g:<5} {len(mem):5d} inst  len~{np.mean([d.segments[i].size for i in mem]):4.0f}  "
                  f"SS={t}  top family {f.most_common(1)[0][1]/len(mem):.2f}")
        allss = Counter()
        for g, mem in sh:
            allss[Counter(ss(d.segments[i]) for i in mem).most_common(1)[0][0]] += 1
        print("  generator SS types:", dict(allss))
