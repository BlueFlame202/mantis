"""Family mixing of generators on the Stage B set, per grouping method and λ."""
import pickle, sys, time
from collections import Counter
from experiments.stage_b.run import load_set
from fgsd.decompose import decompose, simplify


if __name__ == "__main__":

    chains, _ = load_set()
    fam = {c.name: c.meta["families"][0] for c in chains}
    L = sum(len(c) for c in chains)
    ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))
    for method in sys.argv[1].split(","):
        for lam, ml in [(250, 15), (60, 15), (20, 8)]:
            t = time.time()
            d = simplify(decompose(chains, ms, lam=lam, min_len=ml, cluster=method))
            sh = d.shared()
            big = max(sh.values(), key=len)
            mixed = 0
            for mem in sh.values():
                f = Counter(fam[d.segments[i].chain] for i in mem)
                if len(mem) >= 10 and f.most_common(1)[0][1] / len(mem) < 0.9:
                    mixed += 1
            fb = Counter(fam[d.segments[i].chain] for i in big)
            print(f"{method:10s} λ={lam:<4} min_len={ml:<3} {time.time()-t:5.0f}s  shared={len(sh):5d}  "
                  f"largest={len(big):5d} inst ({100*sum(d.segments[i].size for i in big)/L:4.1f}% res) "
                  f"top-family share={fb.most_common(1)[0][1]/len(big):.2f}  mixed(>=10 inst,<90% one family)={mixed}",
                  flush=True)
