"""Stage B sensitivity to the untested thresholds, at a fixed motif-scale resolution (λ=60).

For each setting: shared generators, family purity of generators with >=10 instances,
and how many non-generic generators are enriched for ligand-binding residues (exact p, BH q<0.05).
"""
import json, pickle, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.stage_b.run import load_set, annotate_all
from fgsd.align import Params, all_pairs
from fgsd.decompose import decompose, simplify
from fgsd.enrich import enrichment
from fgsd.structure import ss_class

OUT = Path("results/stage_b/sweep"); OUT.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    chains, _ = load_set()
    by = {c.name: c for c in chains}
    fam = {c.name: c.meta["families"][0] for c in chains}
    pairs = [tuple(p) for p in json.load(open("results/stage_b/pairs_full.json"))]
    sites_f = OUT / "sites.pkl"
    if sites_f.exists():
        sites = pickle.loads(sites_f.read_bytes())
    else:
        sites = annotate_all(chains); sites_f.write_bytes(pickle.dumps(sites))

    settings = [(2.0, 25, 0.5), (2.0, 25, 0.7), (1.5, 25, 0.5), (2.5, 25, 0.5), (2.0, 15, 0.5), (2.0, 40, 0.5)]
    rows = []
    for ca, mm, cov in settings:
        mf = OUT / f"matches_ca{ca}_mm{mm}.pkl"
        if ca == 2.0 and mm == 25:
            ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))
        elif mf.exists():
            ms = pickle.loads(mf.read_bytes())
        else:
            t = time.time()
            ms = all_pairs(chains, Params(ca_cut=ca, min_match=mm), pairs=pairs)
            mf.write_bytes(pickle.dumps(ms)); print(f"  subtraction ca={ca} mm={mm}: {time.time()-t:.0f}s", flush=True)
        d = simplify(decompose(chains, ms, lam=60, min_len=15, cover=cov))
        sh = d.shared()
        pur = []
        generic = set()
        for g, mem in d.generators.items():
            ss = Counter(ss_class(by[d.segments[i].chain], d.segments[i].start, d.segments[i].end) for i in mem)
            t_, n_ = ss.most_common(1)[0]
            if t_ in ("helix", "strand") and n_ / len(mem) > 0.5:
                generic.add(g)
            if g in sh and len(mem) >= 10:
                f = Counter(fam[d.segments[i].chain] for i in mem)
                pur.append(f.most_common(1)[0][1] / len(mem))
        res = {}
        for kind in ("binding", "catalytic"):
            er = enrichment(chains, d, sites, kind=kind, min_instances=5)
            sig = [r for r in er if r.q_window < 0.05 and r.generator not in generic]
            res[kind] = (len(er), len(sig), sorted(Counter(Counter(fam[d.segments[i].chain] for i in d.generators[r.generator]).most_common(1)[0][0] for r in sig).items()))
        row = dict(ca=ca, min_match=mm, cover=cov, matches=len(ms), shared=len(sh),
                   min_purity=float(min(pur)) if pur else None, median_purity=float(np.median(pur)) if pur else None,
                   binding_tested=res["binding"][0], binding_sig=res["binding"][1], binding_by_family=res["binding"][2],
                   catalytic_tested=res["catalytic"][0], catalytic_sig=res["catalytic"][1], catalytic_by_family=res["catalytic"][2])
        rows.append(row)
        print(f"CA={ca} minM={mm} cover={cov}: matches={len(ms)} shared={len(sh)} purity min/median="
              f"{row['min_purity']:.2f}/{row['median_purity']:.2f} binding sig {row['binding_sig']}/{row['binding_tested']} "
              f"catalytic sig {row['catalytic_sig']}/{row['catalytic_tested']}", flush=True)
        json.dump(rows, open(OUT / "sweep.json", "w"), indent=1)
