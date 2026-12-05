"""Which catalytic residues sit in the significant generators, and what sequence motif is it?"""
import json, pickle, sys
from collections import Counter
import numpy as np
import gemmi
from experiments.stage_b.run import load_set, annotate_all
from fgsd.decompose import decompose, simplify


if __name__ == "__main__":

    lam, ml = float(sys.argv[1]), int(sys.argv[2])
    gens = [int(x) for x in sys.argv[3].split(",")]
    chains, _ = load_set()
    by = {c.name: c for c in chains}
    ms = pickle.load(open("results/stage_b/matches_full.pkl", "rb"))
    sites = pickle.load(open("results/stage_b/sweep/sites.pkl", "rb")) if __import__("os").path.exists("results/stage_b/sweep/sites.pkl") else annotate_all(chains)
    d = simplify(decompose(chains, ms, lam=lam, min_len=ml))
    one = lambda r: gemmi.find_tabulated_residue(r).one_letter_code.upper() if gemmi.find_tabulated_residue(r) else "X"
    for g in gens:
        mem = d.generators[g]
        cat, seqs = Counter(), Counter()
        descs = Counter()
        for i in mem:
            s = d.segments[i]; c = by[s.chain]
            seqs["".join(one(r) for r in c.resnames[s.start:s.end])] += 1
            descs[(c.meta.get("description") or "")[:30]] += 1
            if s.chain in sites:
                for k in np.nonzero(sites[s.chain].catalytic[s.start:s.end])[0]:
                    cat[(c.resnames[s.start + k], int(c.auth_ids[s.start + k]))] += 1
        print(f"g{g}: {len(mem)} instances")
        print("   catalytic residues (name, author number) x count:", cat.most_common(8))
        print("   commonest sequences:", seqs.most_common(4))
        print("   proteins:", descs.most_common(5))
