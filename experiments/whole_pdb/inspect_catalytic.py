"""Catalytic residues, sequences and proteins in chosen Stage C generators."""
import pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np, gemmi
from fgsd.annotate import catalytic_mask, mcsa_index


if __name__ == "__main__":

    df, gens = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    chains = {}
    for f in sorted(Path("data/stage_c/store/full").glob("shard_*.pkl")):
        for c in pickle.loads(f.read_bytes()):
            chains[c.name] = c
    d = pickle.loads(Path(df).read_bytes())
    idx = mcsa_index()
    one = lambda r: (gemmi.find_tabulated_residue(r).one_letter_code.upper() if gemmi.find_tabulated_residue(r) else "X")
    for g in gens:
        mem = d.generators[g]; cat = Counter(); seqs = Counter(); prot = Counter()
        for i in mem:
            s = d.segments[i]; c = chains[s.chain]
            seqs["".join(one(r) for r in c.resnames[s.start:s.end])] += 1
            prot[(c.meta.get("description") or "")[:32]] += 1
            m, _, _ = catalytic_mask(c, idx.get((c.meta["pdb"], c.meta.get("auth_chain")), []))
            for k in np.nonzero(m[s.start:s.end])[0]:
                cat[(c.resnames[s.start + k], "pos", int(k))] += 1
        print(f"g{g}: {len(mem)} instances")
        print("   catalytic residues (name, position in segment):", cat.most_common(6))
        print("   sequences:", [x for x, _ in seqs.most_common(6)])
        print("   proteins:", prot.most_common(5))
