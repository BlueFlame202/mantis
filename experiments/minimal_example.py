"""A complete experiment in ~40 lines, using only the core library (fgsd).

Six chains: Src (SH3·SH2·kinase), Grb2 (SH3·SH2·SH3), an isolated SH3 and SH2, PKA (kinase
only) and T4 lysozyme (unrelated). Expect SH3 and SH2 to come out as shared generators,
each chain's word to follow its domain order, and lysozyme to share nothing.

    micromamba run -n fgsd python -m experiments.minimal_example
"""
from fgsd.align import Params, all_pairs
from fgsd.annotate import Sites, binding_mask
from fgsd.decompose import decompose, simplify
from fgsd.enrich import enrichment
from fgsd.rcsb import fetch_cif
from fgsd.structure import load_chain

CHAINS = {"2SRC.A": "Src", "1GRI.A": "Grb2", "1SHF.A": "Fyn SH3",
          "1SHA.A": "Src SH2", "1ATP.E": "PKA", "2LZM.A": "lysozyme"}


def main():
    # 1. data: one Chain per entry, selected by author chain id (as on the PDB website)
    chains = []
    for key in CHAINS:
        pdb, auth = key.split(".")
        chains.append(load_chain(fetch_cif(pdb), None, name=key, auth_chain=auth))

    # 2. iterated subtraction on every pair -> rigid matches (one per shared rigid part)
    matches = all_pairs(chains, Params(), workers=4)
    print(f"{len(matches)} rigid matches between {len(chains)} chains")

    # 3. cut chains at resolution lambda, group segments into generators, simplify.
    #    lambda is a penalty in "disagreeing signature bits", and a chain has one signature
    #    column per match it takes part in, so a sensible lambda grows with the number of
    #    partners: ~20 suits 6 chains; the 26-chain pilot uses 250.
    dec = simplify(decompose(chains, matches, lam=20, min_len=15, workers=4))
    shared = dec.shared()
    print(f"{len(dec.generators)} generators, {len(shared)} shared")
    for c in chains:
        word = " · ".join(f"g{g}" + ("" if g in shared else "*") for g in dec.words[c.name])
        print(f"  {CHAINS[c.name]:9s} {word}")
    print("  (* = private: occurs in this chain only)")

    # 4. a functional test: are ligand-contact residues enriched in any shared generator?
    sites = {}
    for c in chains:
        mask, _ = binding_mask(c)
        sites[c.name] = Sites(catalytic=mask * False, binding=mask)
    for r in enrichment(chains, dec, sites, kind="binding", min_instances=2, min_chains=2):
        print(f"  g{r.generator}: {r.n_annotated}/{r.total_res} ligand-contact residues, "
              f"{r.enrichment:.1f}x, p = {r.p_window:.2g}")


# Required: fgsd's process pools start workers that re-import this file. Without the guard,
# each worker would re-run the experiment and the pool would crash.
if __name__ == "__main__":
    main()
