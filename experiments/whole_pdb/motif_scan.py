"""Do known catalytic motifs appear as generators in the whole-PDB decomposition?

For each saved decomposition, find generators in which most instances carry a known
sequence motif, and report their size, CATH mix and enrichment (if tested).
"""
import json, pickle, re, sys
from collections import Counter
from pathlib import Path
import gemmi

OUT = Path("results/stage_c/full")
MOTIFS = {
    "Walker A (P-loop)":        r"G....GK[ST]",
    "GDSGGP (Ser protease)":    r"GDSG[GA]P",
    "nucleophile elbow (a/b hydrolase)": r"G.S.G",
    "SDR YxxxK":                r"Y...K",
    "Rossmann GxGxxG":          r"G.G..G",
}


if __name__ == "__main__":
    chains = {}
    for f in sorted(Path("data/stage_c/store/full").glob("shard_*.pkl")):
        for c in pickle.loads(f.read_bytes()):
            chains[c.name] = c
    one = lambda r: (gemmi.find_tabulated_residue(r).one_letter_code.upper()
                     if gemmi.find_tabulated_residue(r) else "X")
    seq = {k: "".join(one(r) for r in c.resnames) for k, c in chains.items()}
    summ = json.load(open(OUT / "summary.json"))
    for df in sorted(OUT.glob("decomposition_*.pkl")):
        d = pickle.loads(df.read_bytes())
        lam = df.stem.split("_lam")[1]
        lv = next((l for l in summ["levels"] if f"{l['lam']:g}_min{l['min_len']}" == lam), None)
        tested = {}
        if lv:
            for kind in ("catalytic", "binding"):
                for r in lv[kind].get("top_filtered", []) + lv[kind].get("top", []):
                    tested.setdefault((kind, r["generator"]), r)
        print(f"=== {df.name}")
        for name, rx in MOTIFS.items():
            pat = re.compile(rx)
            hits = []
            for g, mem in d.generators.items():
                if len(mem) < 10:
                    continue
                k = sum(bool(pat.search(seq[d.segments[i].chain][d.segments[i].start:d.segments[i].end]))
                        for i in mem)
                if k / len(mem) >= 0.6:
                    fam = Counter((chains[d.segments[i].chain].meta.get("cath") or ["none"])[0] for i in mem)
                    hits.append((len(mem), g, k / len(mem), fam.most_common(3)))
            hits.sort(reverse=True)
            print(f"  {name}: {len(hits)} generators with >=60% of >=10 instances carrying the motif")
            for n, g, f, fam in hits[:4]:
                notes = ", ".join(f"{kind} {r['enrichment']:.1f}x q={r['q_window']:.1g}"
                                  for kind in ("catalytic", "binding") if (r := tested.get((kind, g))))
                print(f"     g{g}: {n} instances, {f:.0%} carry motif, CATH {fam}  {notes}")
