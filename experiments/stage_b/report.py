"""Summarise a Stage B report: enrichment by resolution and by family."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..paths import RESULTS

SHORT = {"3.20.20.70": "TIM", "3.40.50.720": "Rossmann", "3.40.50.300": "Ploop",
         "2.40.10.10": "Trypsin", "2.60.40.10": "Ig"}


def family_of(label: str) -> str:
    """Dominant CATH family in a generator's label, e.g. '3.40.50.300(14), ...'."""
    if not label:
        return "?"
    label = re.sub(r"^GENERIC-\w+\s+", "", label)      # v2 labels flag generic helix/strand generators
    first = label.split(",")[0].split("(")[0].strip()
    return SHORT.get(first, first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--q", type=float, default=0.05)
    a = ap.parse_args()
    rep = json.loads((RESULTS / "stage_b" / f"report_{a.tag}.json").read_text())

    print(f"chains={rep['n_chains']}  candidate pairs={rep['n_pairs']}  "
          f"rigid matches={rep['n_matches']}  MDL λ={rep['lam_mdl']:g}\n")
    print("Families in the set:")
    for f in rep["families"]:
        print(f"  {f['short']:9s} {f['cath']:12s} role={f['role']:9s} "
              f"reps={f['representatives']:5d} mcsa={f['mcsa_entities']:4d} chains={f['new_chains']:5d}")

    for lv in rep["levels"]:
        print(f"\n=== λ={lv['lam']:g} min_len={lv['min_len']}: {lv['n_generators']} generators "
              f"({lv['n_shared']} shared), median shared instance "
              f"{lv['median_instance_len']:.0f} residues")
        for kind in ("catalytic", "binding"):
            if kind not in lv:
                continue
            d = lv[kind]
            rows = d["rows"]
            sig = [r for r in rows if r["q_window"] < a.q]
            conc = d["concentration"]
            print(f"  {kind:10s} annotated={conc['total_annotated']:6d}  testable={d['tested']:4d}  "
                  f"q<{a.q}: {len(sig):3d}")
            if sig:
                byfam = Counter(family_of(r["label"]) for r in sig)
                print(f"    significant by family: {dict(byfam)}")
                cap = sum(r["captured"] for r in sig)
                res = sum(r["total_res"] for r in sig)
                print(f"    they hold {cap*100:.1f}% of annotated residues "
                      f"in {res} residues of structure")
                print(f"    {'gen':>7s} {'inst':>5s} {'len':>4s} {'ann':>5s} {'enr':>6s} "
                      f"{'q':>8s} {'cap%':>6s}  family")
                for r in sig[:20]:
                    print(f"    {r['generator']:7d} {r['n_instances']:5d} {r['mean_len']:4.0f} "
                          f"{r['n_annotated']:5d} {r['enrichment']:6.2f} {r['q_window']:8.4f} "
                          f"{r['captured']*100:6.1f}  {family_of(r['label'])}")
            if conc["curve"]:
                for pt in conc["curve"]:
                    if pt["frac_annotated"] >= 0.5:
                        print(f"    50% of annotated residues are held by {pt['generators']} "
                              f"generators covering {pt['frac_residues']*100:.1f}% of residues")
                        break


if __name__ == "__main__":
    main()
