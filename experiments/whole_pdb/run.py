"""Whole-PDB run (Stage C). `--sample N` runs the same pipeline on N random representatives
(the dry run) and extrapolates each step's cost to the full set.

  reps -> download -> store (parse + binding sites) -> Foldseek -> sharded subtraction
  -> decomposition at several resolutions -> catalytic/binding enrichment -> timings

    micromamba run -n fgsd python -m experiments.whole_pdb.run --sample 2000 --seed 1   # dry run
    micromamba run -n fgsd python -m experiments.whole_pdb.run --tag full
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from fgsd.align import Params
from fgsd.annotate import Sites, catalytic_mask, mcsa_index
from fgsd.decompose import decompose, simplify
from fgsd.enrich import enrichment
from fgsd.prefilter import prefilter
from fgsd.rcsb import download_cifs
from fgsd.shards import run_sharded
from fgsd.store import build_store
from fgsd.structure import ss_class

from ..paths import DATA, RESULTS
from . import reps as R

CIF_DIR = DATA / "cif_all"
STORE = DATA / "stage_c" / "store"


class Clock:
    def __init__(self):
        self.rows = []

    def step(self, name, t0, **extra):
        dt = time.time() - t0
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss /= 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2   # macOS reports bytes, Linux KB
        self.rows.append(dict(step=name, seconds=dt, peak_rss_gb=rss, **extra))
        print(f"[{name}] {dt:.0f}s, peak RSS {rss:.1f} GB {extra if extra else ''}", file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="random representatives for a dry run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--levels", default="[[250,15],[60,15],[20,8]]")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--shard", type=int, default=20000)
    a = ap.parse_args()
    tag = a.tag or (f"sample{a.sample}_s{a.seed}" if a.sample else "full")
    out = RESULTS / "stage_c" / tag
    out.mkdir(parents=True, exist_ok=True)
    clk = Clock()

    t = time.time()
    reps = R.build()
    keys = sorted(reps)
    n_full = len(keys)
    if a.sample:
        random.Random(a.seed).shuffle(keys)
        keys = sorted(keys[:a.sample])
    clk.step("representatives", t, n_full=n_full, n_used=len(keys))

    t = time.time()
    download_cifs([reps[k]["pdb"] for k in keys], CIF_DIR, workers=8)
    clk.step("download", t, n=len(keys))

    t = time.time()
    chains = build_store(reps, keys, STORE / tag, CIF_DIR, workers=a.workers)
    clk.step("store", t, n_chains=len(chains))
    names = {c.name for c in chains}

    t = time.time()
    pf = out / "pairs.json"
    if pf.exists():
        pairs = [tuple(p) for p in json.loads(pf.read_text())]
    else:
        hits = prefilter(chains, DATA / "stage_c" / "work" / tag)
        pairs = [(x, y) for x, y, _, _ in hits if x in names and y in names]
        pf.write_text(json.dumps(pairs))
    n = len(chains)
    clk.step("prefilter", t, pairs=len(pairs), possible=n * (n - 1) // 2,
             hits_per_chain=2 * len(pairs) / max(n, 1))

    t = time.time()
    matches = run_sharded(chains, pairs, out / "matches", Params(), shard=a.shard, workers=a.workers)
    clk.step("subtraction", t, matches=len(matches), pairs=len(pairs))

    t = time.time()
    idx = mcsa_index()
    sites = {}
    for c in chains:
        cat, _, _ = catalytic_mask(c, idx.get((c.meta["pdb"], c.meta.get("auth_chain")), []))
        bind = c.meta.get("binding")
        sites[c.name] = Sites(cat, bind if bind is not None else np.zeros(len(c), bool))
    clk.step("annotate", t, catalytic_chains=sum(s.catalytic.any() for s in sites.values()),
             catalytic_residues=int(sum(s.catalytic.sum() for s in sites.values())),
             binding_residues=int(sum(s.binding.sum() for s in sites.values())))

    by = {c.name: c for c in chains}
    sf = {c.name: (c.meta.get("cath") or ["none"])[0] for c in chains}
    summary = {"tag": tag, "n_full": n_full, "n_chains": n, "n_pairs": len(pairs),
               "n_matches": len(matches), "levels": []}
    for lam, ml in json.loads(a.levels):
        t = time.time()
        df = out / f"decomposition_lam{lam:g}_min{ml}.pkl"
        if df.exists():
            d = pickle.loads(df.read_bytes())
        else:
            d = simplify(decompose(chains, matches, lam=lam, min_len=ml, workers=a.workers))
            df.write_bytes(pickle.dumps(d))
        sh = d.shared()
        generic, labels = set(), {}
        for g, mem in d.generators.items():
            ss = Counter(ss_class(by[d.segments[i].chain], d.segments[i].start, d.segments[i].end) for i in mem)
            top, k = ss.most_common(1)[0]
            if top in ("helix", "strand") and k / len(mem) > 0.5:
                generic.add(g)
            fams = Counter(sf[d.segments[i].chain] for i in mem)
            labels[g] = ("GENERIC-" + top + " " if g in generic else "") + \
                ", ".join(f"{f}({c})" for f, c in fams.most_common(2))
        pur = []
        for g, mem in sh.items():
            fams = Counter(sf[d.segments[i].chain] for i in mem if sf[d.segments[i].chain] != "none")
            if sum(fams.values()) >= 10:
                pur.append(fams.most_common(1)[0][1] / sum(fams.values()))
        lv = {"lam": lam, "min_len": ml, "segments": len(d.segments), "generators": len(d.generators),
              "shared": len(sh), "generic_shared": len(generic & set(sh)),
              "median_cath_purity": float(np.median(pur)) if pur else None,
              "n_purity_tested": len(pur)}
        for kind in ("catalytic", "binding"):
            rows = enrichment(chains, d, sites, kind=kind, min_instances=5, labels=labels)
            spec = [r for r in rows if r.q_window < 0.05 and r.generator not in generic]
            # independent filtering: only generators with >= 3 instances in annotated chains
            rows_f = enrichment(chains, d, sites, kind=kind, min_instances=5, labels=labels,
                                min_annotated_chains=3)
            spec_f = [r for r in rows_f if r.q_window < 0.05 and r.generator not in generic]
            lv[kind] = {"tested": len(rows), "significant_specific": len(spec),
                        "tested_filtered": len(rows_f), "significant_specific_filtered": len(spec_f),
                        "top": [r.__dict__ for r in spec[:25]],
                        "top_filtered": [r.__dict__ for r in spec_f[:40]]}
        summary["levels"].append(lv)
        clk.step(f"decompose+enrich λ={lam}/{ml}", t, shared=len(sh),
                 binding_sig=lv["binding"]["significant_specific"],
                 catalytic_sig=lv["catalytic"]["significant_specific"],
                 catalytic_sig_filtered=lv["catalytic"]["significant_specific_filtered"],
                 binding_sig_filtered=lv["binding"]["significant_specific_filtered"])

    summary["timings"] = clk.rows
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"wrote {out / 'summary.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
