"""Stage B: does the decomposition put catalytic and ligand-binding residues in particular
generators? Runs on a non-redundant set from several CATH superfamilies.

  load chains -> Foldseek prefilter -> iterated subtraction -> decompose (λ by MDL)
  -> annotate (M-CSA catalytic, computed ligand sites) -> enrichment vs two null models

    micromamba run -n fgsd python -m experiments.stage_b.run --tag mine
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from fgsd.align import Params, all_pairs
from fgsd.annotate import Sites, annotate, mcsa_index
from fgsd.decompose import decompose, simplify
from fgsd.enrich import concentration, enrichment
from fgsd.mdl import select_lambda
from fgsd.prefilter import prefilter
from fgsd.structure import load_chain, ss_class, write_pdb

from ..paths import DATA, RESULTS
from .dataset import CIF_DIR, SET_FILE

OUT = RESULTS / "stage_b"
WORK = DATA / "work_stage_b"


def load_set(limit: int | None = None, min_len: int = 80) -> tuple[list, dict]:
    spec = json.loads(SET_FILE.read_text())
    chains, skipped = [], Counter()
    keys = sorted(spec["chains"])
    for k in keys:
        rec = spec["chains"][k]
        path = CIF_DIR / f"{rec['pdb']}.cif.gz"
        if not path.exists():
            skipped["no_file"] += 1
            continue
        try:
            c = load_chain(path, rec["asym"], name=k, auth_chain=rec["auth_asym"])
        except Exception:
            skipped["parse_error"] += 1
            continue
        if len(c) < min_len:
            skipped["too_short"] += 1
            continue
        c.meta.update(pdb=rec["pdb"], families=rec["families"], is_mcsa=rec.get("is_mcsa", False),
                      description=rec.get("description"))
        chains.append(c)
        if limit and len(chains) >= limit:
            break
    print(f"loaded {len(chains)} chains; skipped {dict(skipped)}", file=sys.stderr)
    return chains, spec


def annotate_all(chains: list) -> dict[str, Sites]:
    idx = mcsa_index()
    sites, stats = {}, Counter()
    for i, c in enumerate(chains):
        pdb = c.meta["pdb"]
        auth = c.meta.get("auth_chain")
        recs = idx.get((pdb, auth), [])
        try:
            s = annotate(c, recs)
        except Exception:
            stats["error"] += 1
            continue
        sites[c.name] = s
        stats["catalytic_chains"] += int(s.catalytic.any())
        stats["catalytic_residues"] += int(s.catalytic.sum())
        stats["binding_chains"] += int(s.binding.any())
        stats["binding_residues"] += int(s.binding.sum())
        stats["mcsa_unmatched"] += s.n_catalytic_unmatched
        stats["mcsa_mismatched"] += s.n_catalytic_mismatched
        if (i + 1) % 100 == 0 or i + 1 == len(chains):
            print(f"\r  annotate {i+1}/{len(chains)}", end="", file=sys.stderr)
    print(f"\n  {dict(stats)}", file=sys.stderr)
    return sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="use only the first N chains (dry run)")
    ap.add_argument("--lam", default="auto")
    ap.add_argument("--min-len", type=int, default=15)
    ap.add_argument("--cover", type=float, default=0.5)
    ap.add_argument("--min-match", type=int, default=25)
    ap.add_argument("--min-tm", type=float, default=0.3)
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--min-instances", type=int, default=5)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--levels", default="[[60,15],[20,8],[8,6]]",
                    help="JSON list of [lambda, min_len] resolutions for the functional test")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    chains, spec = load_set(args.limit)
    names = {c.name for c in chains}

    # 1. prefilter
    pf_cache = OUT / f"pairs_{args.tag}.json"
    if pf_cache.exists() and not args.recompute:
        pairs = [tuple(p) for p in json.loads(pf_cache.read_text())]
    else:
        t0 = time.time()
        hits = prefilter(chains, WORK / args.tag, min_tm=args.min_tm)
        pairs = [(a, b) for a, b, _, _ in hits if a in names and b in names]
        pf_cache.write_text(json.dumps(pairs))
        print(f"  prefilter {time.time()-t0:.0f}s", file=sys.stderr)
    print(f"{len(pairs)} candidate pairs", file=sys.stderr)

    # 2. iterated subtraction
    m_cache = OUT / f"matches_{args.tag}.pkl"
    if m_cache.exists() and not args.recompute:
        matches = pickle.loads(m_cache.read_bytes())
    else:
        t0 = time.time()
        matches = all_pairs(chains, Params(min_match=args.min_match), workers=args.workers,
                            pairs=pairs, progress=max(len(pairs) // 200, 1))
        m_cache.write_bytes(pickle.dumps(matches))
        print(f"  subtraction {time.time()-t0:.0f}s for {len(matches)} matches", file=sys.stderr)
    print(f"{len(matches)} rigid matches", file=sys.stderr)

    # 3. MDL curve (compression-optimal resolution, for reference)
    kw = dict(cover=args.cover)
    mdl_rows = None
    if args.lam == "auto":
        lam_mdl, mdl_rows = select_lambda(chains, matches, min_len=args.min_len, **kw)
        for r in mdl_rows:
            print(f"  λ={r.lam:<5g} DL={r.total/1000:9.1f}k generators={r.n_generators:<5d} "
                  f"segments={r.n_segments}{'   <- MDL' if r.lam == lam_mdl else ''}", file=sys.stderr)
    else:
        lam_mdl = float(args.lam)

    # 4. annotate
    sites = annotate_all(chains)
    fam_of = {c.name: c.meta["families"] for c in chains}

    report = {"lam_mdl": lam_mdl, "n_chains": len(chains), "n_pairs": len(pairs),
              "n_matches": len(matches), "families": spec["families"], "levels": []}
    if mdl_rows:
        report["mdl"] = [r.__dict__ for r in mdl_rows]

    # 5. functional test across the resolution hierarchy.
    # MDL picks the resolution that compresses best (domain-sized parts); the functional
    # claim is about small rigid motifs, so the test sweeps λ and min_len instead of
    # assuming the compression optimum is the biologically interesting level.
    levels = [(lam_mdl, args.min_len)] + [tuple(x) for x in json.loads(args.levels)]
    by = {c.name: c for c in chains}
    for lam, min_len in levels:
        dec = simplify(decompose(chains, matches, lam=lam, min_len=min_len, **kw))
        shared = dec.shared()
        labels, generic = {}, set()
        for g, mem in dec.generators.items():
            fams = Counter(f for i in mem for f in fam_of.get(dec.segments[i].chain, []))
            ss = Counter(ss_class(by[dec.segments[i].chain], dec.segments[i].start, dec.segments[i].end)
                         for i in mem)
            top_ss, n_ss = ss.most_common(1)[0]
            # generic: mostly a bare helix or strand, i.e. secondary structure rather than a part
            is_generic = top_ss in ("helix", "strand") and n_ss / len(mem) > 0.5
            if is_generic:
                generic.add(g)
            labels[g] = (("GENERIC-" + top_ss + " " if is_generic else "") +
                         ", ".join(f"{f}({n})" for f, n in fams.most_common(2)))
        inst_len = [dec.segments[i].size for g in shared for i in shared[g]]
        level = {"lam": lam, "min_len": min_len, "n_segments": len(dec.segments),
                 "n_generators": len(dec.generators), "n_shared": len(shared),
                 "median_instance_len": float(np.median(inst_len)) if inst_len else 0.0}
        print(f"\n### λ={lam:g} min_len={min_len}: {len(dec.generators)} generators "
              f"({len(shared)} shared), median shared instance {level['median_instance_len']:.0f} res")
        for kind in ("catalytic", "binding"):
            rows = enrichment(chains, dec, sites, kind=kind, n_null=args.n_null,
                              min_instances=args.min_instances, labels=labels)
            conc = concentration(chains, dec, sites, kind=kind)
            sig = [r for r in rows if r.q_window < 0.05]
            sig_specific = [r for r in sig if r.generator not in generic]
            level[kind] = {"tested": len(rows), "significant_q05": len(sig),
                           "significant_q05_specific": len(sig_specific),
                           "generic_generators": sorted(generic & {r.generator for r in rows}),
                           "concentration": conc, "rows": [r.__dict__ for r in rows[:60]]}
            print(f"  {kind}: {conc['total_annotated']} annotated residues, {len(rows)} generators "
                  f"testable, {len(sig)} with q<0.05 ({len(sig_specific)} not generic SSE)")
            if rows:
                print(f"  {'gen':>6s} {'inst':>5s} {'len':>4s} {'ann':>5s} {'dens':>7s} {'null':>7s} "
                      f"{'enr':>6s} {'q':>8s} {'free':>5s}  families")
                for r in rows[:12]:
                    print(f"  {r.generator:6d} {r.n_instances:5d} {r.mean_len:4.0f} {r.n_annotated:5d} "
                          f"{r.density:7.4f} {r.null_density:7.4f} {r.enrichment:6.2f} "
                          f"{r.q_window:8.4f} {r.freedom:5.2f}  {r.label[:40]}")
            if kind == "catalytic" and sig:
                frag = OUT / f"generators_{args.tag}_lam{lam:g}"
                frag.mkdir(exist_ok=True)
                for f in frag.glob("*.pdb"):
                    f.unlink()
                for r in sig[:20]:
                    s = max((dec.segments[i] for i in dec.generators[r.generator]),
                            key=lambda s: s.size)
                    c = by[s.chain]
                    write_pdb(c.subset(np.arange(s.start, s.end)),
                              frag / f"g{r.generator:04d}_q{r.q_window:.3f}_{s.chain}_{s.start}-{s.end}.pdb",
                              residue_numbers=c.seq_ids[s.start:s.end])
        report["levels"].append(level)

    (OUT / f"report_{args.tag}.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"\nwrote {OUT}/report_{args.tag}.json", file=sys.stderr)


if __name__ == "__main__":
    main()
