"""Is backbone geometry more variable at domain boundaries than elsewhere?

For each protein in the panel, collect many crystal structures of the same protein, map them to
UniProt numbering, and measure per-position variability across structures:

    tau_sd       SD of the N-CA-C bond angle τ (the literal "bond angle"; restrained in refinement)
    phipsi_cv    circular variance of φ and ψ, averaged (backbone flexibility)
    ca_dih_cv    circular variance of the CA pseudo-dihedral (coarse, robust flexibility)
    ca_ang_sd    SD of the CA pseudo-angle

Boundaries come from sources that never see this protein's conformational ensemble:
CATH domains, and the fgsd whole-PDB decomposition (cuts learned from *other* proteins).
A boundary zone is ±3 residues around each cut. The statistic is mean variability inside zones
minus outside, over all residues and over loop residues only (boundaries are mostly loops, and
loops are more variable anyway, so only the loop-matched comparison says something about
boundaries themselves). The null is exact: every cyclic shift of the zone pattern.

    micromamba run -n fgsd python -m experiments.hinges.run
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from fgsd.rcsb import download_cifs, entity_chains, fetch_annotations, uniprot_entities, uniprot_sequence
from fgsd.store import load_store
from fgsd.structure import backbone_geometry, load_chain, map_to_reference, sequence

from ..paths import DATA, RESULTS

PANEL = {
    "P69441": "Adenylate kinase (E. coli)",
    "P00720": "T4 lysozyme",
    "P0AEX9": "Maltose-binding protein",
    "P0DP23": "Calmodulin (human)",
    "P24941": "CDK2 (human)",
    "P00519": "Abl (human)",
    "P12931": "Src (human)",
}
MAX_STRUCTURES = 150
MAX_RES = 2.8
MIN_IDENTITY = 0.9          # chain must be this protein (mutants allowed), not a homolog
ZONE = 3                    # residues either side of a cut
METRICS = ("tau_sd", "phipsi_cv", "ca_dih_cv", "ca_ang_sd")
CIF_DIR = DATA / "cif_hinges"
OUT = RESULTS / "hinges"


# --------------------------------------------------------------------------- collection

def collect(acc: str, seed: int = 0) -> dict:
    """Structures of one protein, mapped to UniProt positions, with per-structure geometry."""
    cache = OUT / "cache" / f"{acc}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    ref_seq = uniprot_sequence(acc)
    ents = sorted(uniprot_entities(acc, MAX_RES))
    random.Random(seed).shuffle(ents)
    meta = entity_chains(ents[: MAX_STRUCTURES * 2])          # extra, some will fail the filters
    download_cifs([e.split("_")[0] for e in meta], CIF_DIR)
    structures = []
    for eid, m in meta.items():
        if len(structures) >= MAX_STRUCTURES:
            break
        pdb = eid.split("_")[0].upper()
        try:
            c = load_chain(CIF_DIR / f"{pdb}.cif.gz", m["asym"], name=f"{pdb}.{m['auth_asym']}",
                           auth_chain=m["auth_asym"])
        except Exception:
            continue
        pos, ident = map_to_reference(c, ref_seq)
        if ident < MIN_IDENTITY or (pos >= 0).sum() < 30:
            continue
        g = backbone_geometry(c)
        structures.append({"name": c.name, "pdb": pdb, "label_asym": m["asym"], "pos": pos,
                           "geom": g, "ca": c.ca, "seq_ids": c.seq_ids})
    data = {"acc": acc, "ref_seq": ref_seq, "structures": structures}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(data))
    return data


def _circvar(deg: np.ndarray) -> float:
    a = np.radians(deg)
    return float(1 - np.hypot(np.cos(a).mean(), np.sin(a).mean()))


def variability(data: dict, min_obs_frac: float = 0.3, min_obs: int = 10) -> dict:
    """Per UniProt position: each metric across structures, NaN where too few observations."""
    L = len(data["ref_seq"])
    vals = {k: defaultdict(list) for k in ("tau", "phi", "psi", "ca_dihedral", "ca_angle")}
    for s in data["structures"]:
        for k in vals:
            for i, p in enumerate(s["pos"]):
                if p >= 0 and not np.isnan(s["geom"][k][i]):
                    vals[k][p].append(s["geom"][k][i])
    need = max(min_obs, int(min_obs_frac * len(data["structures"])))
    out = {m: np.full(L, np.nan) for m in METRICS}
    out["n_obs"] = np.zeros(L, int)
    for p in range(L):
        n = min(len(vals["phi"][p]), len(vals["psi"][p]))
        out["n_obs"][p] = n
        if n >= need:
            out["phipsi_cv"][p] = 0.5 * (_circvar(np.array(vals["phi"][p])) + _circvar(np.array(vals["psi"][p])))
        if len(vals["tau"][p]) >= need:
            out["tau_sd"][p] = float(np.std(vals["tau"][p]))
        if len(vals["ca_dihedral"][p]) >= need:
            out["ca_dih_cv"][p] = _circvar(np.array(vals["ca_dihedral"][p]))
        if len(vals["ca_angle"][p]) >= need:
            out["ca_ang_sd"][p] = float(np.std(vals["ca_angle"][p]))
    return out


def reference(data: dict, top: int = 30) -> tuple[dict, list]:
    """Reference structure for secondary structure and CATH: the best-covering structure among
    those that have CATH domains (newest entries often aren't classified yet). Returns the
    structure and its CATH features (empty if none of the top candidates is classified)."""
    ranked = sorted(data["structures"], key=lambda s: -int((s["pos"] >= 0).sum()))[:top]
    ids = [f"{s['pdb']}.{s['label_asym']}" for s in ranked]
    ann = fetch_annotations(ids)
    for s, iid in zip(ranked, ids):
        cath = ann.get(iid, {}).get("CATH", [])
        if cath:
            return s, cath
    return ranked[0], []


def secondary_structure(data: dict, ref: dict) -> np.ndarray:
    """Per UniProt position: 'H', 'E' or 'L' from the reference's CA pseudo-geometry
    (helix: pseudo-dihedral 30–80° and pseudo-angle 80–100°; strand: |dihedral| ≥ 150° or
    ≤ −120° and pseudo-angle ≥ 105°)."""
    L = len(data["ref_seq"])
    ss = np.array(["L"] * L)
    d, a = ref["geom"]["ca_dihedral"], ref["geom"]["ca_angle"]
    for i, p in enumerate(ref["pos"]):
        if p < 0 or np.isnan(d[i]) or np.isnan(a[i]):
            continue
        if 30 <= d[i] <= 80 and 80 <= a[i] <= 100:
            ss[p] = "H"
        elif (abs(d[i]) >= 150 or d[i] <= -120) and a[i] >= 105:
            ss[p] = "E"
    return ss


# --------------------------------------------------------------------------- boundaries

def _interior(pos: np.ndarray, i: int, max_gap: int = 3) -> bool:
    """A cut before residue i counts only if residues i-1 and i both map to the reference and
    are (nearly) adjacent there: cuts at construct ends, tags or fusion junctions would put
    boundary zones on chain termini, which are always variable, and bias the test."""
    return i >= 1 and pos[i] >= 0 and pos[i - 1] >= 0 and 0 < pos[i] - pos[i - 1] <= max_gap


def cath_cuts(data: dict, ref: dict, ann: list) -> list[int]:
    """UniProt positions where the CATH domain assignment changes along the reference chain."""
    if not ann:
        return []
    names = sorted({(n, b, e) for n, b, e in ann}, key=lambda x: x[1])
    lab = {}
    for k, (n, b, e) in enumerate(names):
        for s in range(b, e + 1):
            lab[s] = k
    cuts, prev = [], None
    for i, s in enumerate(ref["seq_ids"]):
        if int(s) in lab and ref["pos"][i] >= 0:
            if prev is not None and lab[int(s)] != prev and _interior(ref["pos"], i):
                cuts.append(int(ref["pos"][i]))
            prev = lab[int(s)]
    return sorted(set(cuts))


def fgsd_cuts(acc: str, data: dict, store: dict, decs: dict) -> tuple[dict, str | None, float]:
    """Cut positions (UniProt numbering) from the whole-PDB decomposition, at each level, for the
    representative chain of this protein's cluster (or the best-matching representative)."""
    # k-mer prefilter over all representatives, then align the top candidates. Prefer the protein
    # itself (identity >= 0.9); fall back to a close homolog (>= 0.4) only if it isn't present.
    ref = data["ref_seq"]
    kmers = {ref[i:i + 3] for i in range(len(ref) - 2)}
    scored = []
    for k, c in store.items():
        q = sequence(c)
        shared = sum(q[i:i + 3] in kmers for i in range(len(q) - 2))
        if shared >= 20:
            scored.append((shared, k))
    best, best_key = None, (0, 0.0)
    for _, k in sorted(scored, reverse=True)[:40]:
        pos, ident = map_to_reference(store[k], ref)
        n = int((pos >= 0).sum())
        if n < 60 or ident < 0.4:
            continue
        key = (ident >= 0.9, n if ident >= 0.9 else ident)
        if key > best_key:
            best, best_key, best_id = k, key, ident
    if best is None:
        return {}, None, 0.0
    pos, _ = map_to_reference(store[best], data["ref_seq"])
    out = {}
    for level, dec in decs.items():
        segs = sorted((s for s in dec.segments if s.chain == best), key=lambda s: s.start)
        cuts = []
        out[level] = sorted({int(pos[s.start]) for s in segs[1:] if _interior(pos, s.start)})
    return out, best, best_id


# --------------------------------------------------------------------------- statistics

def zone_mask(L: int, cuts: list[int], w: int = ZONE) -> np.ndarray:
    m = np.zeros(L, bool)
    for c in cuts:
        m[max(0, c - w): min(L, c + w)] = True       # cut sits between c-1 and c
    return m


def shift_test(metric: np.ndarray, zone: np.ndarray, stratum: np.ndarray) -> dict:
    """Mean(metric in zone) − mean(metric outside), over `stratum` positions with data; null from
    every cyclic shift of the zone pattern over positions with data (exact)."""
    valid = ~np.isnan(metric)
    idx = np.nonzero(valid)[0]
    if len(idx) < 20:
        return {}
    z = zone[idx]
    st = stratum[idx]
    v = metric[idx]

    def diff(zm):
        a, b = v[zm & st], v[~zm & st]
        return (a.mean() - b.mean()) if len(a) >= 3 and len(b) >= 3 else np.nan
    obs = diff(z)
    if np.isnan(obs):
        return {}
    null = np.array([diff(np.roll(z, k)) for k in range(1, len(idx))])
    null = null[~np.isnan(null)]
    return {"diff": float(obs), "inside": float(v[z & st].mean()), "outside": float(v[~z & st].mean()),
            "n_inside": int((z & st).sum()), "n_outside": int((~z & st).sum()),
            "p": float((1 + (null >= obs).sum()) / (1 + len(null))),
            "z": float((obs - null.mean()) / null.std()) if null.std() > 0 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fgsd", action="store_true", help="skip fgsd decomposition boundaries")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    store, decs = {}, {}
    if not a.no_fgsd:
        print("loading whole-PDB store and decompositions…", file=sys.stderr)
        store = {c.name: c for c in load_store(DATA / "stage_c" / "store" / "full")}
        for lam, ml in ((60, 15), (250, 15)):
            decs[f"fgsd λ={lam}"] = pickle.loads((RESULTS / "stage_c" / "full" /
                                                 f"decomposition_lam{lam}_min{ml}.pkl").read_bytes())

    summary = {"panel": PANEL, "zone": ZONE, "proteins": {}}
    for acc, name in PANEL.items():
        data = collect(acc)
        var = variability(data)
        ref, cath_ann = reference(data)
        ss = secondary_structure(data, ref)
        sources = {"CATH": cath_cuts(data, ref, cath_ann)}
        rep, rep_id = None, 0.0
        if decs:
            fc, rep, rep_id = fgsd_cuts(acc, data, store, decs)
            sources.update(fc)
        L = len(data["ref_seq"])
        prot = {"name": name, "n_structures": len(data["structures"]), "length": L,
                "reference": ref["name"], "fgsd_rep": rep, "fgsd_rep_identity": round(rep_id, 3),
                "ss": "".join(ss), "metrics": {m: [None if np.isnan(x) else round(float(x), 5) for x in var[m]]
                                                for m in METRICS},
                "n_obs": var["n_obs"].tolist(), "cuts": sources, "tests": {}}
        for src, cuts in sources.items():
            zone = zone_mask(L, cuts)
            prot["tests"][src] = {}
            for m in METRICS:
                prot["tests"][src][m] = {
                    "all": shift_test(var[m], zone, np.ones(L, bool)),
                    "loop": shift_test(var[m], zone, ss == "L")}
        summary["proteins"][acc] = prot
        line = f"{name:28s} n={len(data['structures']):3d} ref={ref['name']:7s} fgsd_rep={rep} ({rep_id:.2f})"
        print(line, file=sys.stderr)
        for src in sources:
            t = prot["tests"][src]
            fmt = lambda r: (f"{r['diff']:+.3f} p={r['p']:.3f}" if r else "   n/a     ")
            print(f"   {src:12s} cuts={len(sources[src]):2d}  φψ all {fmt(t['phipsi_cv']['all'])} | "
                  f"φψ loop {fmt(t['phipsi_cv']['loop'])} | τ all {fmt(t['tau_sd']['all'])} | "
                  f"τ loop {fmt(t['tau_sd']['loop'])}", file=sys.stderr)

    # pooled across proteins (Stouffer on the shift-null z scores)
    pooled = {}
    srcs = sorted({s for p in summary["proteins"].values() for s in p["tests"]})
    for src in srcs:
        for m in METRICS:
            for strat in ("all", "loop"):
                zs = [p["tests"][src][m][strat]["z"] for p in summary["proteins"].values()
                      if src in p["tests"] and p["tests"][src][m][strat]]
                if zs:
                    from math import erfc, sqrt
                    Z = sum(zs) / sqrt(len(zs))
                    pooled[f"{src}|{m}|{strat}"] = {"Z": round(Z, 2), "p_one_sided": float(0.5 * erfc(Z / sqrt(2))),
                                                    "n_proteins": len(zs), "n_positive": int(sum(z > 0 for z in zs))}
    summary["pooled"] = pooled
    (OUT / "summary.json").write_text(json.dumps(summary))
    print("\npooled (Stouffer Z, one-sided p, proteins with higher variability at boundaries):", file=sys.stderr)
    for k, v in pooled.items():
        print(f"  {k:32s} Z={v['Z']:+.2f} p={v['p_one_sided']:.2g} positive {v['n_positive']}/{v['n_proteins']}",
              file=sys.stderr)
    print(f"wrote {OUT / 'summary.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
