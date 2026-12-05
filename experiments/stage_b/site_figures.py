"""Structure figures of the functional sites found in Stage B, against known annotations.

For each catalytically enriched generator in the Stage B report (tag v2), pick example chains
that have M-CSA catalytic annotations and write a colour spec for pymol/render_sites.py:
the generator's instance (the identified site), M-CSA catalytic residues, and residues in
contact with a bound ligand (computed, 4.5 Å).

    micromamba run -n fgsd python -m experiments.stage_b.site_figures            # ~5-10 min
    micromamba run -n fgsd-viz pymol -cq pymol/render_sites.py -- reports/figures/sites.json
    micromamba run -n fgsd python -m experiments.stage_b.site_figures --html-only  # page only

Generator ids are only meaningful within one decomposition, so the decompositions are
recomputed exactly as experiments.stage_b.run does (cover 0.5, simplify defaults) from the
cached v2 matches, and each generator's instance count is checked against report_v2.json.
Nothing under results/ is written.
"""
from __future__ import annotations

import argparse
import html
import json
import pickle
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np

from fgsd.decompose import decompose, simplify

from ..paths import DATA, RESULTS, ROOT
from .run import annotate_all, load_set

OUT = ROOT / "reports" / "figures"
REPORT = RESULTS / "stage_b" / "report_v2.json"
MATCHES = RESULTS / "stage_b" / "matches_v2.pkl"
SITES = RESULTS / "stage_b" / "sweep" / "sites.pkl"
CIF_DIR = DATA / "cif_stage_b"
# (λ, min_len, generator, short name, what the report identified it as)
TARGETS = [
    (60, 15, 33, "GDSGGP loop", "Trypsin-like serine proteases: the oxyanion-hole / nucleophile loop around Ser195"),
    (60, 15, 10, "Walker A (P-loop)", "P-loop NTPases: GxxxxGK[ST], wraps the nucleotide phosphates"),
    (60, 15, 170, "Old Yellow Enzyme site", "OYE-family flavin oxidoreductases (TIM barrel): catalytic His/Tyr"),
    (250, 15, 2, "YxxxK pair", "Short-chain dehydrogenases and epimerases (Rossmann): catalytic Tyr and Lys"),
]


def one_letter(resname: str) -> str:
    r = gemmi.find_tabulated_residue(resname)
    return r.one_letter_code.upper() if r else "X"


def check_ids(dec, lam: float, min_len: int, gens: list[int]) -> None:
    """Stop if a generator's instance count differs from report_v2.json (ids would be wrong)."""
    rep = json.loads(REPORT.read_text())
    level = next(L for L in rep["levels"] if L["lam"] == lam and L["min_len"] == min_len)
    want = {r["generator"]: r["n_instances"] for r in level["catalytic"]["rows"]}
    for g in gens:
        got = len(dec.generators.get(g, []))
        if want.get(g) != got:
            raise SystemExit(f"λ={lam} g{g}: {got} instances here, {want.get(g)} in the report; "
                             "the decomposition does not reproduce report_v2")


def generator_stats(dec, g: int, by: dict, sites: dict) -> dict:
    """How the generator's instances relate to the known annotations, over all its instances."""
    n_inst = n_cat_chain = n_cat_in = n_bind_in = res = 0
    seqs, cat_names = Counter(), Counter()
    for i in dec.generators[g]:
        s = dec.segments[i]
        c, st = by[s.chain], sites.get(s.chain)
        n_inst += 1
        res += s.size
        seqs["".join(one_letter(r) for r in c.resnames[s.start:s.end])] += 1
        if st is None:
            continue
        if st.catalytic.any():
            n_cat_chain += 1
            inside = np.nonzero(st.catalytic[s.start:s.end])[0]
            n_cat_in += int(len(inside) > 0)
            for k in inside:
                cat_names[one_letter(c.resnames[s.start + k])] += 1
        n_bind_in += int(st.binding[s.start:s.end].any())
    return {"instances": n_inst, "mean_len": res / n_inst, "in_mcsa_chains": n_cat_chain,
            "with_catalytic_inside": n_cat_in, "with_binding_inside": n_bind_in,
            "catalytic_residue_types": dict(cat_names.most_common()),
            "top_sequences": seqs.most_common(3)}


def pick_examples(dec, g: int, by: dict, sites: dict, n: int) -> list[int]:
    """Instances in M-CSA-annotated chains, most catalytic residues inside first, one per PDB entry."""
    cand = []
    for i in dec.generators[g]:
        s = dec.segments[i]
        st = sites.get(s.chain)
        if st is None or not st.catalytic.any():
            continue
        inside = int(st.catalytic[s.start:s.end].sum())
        near = int(st.binding[s.start:s.end].sum())
        cand.append((-inside, -near, -int(st.catalytic.sum()), s.chain, i))
    out, seen = [], set()
    for *_, chain, i in sorted(cand):
        pdb = by[chain].meta["pdb"]
        if pdb not in seen:
            out.append(i)
            seen.add(pdb)
        if len(out) == n:
            break
    return out


def example_spec(dec, i: int, by: dict, sites: dict, asym: str) -> dict:
    """Ranges and residues in label_seq_id numbering (PyMOL with cif_use_auth 0). Stage B chain
    names use the author chain id, so the label_asym_id is passed separately."""
    s = dec.segments[i]
    c, st = by[s.chain], sites[s.chain]
    sid, aid = c.seq_ids, c.auth_ids if c.auth_ids is not None else c.seq_ids
    res = lambda k: {"seq": int(sid[k]), "auth": int(aid[k]), "name": c.resnames[k],
                     "inside": bool(s.start <= k < s.end)}
    return {"chain": s.chain, "pdb": c.meta["pdb"], "asym": asym,
            "cif": str(CIF_DIR / f"{c.meta['pdb']}.cif.gz"),
            "description": c.meta.get("description") or "",
            "site": [int(sid[s.start]), int(sid[s.end - 1])],
            "site_auth": [int(aid[s.start]), int(aid[s.end - 1])],
            "site_seq": "".join(one_letter(r) for r in c.resnames[s.start:s.end]),
            "catalytic": [res(k) for k in np.nonzero(st.catalytic)[0]],
            "binding": [int(sid[k]) for k in np.nonzero(st.binding)[0]],
            "ligands": list(st.ligands)}


CSS = """
:root{--paper:#f6f7f8;--surface:#fff;--ink:#15191e;--ink-2:#4a525c;--ink-3:#6f7782;--rule:#dde1e6;--accent:#2a6fc4;
 --site:#2a78d6;--cat:#c2185b;--bind:#1baf7a;--lig:#eda100;--code-bg:#eef1f4;
 --f-display:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif;--f-body:"IBM Plex Sans",system-ui,sans-serif;
 --f-mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;--s1:.8125rem;--s2:.9375rem;--s3:1.0625rem;--s4:1.375rem;--s5:2.25rem}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;--paper:#121518;--surface:#1a1e22;
 --ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--accent:#6aa5ec;--code-bg:#20252a}}
:root[data-theme="dark"]{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;
 --rule:#2c3238;--accent:#6aa5ec;--code-bg:#20252a}
body{background:var(--paper);color:var(--ink);font-family:var(--f-body);font-size:var(--s2);line-height:1.6;margin:0;
 padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:960px;margin:0 auto;padding-block:48px 80px;display:flex;flex-direction:column;gap:40px}
.prose{max-width:70ch}h1,h2,h3{font-family:var(--f-display);font-weight:600;line-height:1.15;margin:0;text-wrap:balance}
h1{font-size:var(--s5)}h2{font-size:var(--s4);border-top:1px solid var(--rule);padding-top:18px}h3{font-size:var(--s3);font-weight:500}
p,ul,ol{margin:0}section{display:flex;flex-direction:column;gap:14px}ul,ol{padding-left:1.25em;display:flex;flex-direction:column;gap:6px}
.eyebrow{font-family:var(--f-mono);font-size:var(--s1);color:var(--ink-3);letter-spacing:.06em;text-transform:uppercase}
.lede{font-size:var(--s3);color:var(--ink-2);max-width:64ch}.meta{font-family:var(--f-mono);font-size:var(--s1);color:var(--ink-3)}
code,.mono{font-family:var(--f-mono);font-size:.875em}code{background:var(--code-bg);padding:1px 5px;border-radius:3px}
pre{background:var(--code-bg);padding:14px 16px;border-radius:6px;overflow-x:auto;margin:0;font-family:var(--f-mono);font-size:var(--s1)}
a{color:var(--accent)}strong{font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:var(--s1);color:var(--ink-2)}.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:18px;display:flex;flex-direction:column;gap:12px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}@media (max-width:640px){.pair{grid-template-columns:1fr}}
.imgbox{background:#fff;border-radius:6px;padding:6px}.imgbox img{display:block;width:100%;height:auto}
figure{margin:0;display:flex;flex-direction:column;gap:4px}figcaption{font-size:var(--s1);color:var(--ink-2);text-align:center}
table{border-collapse:collapse;width:100%;font-size:var(--s1)}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--ink-2);font-size:.75rem;letter-spacing:.04em;text-transform:uppercase}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;font-family:var(--f-mono)}.scroll{overflow-x:auto}
.res{display:inline-block;font-family:var(--f-mono);font-size:.8rem;padding:1px 7px;border-radius:999px;margin:2px 4px 2px 0;border:1px solid var(--rule)}
.res.in{border-color:var(--site);color:var(--site)}.res.out{color:var(--ink-3)}
.seq{font-family:var(--f-mono);font-size:var(--s1);word-break:break-all}
"""


def write_html(spec: dict, path: Path) -> None:
    """Local HTML page for the spec: per generator, what fraction of its instances carry known
    annotations, and for each example the overview and close-up renders from render_sites.py."""
    e = html.escape
    ONE = lambda r: one_letter(r["name"]) + str(r["auth"])
    parts, n = [], 0
    for t in spec["targets"]:
        s = t["stats"]
        types = ", ".join(f"{k} ×{v}" for k, v in s["catalytic_residue_types"].items()) or "none"
        rows = (f'<tr><td>Instances (mean length)</td><td class="num">{s["instances"]} ({s["mean_len"]:.0f} res)</td></tr>'
                f'<tr><td>In chains with M-CSA annotations</td><td class="num">{s["in_mcsa_chains"]}</td></tr>'
                f'<tr><td>… of which contain an M-CSA catalytic residue</td><td class="num">{s["with_catalytic_inside"]} of {s["in_mcsa_chains"]}</td></tr>'
                f'<tr><td>Catalytic residue types inside instances</td><td class="num">{e(types)}</td></tr>'
                f'<tr><td>Instances touching a bound ligand (all chains)</td><td class="num">{s["with_binding_inside"]} of {s["instances"]}</td></tr>')
        exs = []
        for ex in t["examples"]:
            n += 1
            stem = f"figures/sites/{n:02d}_{ex['chain'].replace('.', '')}"
            cats = "".join(f'<span class="res {"in" if r["inside"] else "out"}">{e(ONE(r))}</span>' for r in ex["catalytic"])
            n_in = sum(r["inside"] for r in ex["catalytic"])
            lig = ", ".join(ex["ligands"]) or "none in this entry"
            exs.append(f"""<div class="card">
  <h3>{e(ex['description'].title() or ex['chain'])} <span class="meta">{e(ex['chain'])} · site {ex['site_auth'][0]}–{ex['site_auth'][1]}</span></h3>
  <div class="pair">
    <figure><div class="imgbox"><img loading="lazy" src="{stem}_overview.png" alt="{e(ex['chain'])}, whole chain with the identified site in blue"></div><figcaption>Whole chain</figcaption></figure>
    <figure><div class="imgbox"><img loading="lazy" src="{stem}_closeup.png" alt="{e(ex['chain'])}, close-up of the site with catalytic residues labelled"></div><figcaption>Close-up, catalytic residues labelled (author numbering)</figcaption></figure>
  </div>
  <p class="seq">Site sequence: {e(ex['site_seq'])}</p>
  <p style="font-size:var(--s1)">M-CSA catalytic residues ({n_in} of {len(ex['catalytic'])} inside the site): {cats}</p>
  <p class="meta">Ligands: {e(lig)} · {len(ex['binding'])} ligand-contact residues in the chain</p>
</div>""")
        parts.append(f"""<section>
  <h2>{e(t['name'])} <span class="meta">λ = {t['lam']:g}, generator g{t['generator']}</span></h2>
  <p class="prose">{e(t['about'])}.</p>
  <div class="scroll"><table><tbody>{rows}</tbody></table></div>
  {''.join(exs)}
</section>""")
    page = f"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Functional Sites</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header style="display:flex;flex-direction:column;gap:12px">
  <div class="eyebrow">Stage B · 1,758 chains · tag v2</div>
  <h1>Identified functional sites against known annotations</h1>
  <p class="lede">The four Stage B generators most enriched for catalytic residues, each shown in two example proteins. The generator instance (the site the method found, with no functional input) is compared with M-CSA catalytic residues and with residues touching a bound ligand.</p>
</header>
<section>
  <div class="legend">
    <span><span class="sw" style="background:var(--site)"></span>Identified site (generator instance)</span>
    <span><span class="sw" style="background:var(--cat)"></span>M-CSA catalytic residue</span>
    <span><span class="sw" style="background:var(--bind)"></span>Ligand contact (≤ 4.5 Å, computed)</span>
    <span><span class="sw" style="background:var(--lig)"></span>Bound ligand</span>
  </div>
  <div class="prose"><p>Examples are chosen among instances in M-CSA-annotated chains, ranked by catalytic residues inside the site, one per PDB entry. In the close-up, protein more than 12 Å from the site is faded; ligand-contact residues are green on the cartoon (blue where they lie inside the site) with thin side chains near the site. Labels use each entry's author numbering, so the same residue can carry different numbers in different proteins (the catalytic histidine is H56 in 1PQ5 and H57 in 1DS2).</p>
  <p style="margin-top:10px"><strong>Coverage caveat.</strong> M-CSA annotates few chains, so only a minority of each generator's instances can be checked against known catalytic residues (the “In chains with M-CSA annotations” rows). Ligand contacts depend on what was crystallised with each entry.</p></div>
</section>
{''.join(parts)}
<section>
  <h2>Reproducing</h2>
<pre><code>micromamba run -n fgsd python -m experiments.stage_b.site_figures --workers 20   # ~5 min: decompositions, spec, this page
micromamba run -n fgsd-viz pymol -cq pymol/render_sites.py -- reports/figures/sites.json
micromamba run -n fgsd python -m experiments.stage_b.site_figures --html-only    # rebuild this page from sites.json</code></pre>
  <p class="meta">Sources: results/stage_b/report_v2.json, results/stage_b/matches_v2.pkl, results/stage_b/sweep/sites.pkl (M-CSA and ligand contacts), structures in data/cif_stage_b/.</p>
</section>
</div>
"""
    path.write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=2, help="example chains per generator")
    ap.add_argument("--out", type=Path, default=OUT / "sites.json", help="spec file to write")
    ap.add_argument("--workers", type=int, default=None, help="processes for decomposition")
    ap.add_argument("--html", type=Path, default=ROOT / "reports" / "functional-sites.html", help="page to write")
    ap.add_argument("--html-only", action="store_true", help="rebuild the page from an existing spec")
    args = ap.parse_args()
    if args.html_only:
        write_html(json.loads(args.out.read_text()), args.html)
        print("wrote", args.html)
        return

    chains, set_spec = load_set()
    by = {c.name: c for c in chains}
    matches = pickle.loads(MATCHES.read_bytes())
    sites = pickle.loads(SITES.read_bytes()) if SITES.exists() else annotate_all(chains)
    spec = {"targets": []}
    for lam, min_len in sorted({(t[0], t[1]) for t in TARGETS}):
        print(f"decomposing λ={lam} min_len={min_len} ...", flush=True)
        dec = simplify(decompose(chains, matches, lam=lam, min_len=min_len, cover=0.5, workers=args.workers))
        mine = [t for t in TARGETS if (t[0], t[1]) == (lam, min_len)]
        check_ids(dec, lam, min_len, [t[2] for t in mine])
        for _, _, g, name, about in mine:
            stats = generator_stats(dec, g, by, sites)
            ex = [example_spec(dec, i, by, sites, set_spec["chains"][dec.segments[i].chain]["asym"]) for i in pick_examples(dec, g, by, sites, args.examples)]
            spec["targets"].append({"lam": lam, "min_len": min_len, "generator": g, "name": name,
                                    "about": about, "stats": stats, "examples": ex})
            print(f"  g{g} {name}: {stats['instances']} instances, {stats['in_mcsa_chains']} in M-CSA chains, "
                  f"{stats['with_catalytic_inside']} hold a catalytic residue; examples "
                  + ", ".join(f"{e['chain']} {e['site_seq']}" for e in ex))
    order = {t[3]: k for k, t in enumerate(TARGETS)}
    spec["targets"].sort(key=lambda t: order[t["name"]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=1))
    write_html(spec, args.html)
    print("wrote", args.out, "and", args.html)


if __name__ == "__main__":
    main()
