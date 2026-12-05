"""Standalone pilot figures: Figure 1 of reports/subtracting-proteins.html as SVG/PNG/PDF, and
per-residue colour specs for 3D renders (CATH domains vs generators).

    micromamba run -n fgsd python -m experiments.pilot.figures                   # as published
    micromamba run -n fgsd python -m experiments.pilot.figures --source current  # current code
    micromamba run -n fgsd-viz python pymol/render_domains.py reports/figures/structures_report.json

`--source report` reads the data embedded in the report, so the figure matches the published one
exactly. `--source current` recomputes the λ = 250 decomposition from the cached pilot matches
(results/matches_ca2.0_mm25.pkl; run experiments.pilot.run first if it is missing) and leaves
results/ untouched. PNG and PDF need `rsvg-convert` (librsvg); without it only the SVG is written.
"""
from __future__ import annotations

import argparse
import html
import json
import pickle
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from fgsd.decompose import decompose, simplify
from fgsd.rcsb import CIF_DIR
from fgsd.structure import load_chain

from ..paths import RESULTS, ROOT
from .chains import ANN_FILE, PILOT

REPORT = ROOT / "reports" / "subtracting-proteins.html"
OUT = ROOT / "reports" / "figures"
MATCHES = RESULTS / "matches_ca2.0_mm25.pkl"

# CATH domain names in the pilot → short keys used for colour
CATH_KEY = {"SH3 Domains": "SH3", "SH2 domain": "SH2", "Phosphorylase Kinase; domain 1": "N",
            "Transferase(Phosphotransferase) domain 1": "C"}
CATH_NAME = {"SH3": "SH3", "SH2": "SH2", "N": "Kinase N-lobe", "C": "Kinase C-lobe", "other": "Other fold"}
# light-theme colours from the report; a second generator with the same CATH label gets the alt colour
COLOR = {"SH3": "#2a78d6", "SH2": "#eb6834", "N": "#1baf7a", "C": "#eda100", "other": "#8a929c"}
ALT = {"SH3": "#7fb2ee", "SH2": "#f4a585", "N": "#8f5bd6", "C": "#b07a00", "other": "#5d656e"}
PRIVATE = "#c5cad1"
# proteins shown in 3D: clean four-domain, repeat, merged lobes, discontinuous CATH, split, all private
STRUCTURES = ["2SRC.A", "1GRI.A", "1OPK.A", "1M17.A", "1ATP.A", "1HCK.A"]


def report_data() -> dict:
    """Figure 1 data exactly as embedded in the report (rows, generator labels)."""
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', REPORT.read_text(), re.S)
    d = json.loads(m.group(1))
    gens = {int(g): CATH_KEY.get(v["label"], "other") for g, v in d["gens"].items()}
    return {"rows": d["rows"], "gens": gens, "lam": 250}


def _index_range(seq_ids: np.ndarray, b: int, e: int) -> tuple[int, int] | None:
    idx = np.nonzero((seq_ids >= b) & (seq_ids <= e))[0]
    return (int(idx[0]), int(idx[-1]) + 1) if len(idx) else None


def current_data(lam: float = 250, workers: int | None = None) -> dict:
    """Recompute the pilot decomposition at λ with the current code and the pilot's default
    settings, from cached matches. Nothing under results/ is written."""
    ann = json.loads(ANN_FILE.read_text())
    chains = [load_chain(CIF_DIR / f"{i.split('.')[0]}.cif", i.split(".")[1], name=i) for i in PILOT]
    matches = pickle.loads(MATCHES.read_bytes())
    dec = simplify(decompose(chains, matches, lam=lam, min_len=15, cover=0.5, cluster="coherent",
                             resolution=0.5, workers=workers), together=0.8)
    shared = dec.shared()
    rows, gen_votes = [], {g: Counter() for g in shared}
    for c in chains:
        cath = []
        for name, b, e in ann.get(c.name, {}).get("CATH", []):
            r = _index_range(c.seq_ids, b, e)
            if r:
                cath.append([r[0], r[1], CATH_KEY.get(name, "other")])
        segs = []
        for s in dec.segments:
            if s.chain != c.name:
                continue
            g = s.generator if s.generator in shared else -1
            segs.append([s.start, s.end, g])
            if g >= 0:   # majority CATH key of this instance, for the generator's label
                lab = Counter(k for a, b2, k in cath for i in range(s.start, s.end) if a <= i < b2)
                gen_votes[g][lab.most_common(1)[0][0] if lab else "other"] += 1
        rows.append({"id": c.name, "label": PILOT[c.name], "L": len(c), "segs": segs, "cath": cath,
                     "ari": float("nan")})
    gens = {g: v.most_common(1)[0][0] for g, v in gen_votes.items()}
    return {"rows": rows, "gens": gens, "lam": lam}


def gen_colors(gens: dict[int, str]) -> dict[int, tuple[str, str]]:
    """Generator id → (colour, legend name); generators sharing a CATH label get distinct colours."""
    out, seen = {}, Counter()
    for g in sorted(gens):
        k = gens[g]
        out[g] = (COLOR[k] if seen[k] == 0 else ALT[k], CATH_NAME[k] + ("" if seen[k] == 0 else " (2nd)"))
        seen[k] += 1
    return out


def residue_purity(d: dict) -> dict[int, float]:
    """Per-residue purity: fraction of a shared generator's residues (CATH-annotated ones only)
    that lie in the CATH domain the generator is labelled with. Stricter than the per-instance
    purity in fgsd.evaluate, which counts a segment as pure if most of it is in that domain."""
    hit, tot = Counter(), Counter()
    for r in d["rows"]:
        lab = {}
        for a, b, k in r["cath"]:
            for i in range(a, b):
                lab[i] = k
        for s, e, g in r["segs"]:
            if g < 0:
                continue
            for i in range(s, e):
                if i in lab:
                    tot[g] += 1
                    hit[g] += lab[i] == d["gens"][g]
    return {g: hit[g] / tot[g] for g in tot}


def figure1_svg(d: dict) -> str:
    """Figure 1 as a self-contained SVG: one bar per chain coloured by shared generator (grey =
    private), CATH domains as a thin line beneath, per-chain ARI on the right when known."""
    rows, colors = d["rows"], gen_colors(d["gens"])
    W, LW, RW, RH, top = 800, 200, 46, 24, 64
    TW = W - LW - RW
    maxL = max(r["L"] for r in rows)
    H = top + len(rows) * RH + 30
    xs = lambda v: LW + v / maxL * TW
    e = html.escape
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#1d2329">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    # legend: generators, private, CATH key
    x, y = 8, 16
    for g in sorted(colors, key=lambda g: list(COLOR).index(d["gens"][g])):
        c, name = colors[g]
        o.append(f'<rect x="{x}" y="{y - 9}" width="11" height="11" rx="2" fill="{c}"/>'
                 f'<text x="{x + 16}" y="{y}">g{g} · {e(name)}</text>')
        x += 30 + 6.2 * len(f"g{g} · {name}")
    o.append(f'<rect x="{x}" y="{y - 9}" width="11" height="11" rx="2" fill="{PRIVATE}"/>'
             f'<text x="{x + 16}" y="{y}">Private (one chain only)</text>')
    x, y = 8, 36
    o.append(f'<text x="{x}" y="{y}" fill="#5b636b">CATH domains (thin line):</text>')
    x += 150
    for k in ["SH3", "SH2", "N", "C", "other"]:
        o.append(f'<rect x="{x}" y="{y - 5}" width="16" height="3" rx="1.5" fill="{COLOR[k]}"/>'
                 f'<text x="{x + 21}" y="{y}" fill="#5b636b">{e(CATH_NAME[k])}</text>')
        x += 34 + 6.2 * len(CATH_NAME[k])
    # axis
    for t in range(0, maxL + 1, 100):
        o.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{top - 6}" y2="{H - 24}" stroke="#e3e6ea"/>'
                 f'<text x="{xs(t):.1f}" y="{top - 10}" text-anchor="middle" fill="#5b636b">{t}</text>')
    o.append(f'<text x="{LW - 8}" y="{top - 10}" text-anchor="end" fill="#5b636b">residue index</text>')
    show_ari = all(r["ari"] == r["ari"] for r in rows)
    if show_ari:
        o.append(f'<text x="{W - 4}" y="{top - 10}" text-anchor="end" fill="#5b636b">ARI</text>')
    for i, r in enumerate(rows):
        y = top + i * RH
        o.append(f'<text x="4" y="{y + 11}" font-weight="600">{e(r["label"])}</text>'
                 f'<text x="{LW - 8}" y="{y + 11}" text-anchor="end" fill="#5b636b">{e(r["id"])}</text>')
        for s, en, g in r["segs"]:
            c = colors[g][0] if g in colors else PRIVATE
            o.append(f'<rect x="{xs(s) + 1:.1f}" y="{y + 2}" width="{max(1, xs(en) - xs(s) - 2):.1f}" '
                     f'height="11" rx="3" fill="{c}"/>')
        for s, en, k in r["cath"]:
            o.append(f'<rect x="{xs(s) + 1:.1f}" y="{y + 15.5}" width="{max(1, xs(en) - xs(s) - 2):.1f}" '
                     f'height="3" rx="1.5" fill="{COLOR[k]}"/>')
        if show_ari:
            o.append(f'<text x="{W - 4}" y="{y + 11}" text-anchor="end">{r["ari"]:.2f}</text>')
    o.append(f'<text x="{LW}" y="{H - 8}" fill="#5b636b">λ = {d["lam"]:g}. Thick bar: segments coloured by '
             'shared generator. Thin line: CATH domains.</text></svg>')
    return "\n".join(o)


def structure_spec(d: dict, ids: list[str]) -> dict:
    """Colour ranges in label_seq_id numbering (what PyMOL uses with cif_use_auth 0) for each chain:
    one list for CATH domains and one for generators."""
    colors = gen_colors(d["gens"])
    ann = json.loads(ANN_FILE.read_text())
    rows = {r["id"]: r for r in d["rows"]}
    out = {"legend": {f"g{g}": c for g, (c, _) in colors.items()} | {"private": PRIVATE},
           "cath_colors": {CATH_NAME[k]: COLOR[k] for k in COLOR}, "chains": []}
    for i in ids:
        pdb, asym = i.split(".")
        c = load_chain(CIF_DIR / f"{pdb}.cif", asym, name=i)
        gen = [[int(c.seq_ids[s]), int(c.seq_ids[e - 1]), colors[g][0] if g in colors else PRIVATE,
                f"g{g}" if g in colors else "private"] for s, e, g in rows[i]["segs"]]
        cath = [[b, e, COLOR[CATH_KEY.get(n, "other")], CATH_NAME[CATH_KEY.get(n, "other")]]
                for n, b, e in ann[i]["CATH"]]
        out["chains"].append({"id": i, "label": PILOT[i], "cif": str(CIF_DIR / f"{pdb}.cif"),
                              "asym": asym, "cath": cath, "generators": gen})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["report", "current"], default="report",
                    help="figure data: as embedded in the report, or recomputed with the current code")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    ap.add_argument("--workers", type=int, default=None, help="processes for --source current")
    args = ap.parse_args()

    d = report_data() if args.source == "report" else current_data(workers=args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    svg = args.out / f"figure1_{args.source}.svg"
    svg.write_text(figure1_svg(d))
    print("wrote", svg)
    if shutil.which("rsvg-convert"):
        for fmt, extra in [("png", ["-z", "3"]), ("pdf", [])]:
            dst = svg.with_suffix("." + fmt)
            subprocess.run(["rsvg-convert", "-f", fmt, *extra, "-o", str(dst), str(svg)], check=True)
            print("wrote", dst)
    spec = args.out / f"structures_{args.source}.json"
    spec.write_text(json.dumps(structure_spec(d, STRUCTURES), indent=1))
    print("wrote", spec)
    print(f"shared generators: {len(d['gens'])}")
    for g, p in sorted(residue_purity(d).items()):
        print(f"  g{g}  {CATH_NAME[d['gens'][g]]:14s} per-residue purity {p:.2f}")


if __name__ == "__main__":
    main()
