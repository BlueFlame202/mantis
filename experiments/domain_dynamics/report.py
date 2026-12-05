"""HTML report for the domain-dynamics validation (reports/domain-dynamics.html).

    micromamba run -n fgsd python -m experiments.domain_dynamics.report
"""
from __future__ import annotations

import html
import json

from ..paths import RESULTS, ROOT

ROW_H = 24          # height of one model row (SVG units)
LABEL_W = 190       # width reserved for model labels
PLOT_W = 560        # width of the 0–1 axis
TOP = 22            # space for the axis labels


def _x(v: float) -> float:
    return LABEL_W + v * PLOT_W


def dot_chart(entry: dict) -> str:
    """One row per model: A→B (filled) and B→A (hollow) cumulative overlap on a 0–1 axis, with
    the matched random-block null (mean to 95th percentile) as a grey band."""
    models = list(entry["A_to_B"]["models"])
    h = TOP + ROW_H * len(models) + 8
    out = [f'<svg viewBox="0 0 {LABEL_W + PLOT_W + 20} {h}" role="img" '
           f'aria-label="Cumulative overlap with the observed change for each model, {html.escape(entry["name"])}">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line class="grid" x1="{_x(t):.1f}" x2="{_x(t):.1f}" y1="{TOP - 4}" y2="{h - 6}"/>'
                   f'<text class="tick" x="{_x(t):.1f}" y="{TOP - 8}" text-anchor="middle">{t:g}</text>')
    for k, m in enumerate(models):
        y = TOP + ROW_H * k + ROW_H / 2
        a = entry["A_to_B"]["models"].get(m, {})
        b = entry["B_to_A"]["models"].get(m, {})
        label = m.replace("RTB ", "blocks: ").replace("ANM (all residues)", "residues (ANM)")
        nb = a.get("n_blocks")
        out.append(f'<text class="lab" x="{LABEL_W - 10}" y="{y + 4:.1f}" text-anchor="end">'
                   f'{html.escape(label)}{f" · {nb}" if nb and "oracle" not in m else ""}</text>')
        if "random_cum_overlap_mean" in a:
            lo = (a["random_cum_overlap_mean"] + b.get("random_cum_overlap_mean", a["random_cum_overlap_mean"])) / 2
            hi = (a["random_cum_overlap_p95"] + b.get("random_cum_overlap_p95", a["random_cum_overlap_p95"])) / 2
            out.append(f'<rect class="null" x="{_x(lo):.1f}" y="{y - 6:.1f}" width="{max(_x(hi) - _x(lo), 2):.1f}" height="12" rx="3">'
                       f'<title>random blocks, same count: mean {lo:.2f}, 95th percentile {hi:.2f}</title></rect>')
        cls = "oracle" if "oracle" in m else ("anm" if m.startswith("ANM") else "rtb")
        for r, kind, dirn in ((a, "fill", "from A"), (b, "hollow", "from B")):
            if r:
                tip = f"{label}, {dirn}: cumulative overlap {r['cum_overlap']:.2f}"
                if "p_vs_random" in r:
                    tip += f", p vs random {r['p_vs_random']:.3f}"
                out.append(f'<circle class="{cls} {kind}" cx="{_x(r["cum_overlap"]):.1f}" cy="{y:.1f}" r="5"><title>{html.escape(tip)}</title></circle>')
    out.append("</svg>")
    return "".join(out)


def main():
    st = json.loads((RESULTS / "domain_dynamics" / "summary_states.json").read_text())
    ex_path = RESULTS / "domain_dynamics" / "summary_extreme.json"
    ex = json.loads(ex_path.read_text()) if ex_path.exists() else {"proteins": {}}

    motion_rows, cards = [], []
    for acc, e in st["proteins"].items():
        mot = e["motion_2block"]
        sizes = e.get("states", {}).get("state_sizes", [])
        motion_rows.append(f'<tr><td>{html.escape(e["name"])}</td><td>{e["A"]} ↔ {e["B"]}</td>'
                           f'<td class="num">{"/".join(map(str, sizes))}</td>'
                           f'<td class="num">{e["A_to_B"]["rmsd"]:.1f}</td><td class="num">{mot["angle"]:.0f}°</td>'
                           f'<td>{mot["class"]}</td></tr>')
        cards.append(f'<section class="protein"><h3>{html.escape(e["name"])} '
                     f'<span class="muted">· {e["A"]} ↔ {e["B"]} · {e["A_to_B"]["rmsd"]:.1f} Å · '
                     f'{mot["angle"]:.0f}° {mot["class"]}</span></h3>'
                     f'<div class="scroll">{dot_chart(e)}</div></section>')
    ex_rows = []
    for acc, e in ex["proteins"].items():
        mot = e["motion_2block"]
        best = max(e["A_to_B"]["models"].values(), key=lambda r: r["cum_overlap"])["cum_overlap"]
        anm = e["A_to_B"]["models"]["ANM (all residues)"]["cum_overlap"]
        ex_rows.append(f'<tr><td>{html.escape(e["name"])}</td><td>{e["A"]} ↔ {e["B"]}</td>'
                       f'<td class="num">{e["A_to_B"]["rmsd"]:.1f}</td><td class="num">{mot["angle"]:.0f}°</td>'
                       f'<td class="num">{anm:.2f}</td><td class="num">{best:.2f}</td></tr>')

    page = f'''<title>Domains as Rigid Bodies</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400&family=IBM+Plex+Sans+Condensed:wght@600&display=swap">
<style>
/* Layout: one column; each protein gets a dot chart of models on a shared 0–1 axis. */
:root{{--paper:#f6f7f8;--surface:#fff;--ink:#15191e;--ink-2:#4a525c;--ink-3:#6f7782;--rule:#dde1e6;
 --rtb:#2a78d6;--anm:#eb6834;--oracle:#6250d6;--null:#d9dde3;
 --f-d:"IBM Plex Sans Condensed","Arial Narrow",sans-serif;--f-b:"IBM Plex Sans",system-ui,sans-serif;--f-m:"IBM Plex Mono",ui-monospace,monospace}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--rtb:#3987e5;--anm:#d95926;--oracle:#9085e9;--null:#2e353d}}}}
:root[data-theme="dark"]{{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--rtb:#3987e5;--anm:#d95926;--oracle:#9085e9;--null:#2e353d}}
body{{background:var(--paper);color:var(--ink);font-family:var(--f-b);font-size:15px;line-height:1.6;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:900px;margin:0 auto;padding-block:40px 80px;display:flex;flex-direction:column;gap:26px}}
h1,h2,h3{{font-family:var(--f-d);font-weight:600;margin:0;line-height:1.2;text-wrap:balance}} h1{{font-size:2.1rem}} h2{{font-size:1.35rem;border-top:1px solid var(--rule);padding-top:16px}} h3{{font-size:1.08rem}}
p,ul{{margin:0}} ul{{padding-left:1.2em;display:flex;flex-direction:column;gap:6px}} .prose{{max-width:70ch;display:flex;flex-direction:column;gap:10px}}
.muted{{color:var(--ink-3);font-size:.85rem;font-weight:400}} .lede{{color:var(--ink-2);font-size:1.05rem;max-width:68ch}}
.eyebrow{{font-family:var(--f-m);font-size:.78rem;color:var(--ink-3);letter-spacing:.05em;text-transform:uppercase}}
.panel,.protein{{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px 18px;display:flex;flex-direction:column;gap:8px}}
.scroll{{overflow-x:auto}} svg{{display:block;width:100%;min-width:600px;height:auto}}
table{{border-collapse:collapse;width:100%;min-width:600px;font-size:.84rem}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule)}}
th{{font-size:.7rem;letter-spacing:.05em;text-transform:uppercase;color:var(--ink-2)}} td.num,th.num{{text-align:right;font-family:var(--f-m);font-variant-numeric:tabular-nums}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.82rem;color:var(--ink-2);align-items:center}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}}
svg .grid{{stroke:var(--rule)}} svg .tick{{fill:var(--ink-3);font-family:var(--f-m);font-size:10px}} svg .lab{{fill:var(--ink-2);font-size:11.5px}}
svg .null{{fill:var(--null)}} svg circle{{stroke-width:2}}
svg .rtb.fill{{fill:var(--rtb);stroke:var(--surface)}} svg .rtb.hollow{{fill:var(--surface);stroke:var(--rtb)}}
svg .anm.fill{{fill:var(--anm);stroke:var(--surface)}} svg .anm.hollow{{fill:var(--surface);stroke:var(--anm)}}
svg .oracle.fill{{fill:var(--oracle);stroke:var(--surface)}} svg .oracle.hollow{{fill:var(--surface);stroke:var(--oracle)}}
</style>
<div class="wrap">
<header style="display:flex;flex-direction:column;gap:10px">
<div class="eyebrow">free-group-structure-decomp · Part 2, step 2 · rigid-block elastic networks</div>
<h1>Domains as Rigid Bodies</h1>
<p class="lede">Treat each domain as a rigid body joined to its neighbours by springs, compute the slowest motions from one crystal structure, and ask whether they point toward the protein's other known conformation. Blocks come from fgsd's decomposition, from CATH, from random segments (the null), or from the answer itself (the oracle).</p>
</header>
<div class="panel"><div class="eyebrow">Result</div><ul>
<li><strong>Domain-level models work, and are more reliable than residue-level ones.</strong> Where the residue model fails in one direction (maltose-binding protein 0.40, calmodulin 0.30), rigid blocks still capture the change (0.85–0.90): making domains rigid filters out floppy local modes.</li>
<li><strong>Which blocks are used matters mostly when they're wrong.</strong> Blocks that weld a moving domain to its base are worse than random: fgsd's coarse cuts for adenylate kinase (0.24 vs 0.60), CATH's split of maltose-binding protein (0.36 vs 0.45). Well-placed blocks sometimes beat random (fgsd λ=250 on maltose-binding protein, p = 0.01; CATH on CDK2, p = 0.005), but no source does so consistently. This matches the known robustness of rigid-block modes to block definition.</li>
<li><strong>Linear modes can't reach the largest motions</strong> (extreme pairs below: 20+ Å for calmodulin and Src leave most of the change unexplained). Reaching those needs non-linear sampling.</li>
<li><strong>Motions:</strong> four hinges (24–76°) and one shear (CDK2, 12°).</li>
</ul></div>
<section><h2>Typical states: how well each model captures the change</h2>
<p class="prose muted">For each protein, A and B are the representative structures of its two most populated conformational states. Each dot is the cumulative overlap of the six slowest modes with the observed change (1 = the change lies entirely within those modes), starting from A (filled) or from B (hollow). The grey band is random contiguous blocks of the same number: mean to 95th percentile.</p>
<div class="legend"><span><span class="dot" style="background:var(--anm)"></span>residues (ANM)</span><span><span class="dot" style="background:var(--rtb)"></span>rigid blocks</span><span><span class="dot" style="background:var(--oracle)"></span>oracle blocks (see the answer)</span><span><span class="dot" style="background:var(--surface);border:2px solid var(--ink-3)"></span>predicted from B</span><span><span class="dot" style="background:var(--null);border-radius:3px;width:18px"></span>random blocks</span></div>
{"".join(cards)}
</section>
<section><h2>The motions</h2>
<div class="scroll"><table><thead><tr><th>Protein</th><th>States (A ↔ B)</th><th class="num">State sizes</th><th class="num">RMSD Å</th><th class="num">Rotation</th><th>Class</th></tr></thead><tbody>{"".join(motion_rows)}</tbody></table></div>
<p class="prose muted">Rotation of the smaller block relative to the larger in the best two-block rigid split of the change; hinge ≥ 15°, shear below (Gerstein, Lesk &amp; Chothia). Abl and Src have only one populated state in the collected structures.</p>
</section>
<section><h2>Extreme pairs</h2>
<p class="prose muted">The single most different pair of structures per protein (<code>--pairs extreme</code>). These include engineered constructs and very large rearrangements, where linear modes fall short.</p>
<div class="scroll"><table><thead><tr><th>Protein</th><th>Pair</th><th class="num">RMSD Å</th><th class="num">Rotation</th><th class="num">Residues (ANM)</th><th class="num">Best model</th></tr></thead><tbody>{"".join(ex_rows)}</tbody></table></div>
</section>
<p class="muted">Data: results/domain_dynamics/summary_states.json and summary_extreme.json (experiments/domain_dynamics/run.py). Hover a dot for its value and p-value against random blocks.</p>
</div>'''
    out = ROOT / "reports" / "domain-dynamics.html"
    out.write_text(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
