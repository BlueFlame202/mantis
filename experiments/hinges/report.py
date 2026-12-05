"""HTML report for the boundary-variability experiment: per-protein profiles and pooled tests.

    micromamba run -n fgsd python -m experiments.hinges.report      # → reports/hinges.html
"""
from __future__ import annotations

import html
import json

from ..paths import RESULTS, ROOT

W = 860            # chart width (SVG units)
H = 150            # chart height before tracks
ML = 52            # left margin
MR = 14            # right margin
MT = 12            # top margin
MB = 26            # bottom margin
TRACK = 12         # height of one track row


def _x(p, L):
    return ML + p / max(L - 1, 1) * (W - ML - MR)


def profile_svg(prot: dict, metric: str, label: str, ymax: float, step: float, show_tracks: bool) -> str:
    L = prot["length"]
    vals = prot["metrics"][metric]
    h_plot = H - MT - MB
    tracks_h = (3 * TRACK + 10) if show_tracks else 0
    total_h = H + tracks_h
    y = lambda v: MT + (1 - min(v, ymax) / ymax) * h_plot
    out = [f'<svg viewBox="0 0 {W} {total_h}" role="img" aria-label="{html.escape(label)} along the sequence of {html.escape(prot["name"])}">']
    # CATH zones as shaded bands
    for c in prot["cuts"].get("CATH", []):
        x0, x1 = _x(max(0, c - 3), L), _x(min(L - 1, c + 3), L)
        out.append(f'<rect class="zone" x="{x0:.1f}" y="{MT}" width="{max(x1 - x0, 2):.1f}" height="{h_plot}"/>')
    # grid + y ticks
    t = 0.0
    while t <= ymax + 1e-9:
        yy = y(t)
        out.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
                   f'<text class="tick" x="{ML - 6}" y="{yy + 3.5:.1f}" text-anchor="end">{t:g}</text>')
        t += step
    # x ticks
    for p in range(0, L, 50 if L <= 500 else 100):
        out.append(f'<text class="tick" x="{_x(p, L):.1f}" y="{H - 8}" text-anchor="middle">{p + 1}</text>')
    # line (break at gaps)
    seg = []
    for p, v in enumerate(vals):
        if v is None:
            if len(seg) > 1:
                out.append('<polyline class="line" points="' + " ".join(seg) + '"/>')
            seg = []
            continue
        seg.append(f"{_x(p, L):.1f},{y(v):.1f}")
    if len(seg) > 1:
        out.append('<polyline class="line" points="' + " ".join(seg) + '"/>')
    out.append(f'<text class="axlabel" x="{ML}" y="{MT - 2}">{html.escape(label)}</text>')
    if show_tracks:
        y0 = H + 2
        rows = [("fgsd λ=250", "fgsd λ=250", "cut250"), ("fgsd λ=60", "fgsd λ=60", "cut60")]
        for k, (name, key, cls) in enumerate(rows):
            yy = y0 + k * TRACK
            out.append(f'<text class="tick" x="{ML - 6}" y="{yy + 9}" text-anchor="end">{name}</text>')
            for c in prot["cuts"].get(key, []):
                out.append(f'<rect class="{cls}" x="{_x(c, L) - 1.5:.1f}" y="{yy + 1}" width="3" height="{TRACK - 3}" rx="1"/>')
        yy = y0 + 2 * TRACK
        out.append(f'<text class="tick" x="{ML - 6}" y="{yy + 9}" text-anchor="end">SS</text>')
        ss = prot["ss"]
        p = 0
        while p < L:
            q = p
            while q < L and ss[q] == ss[p]:
                q += 1
            if ss[p] in "HE":
                cls = "helix" if ss[p] == "H" else "strand"
                out.append(f'<rect class="{cls}" x="{_x(p, L):.1f}" y="{yy + 2}" width="{max(_x(q - 1, L) - _x(p, L), 1.5):.1f}" height="{TRACK - 5}"/>')
            p = q
    out.append("</svg>")
    return "".join(out)


def main():
    s = json.loads((RESULTS / "hinges" / "summary.json").read_text())
    pooled = s["pooled"]
    rows = []
    for key in ("CATH", "fgsd λ=250", "fgsd λ=60"):
        for m, mlab in (("phipsi_cv", "φ/ψ circular variance"), ("tau_sd", "τ bond-angle SD"),
                        ("ca_dih_cv", "CA pseudo-dihedral circ. var."), ("ca_ang_sd", "CA pseudo-angle SD")):
            a, b = pooled.get(f"{key}|{m}|all"), pooled.get(f"{key}|{m}|loop")
            if not a:
                continue
            fmt = lambda r: (f'<td class="num">{r["Z"]:+.2f}</td><td class="num">{r["p_one_sided"]:.3f}</td>'
                             f'<td class="num">{r["n_positive"]}/{r["n_proteins"]}</td>') if r else '<td></td><td></td><td></td>'
            rows.append(f"<tr><td>{key}</td><td>{mlab}</td>{fmt(a)}{fmt(b)}</tr>")
    cards = []
    for acc, prot in s["proteins"].items():
        ncuts = {k: len(v) for k, v in prot["cuts"].items()}
        cards.append(f'''<section class="protein">
<h3>{html.escape(prot["name"])} <span class="muted">· {acc} · {prot["n_structures"]} structures · reference {prot["reference"]}</span></h3>
<p class="muted">Interior cuts: CATH {ncuts.get("CATH", 0)} · fgsd λ=250 {ncuts.get("fgsd λ=250", "–")} · fgsd λ=60 {ncuts.get("fgsd λ=60", "–")}{f' · fgsd representative {prot["fgsd_rep"]} ({prot["fgsd_rep_identity"]:.0%} identity)' if prot.get("fgsd_rep") else ' · no fgsd representative found'}</p>
<div class="scroll">{profile_svg(prot, "phipsi_cv", "φ/ψ circular variance across structures", 0.6, 0.2, True)}</div>
<div class="scroll">{profile_svg(prot, "tau_sd", "τ (N–CA–C) bond-angle SD across structures, degrees", 6, 2, False)}</div>
</section>''')
    page = f'''<title>Do Domains Bend at Their Boundaries?</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400&family=IBM+Plex+Sans+Condensed:wght@600&display=swap">
<style>
/* Layout: one column; each protein is a pair of full-width profile charts. */
:root{{--paper:#f6f7f8;--surface:#fff;--ink:#15191e;--ink-2:#4a525c;--ink-3:#6f7782;--rule:#dde1e6;--accent:#2a6fc4;
 --line:#2a78d6;--zone:#d9dde3;--c250:#eb6834;--c60:#1baf7a;--helix:#e87ba4;--strand:#eda100;
 --f-d:"IBM Plex Sans Condensed","Arial Narrow",sans-serif;--f-b:"IBM Plex Sans",system-ui,sans-serif;--f-m:"IBM Plex Mono",ui-monospace,monospace}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--accent:#6aa5ec;--line:#3987e5;--zone:#2e353d;--c250:#d95926;--c60:#199e70;--helix:#d55181;--strand:#c98500}}}}
:root[data-theme="dark"]{{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--accent:#6aa5ec;--line:#3987e5;--zone:#2e353d;--c250:#d95926;--c60:#199e70;--helix:#d55181;--strand:#c98500}}
body{{background:var(--paper);color:var(--ink);font-family:var(--f-b);font-size:15px;line-height:1.6;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:920px;margin:0 auto;padding-block:40px 80px;display:flex;flex-direction:column;gap:28px}}
h1,h2,h3{{font-family:var(--f-d);font-weight:600;margin:0;text-wrap:balance;line-height:1.2}} h1{{font-size:2.1rem}} h2{{font-size:1.35rem;border-top:1px solid var(--rule);padding-top:16px}} h3{{font-size:1.1rem}}
p,ul{{margin:0}} ul{{padding-left:1.2em;display:flex;flex-direction:column;gap:5px}} .prose{{max-width:70ch;display:flex;flex-direction:column;gap:10px}}
.muted{{color:var(--ink-3);font-size:.85rem;font-weight:400}} .lede{{color:var(--ink-2);font-size:1.05rem;max-width:68ch}}
.eyebrow{{font-family:var(--f-m);font-size:.78rem;color:var(--ink-3);letter-spacing:.05em;text-transform:uppercase}}
.panel{{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:16px 18px;display:flex;flex-direction:column;gap:8px}}
.scroll{{overflow-x:auto}} svg{{display:block;width:100%;min-width:640px;height:auto}}
table{{border-collapse:collapse;width:100%;min-width:640px;font-size:.84rem}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule)}}
th{{font-size:.7rem;letter-spacing:.05em;text-transform:uppercase;color:var(--ink-2)}} td.num{{text-align:right;font-family:var(--f-m);font-variant-numeric:tabular-nums}}
.protein{{display:flex;flex-direction:column;gap:6px;background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px 16px}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.82rem;color:var(--ink-2)}} .sw{{display:inline-block;width:14px;height:10px;border-radius:2px;margin-right:5px;vertical-align:middle}}
svg .grid{{stroke:var(--rule);stroke-width:1}} svg .tick{{fill:var(--ink-3);font-family:var(--f-m);font-size:10px}} svg .axlabel{{fill:var(--ink-2);font-size:11px;font-family:var(--f-b)}}
svg .line{{fill:none;stroke:var(--line);stroke-width:1.6;stroke-linejoin:round}} svg .zone{{fill:var(--zone)}}
svg .cut250{{fill:var(--c250)}} svg .cut60{{fill:var(--c60)}} svg .helix{{fill:var(--helix)}} svg .strand{{fill:var(--strand)}}
</style>
<div class="wrap">
<header style="display:flex;flex-direction:column;gap:10px">
<div class="eyebrow">free-group-structure-decomp · Part 2, step 1 · {len(s["proteins"])} proteins</div>
<h1>Do Domains Bend at Their Boundaries?</h1>
<p class="lede">If a domain boundary is where a protein flexes, the backbone there should vary more across many structures of the same protein than elsewhere. Tested on seven classic hinge proteins against two independent boundary sources: CATH domains and the fgsd whole-PDB decomposition, whose cuts are learned from other proteins.</p>
</header>
<div class="panel"><div class="eyebrow">Result</div>
<ul>
<li><strong>No robust boundary effect.</strong> After removing two artifacts (cuts at construct and fusion ends, which put boundary zones on always-variable termini, and a boundary set mapped from a 29%-identity homolog), no comparison survives correction for the 24 pooled tests (Bonferroni threshold p &lt; 0.002).</li>
<li><strong>Bond angle τ</strong> (the original measure) is higher at CATH boundaries across all residues (Z = +2.4, 4 of 4 proteins), but not against other loops (Z = +1.0). Boundaries are loops, and loops vary more: a loop effect, not a boundary effect.</li>
<li><strong>φ/ψ variability</strong> is weakly higher at fgsd λ=250 cuts against other loops (Z = +2.0), driven by calmodulin's central linker; at λ=60 the sign reverses.</li>
<li><strong>Why it's inconclusive rather than negative:</strong> 0–6 interior cuts per protein, CATH treats several classic hinge proteins as one domain, and most structures of each protein share one conformational state, so per-residue variance mostly measures loop and terminus noise rather than hinge motion.</li>
</ul></div>
<section><h2>Pooled tests</h2>
<p class="prose muted">Stouffer Z over proteins of the exact cyclic-shift null; one-sided p; how many proteins point the predicted way. "Loops only" compares boundary loops with other loops.</p>
<div class="scroll"><table><thead><tr><th>Boundaries</th><th>Measure</th><th class="num">Z, all</th><th class="num">p</th><th class="num">+</th><th class="num">Z, loops</th><th class="num">p</th><th class="num">+</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
</section>
<section><h2>Per-protein profiles</h2>
<div class="legend"><span><span class="sw" style="background:var(--line);height:3px"></span>variability along the sequence</span><span><span class="sw" style="background:var(--zone)"></span>CATH boundary zone (±3)</span><span><span class="sw" style="background:var(--c250)"></span>fgsd cut, λ=250</span><span><span class="sw" style="background:var(--c60)"></span>fgsd cut, λ=60</span><span><span class="sw" style="background:var(--helix)"></span>helix</span><span><span class="sw" style="background:var(--strand)"></span>strand</span></div>
{"".join(cards)}
</section>
<p class="muted">Data: results/hinges/summary.json (experiments/hinges/run.py). Positions in UniProt numbering; gaps are positions observed in too few structures. Values above the axis maximum are clipped.</p>
</div>'''
    out = ROOT / "reports" / "hinges.html"
    out.write_text(page)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
