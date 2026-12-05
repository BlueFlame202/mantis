"""HTML report for the zero-temperature hinge scan (reports/hinge-scan.html).

    micromamba run -n fgsd python -m experiments.hinge_scan.report
"""
from __future__ import annotations

import html
import json

import numpy as np

from ..paths import RESULTS, ROOT

CLIP = 60.0               # kcal/mol: colour scale saturates above this
ENERGY = "salt_total"     # GBn2 + 0.15 M salt rescoring of each minimised arrangement
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
        "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]   # blue 100 → 700
FAIL = 1e4               # kcal/mol above the scan's median: the minimiser could not separate overlapping atoms
CELL_W = 22
CELL_H = 26


def _num(v: float) -> str:
    return f"{0.0 if abs(v) < 1e-9 else v:g}"


def grid(d: dict, start: str) -> np.ndarray:
    """ΔE (kcal/mol, relative to the scan's minimum) on the (y, x) grid for one start."""
    xs, ys = d["x_grid"], d["y_grid"]
    E = np.full((len(ys), len(xs)), np.nan)
    for p in d["points"]:
        if p["start"] == start:
            E[ys.index(p["y"]), xs.index(p["x"])] = p[ENERGY]
    E[E - np.nanmedian(E) > FAIL] = np.nan                         # failed minimisations
    return E - np.nanmin(E)


def n_failed(d: dict, start: str) -> int:
    """Grid points whose minimisation failed (atoms left overlapping)."""
    return int(np.isnan(grid(d, start)).sum())


def roughness(d: dict, start: str) -> float:
    """Median |ΔE| between neighbouring grid points along x: the scan's point-to-point noise."""
    return float(np.nanmedian(np.abs(np.diff(grid(d, start), axis=1))))


def b_point(d: dict) -> tuple[float, float]:
    """Grid coordinates of B's arrangement (A's is always (0, 0))."""
    return (1.0, 0.0) if len(d["moving_domains"]) == 1 else (1.0, 1.0)


def local_minima(E: np.ndarray) -> list[tuple[int, int]]:
    """Grid cells lower than all their (up to 8) neighbours."""
    out = []
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            nb = E[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            if np.isfinite(E[i, j]) and E[i, j] <= np.nanmin(nb):
                out.append((i, j))
    return out


def near(d: dict, cell: tuple[int, int], target: tuple[float, float], tol: int = 1) -> bool:
    """Is a grid cell within `tol` grid steps of the target coordinates?"""
    xs, ys = d["x_grid"], d["y_grid"]
    tj = int(np.argmin(np.abs(np.array(xs) - target[0])))
    ti = int(np.argmin(np.abs(np.array(ys) - target[1])))
    return abs(cell[0] - ti) <= tol and abs(cell[1] - tj) <= tol


def summarise(d: dict) -> dict:
    """Per start: ΔE at A's and B's arrangement, the global minimum, and whether there is a
    local minimum near each observed arrangement."""
    out = {}
    xs, ys = d["x_grid"], d["y_grid"]
    for start in ("A", "B"):
        E = grid(d, start)
        mins = local_minima(E)
        ia, ja = ys.index(0.0), xs.index(0.0)
        bx, by = b_point(d)
        ib, jb = ys.index(by), xs.index(bx)
        gi, gj = np.unravel_index(np.nanargmin(E), E.shape)
        out[start] = {"dE_A": float(E[ia, ja]), "dE_B": float(E[ib, jb]),
                      "min_at": (xs[gj], ys[gi]),
                      "min_near_A": any(near(d, m, (0.0, 0.0)) for m in mins),
                      "min_near_B": any(near(d, m, (bx, by)) for m in mins),
                      "n_minima": len(mins)}
    return out


def heatmap(d: dict, start: str) -> str:
    E = grid(d, start)
    xs, ys = d["x_grid"], d["y_grid"]
    left, top, bottom = 46, 10, 40
    W = left + CELL_W * len(xs) + 10
    H = top + CELL_H * len(ys) + bottom
    two = len(d["moving_domains"]) > 1
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Energy over domain arrangements, '
           f'{html.escape(d["name"])}, starting from {start}">']
    for i, y in enumerate(ys):
        row = len(ys) - 1 - i                                       # y increases upwards
        for j, x in enumerate(xs):
            v = E[i, j]
            if not np.isfinite(v):
                out.append(f'<rect class="fail" x="{left + j * CELL_W}" y="{top + row * CELL_H}" width="{CELL_W - 2}" height="{CELL_H - 2}" rx="2">'
                           f'<title>minimisation failed (atoms left overlapping)</title></rect>')
                continue
            b = int(round((1 - min(v, CLIP) / CLIP) * (len(RAMP) - 1)))
            tip = (f"{'s₁' if two else 's'} = {x:g}, {'s₂' if two else 'φ'} = {y:g}{'' if two else '°'}: "
                   f"ΔE = {v:.0f} kcal/mol")
            out.append(f'<rect class="q{b}" x="{left + j * CELL_W}" y="{top + row * CELL_H}" '
                       f'width="{CELL_W - 2}" height="{CELL_H - 2}" rx="2"><title>{tip}</title></rect>')
    for lab, (px, py) in (("A", (0.0, 0.0)), ("B", b_point(d))):
        j = int(np.argmin(np.abs(np.array(xs) - px))); i = int(np.argmin(np.abs(np.array(ys) - py)))
        cx = left + j * CELL_W + (CELL_W - 2) / 2; cy = top + (len(ys) - 1 - i) * CELL_H + (CELL_H - 2) / 2
        out.append(f'<circle class="mark" cx="{cx}" cy="{cy}" r="8"/><text class="marklab" x="{cx}" y="{cy + 3.5}" text-anchor="middle">{lab}</text>')
    gi, gj = np.unravel_index(np.nanargmin(E), E.shape)
    cx = left + gj * CELL_W + (CELL_W - 2) / 2; cy = top + (len(ys) - 1 - gi) * CELL_H + (CELL_H - 2) / 2
    out.append(f'<rect class="minmark" x="{cx - 5}" y="{cy - 5}" width="10" height="10" transform="rotate(45 {cx} {cy})"><title>lowest energy in this scan</title></rect>')
    for j, x in enumerate(xs):
        if abs(x * 2 - round(x * 2)) < 1e-6:                        # label every 0.5
            out.append(f'<text class="tick" x="{left + j * CELL_W + CELL_W / 2 - 1}" y="{top + len(ys) * CELL_H + 12}" text-anchor="middle">{_num(x)}</text>')
    for i, y in enumerate(ys):
        if two and abs(y * 2 - round(y * 2)) > 1e-6:
            continue
        out.append(f'<text class="tick" x="{left - 6}" y="{top + (len(ys) - 1 - i) * CELL_H + CELL_H / 2 + 3}" text-anchor="end">{_num(y)}{"" if two else "°"}</text>')
    xl = "screw fraction of moving domain 1, s₁" if two else "fraction of the A→B screw, s"
    out.append(f'<text class="axl" x="{left + CELL_W * len(xs) / 2}" y="{H - 6}" text-anchor="middle">{xl}</text>')
    out.append("</svg>")
    return "".join(out)


def profile(d: dict) -> str:
    """ΔE along the observed path (φ = 0, or s₁ = s₂ for two moving domains), both starts."""
    xs, ys = d["x_grid"], d["y_grid"]
    two = len(d["moving_domains"]) > 1
    left, right, top, bottom, W, H = 46, 60, 12, 36, 520, 220
    ser = {}
    for start in ("A", "B"):
        E = grid(d, start)
        ser[start] = [E[ys.index(x), j] if two else E[ys.index(0.0), j] for j, x in enumerate(xs)]
    ymax = max(10.0, min(CLIP * 2, max(np.nanmax(v) for v in ser.values())))
    X = lambda x: left + (x - xs[0]) / (xs[-1] - xs[0]) * (W - left - right)
    Y = lambda v: top + (1 - min(v, ymax) / ymax) * (H - top - bottom)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Energy along the A to B path, {html.escape(d["name"])}">']
    for t in np.linspace(0, ymax, 5):
        out.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                   f'<text class="tick" x="{left - 6}" y="{Y(t) + 3:.1f}" text-anchor="end">{t:.0f}</text>')
    for xv, lab in ((0.0, "A"), (1.0, "B")):
        out.append(f'<line class="ref" x1="{X(xv):.1f}" x2="{X(xv):.1f}" y1="{top}" y2="{H - bottom}"/>'
                   f'<text class="tick" x="{X(xv):.1f}" y="{H - bottom + 12}" text-anchor="middle">{lab}</text>')
    for x in xs:
        if abs(x * 2 - round(x * 2)) < 1e-6 and x not in (0.0, 1.0):
            out.append(f'<text class="tick" x="{X(x):.1f}" y="{H - bottom + 12}" text-anchor="middle">{_num(x)}</text>')
    for start, cls in (("A", "s1"), ("B", "s2")):
        v = ser[start]
        pts = " ".join(f"{X(x):.1f},{Y(e):.1f}" for x, e in zip(xs, v) if np.isfinite(e))
        out.append(f'<polyline class="line {cls}" points="{pts}"/>')
        for x, e in zip(xs, v):
            if np.isfinite(e):
                out.append(f'<circle class="pt {cls}" cx="{X(x):.1f}" cy="{Y(e):.1f}" r="4"><title>from {start}, '
                           f'{"s₁ = s₂" if two else "s"} = {x:g}: ΔE = {e:.0f} kcal/mol</title></circle>')
        last = [(x, e) for x, e in zip(xs, v) if np.isfinite(e)][-1]
        out.append(f'<text class="dlab" x="{X(last[0]) + 8:.1f}" y="{Y(last[1]) + 4:.1f}">from {start}</text>')
    out.append(f'<text class="axl" x="{(left + W - right) / 2}" y="{H - 4}" text-anchor="middle">'
               f'{"both domains’ screw fraction (s₁ = s₂)" if two else "fraction of the A→B screw, s (φ = 0)"}</text>')
    out.append("</svg>")
    return "".join(out)


def verdict(s: dict) -> str:
    a, b = s["A"], s["B"]
    if a["min_near_B"] and b["min_near_B"]:
        return "B is a local minimum in both scans"
    if a["min_near_A"] and b["min_near_B"] and not a["min_near_B"]:
        return "each scan has a minimum only at its own start" + (" (B’s scan also near A)" if b["min_near_A"] else "")
    if a["min_near_B"] or b["min_near_B"]:
        return "B is a local minimum in one scan only (" + ("from A" if a["min_near_B"] else "from B") + ")"
    return "no minimum near B"


def main():
    files = sorted((RESULTS / "hinge_scan").glob("*.json"))
    data = [json.loads(f.read_text()) for f in files]
    rows, cards = [], []
    for d in data:
        s = summarise(d)
        two = len(d["moving_domains"]) > 1
        mov = "; ".join(f"{m['residues']} res, {m['angle']:.0f}°" for m in d["moving_domains"])
        rows.append(f'<tr><td>{html.escape(d["name"])}</td><td>{d["A"]} ↔ {d["B"]}</td><td>{mov}</td>'
                    f'<td class="num">{d["free_residues"]}</td>'
                    f'<td class="num">{s["A"]["dE_B"] - s["A"]["dE_A"]:+.0f}</td><td class="num">{s["B"]["dE_B"] - s["B"]["dE_A"]:+.0f}</td>'
                    f'<td class="num">{(roughness(d, "A") + roughness(d, "B")) / 2:.0f}</td><td>{verdict(s)}</td></tr>')
        ax_y = "tilt φ (°), vertical" if not two else "screw fraction of moving domain 2, s₂, vertical"
        dom_txt = " · ".join(
            [f"fixed: {d['fixed_domain']['residues']} residues"] +
            [f"moving {k + 1}: residues {', '.join(f'{a}–{b}' if a != b else str(a) for a, b in m['ranges'][:4])}"
             f"{'…' if len(m['ranges']) > 4 else ''} ({m['angle']:.0f}° screw)" for k, m in enumerate(d["moving_domains"])] +
            [f"free: {d['free_residues']}"])
        cards.append(f'''<section class="protein"><h3>{html.escape(d["name"])} <span class="muted">· {d["A"]} ↔ {d["B"]} · {verdict(s)}</span></h3>
<p class="muted small">{html.escape(dom_txt)}</p>
<div class="maps"><figure><figcaption>Starting from A’s atoms</figcaption><div class="scroll">{heatmap(d, "A")}</div></figure>
<figure><figcaption>Starting from B’s atoms</figcaption><div class="scroll">{heatmap(d, "B")}</div></figure></div>
<p class="muted small">Vertical axis: {ax_y}. ◆ = lowest energy in the scan. Grey cells: minimisation failed ({n_failed(d, "A")} from A, {n_failed(d, "B")} from B).</p>
<figure class="profile"><figcaption>Energy along the observed path <span class="muted">(values above the axis are drawn at the top)</span></figcaption><div class="scroll">{profile(d)}</div></figure>
</section>''')
    q_light = "".join(f"--q{i}:{c};" for i, c in enumerate(RAMP))
    q_dark = "".join(f"--q{i}:{c};" for i, c in enumerate(reversed(RAMP)))
    q_cls = "".join(f"svg .q{i}{{fill:var(--q{i})}}" for i in range(len(RAMP)))
    page = f'''<title>Domain Energy Landscapes</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400&family=IBM+Plex+Sans+Condensed:wght@600&display=swap">
<style>
:root{{--paper:#f6f7f8;--surface:#fff;--ink:#15191e;--ink-2:#4a525c;--ink-3:#6f7782;--rule:#dde1e6;--s1:#257de0;--s2:#f47230;{q_light}
 --f-d:"IBM Plex Sans Condensed","Arial Narrow",sans-serif;--f-b:"IBM Plex Sans",system-ui,sans-serif;--f-m:"IBM Plex Mono",ui-monospace,monospace}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--s1:#338ced;--s2:#e76624;{q_dark}}}}}
:root[data-theme="dark"]{{color-scheme:dark;--paper:#121518;--surface:#1a1e22;--ink:#eceef0;--ink-2:#b9c0c8;--ink-3:#8f98a2;--rule:#2c3238;--s1:#338ced;--s2:#e76624;{q_dark}}}
body{{background:var(--paper);color:var(--ink);font-family:var(--f-b);font-size:15px;line-height:1.6;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:960px;margin:0 auto;padding-block:40px 80px;display:flex;flex-direction:column;gap:26px}}
h1,h2,h3{{font-family:var(--f-d);font-weight:600;margin:0;line-height:1.2;text-wrap:balance}} h1{{font-size:2.1rem}} h2{{font-size:1.35rem;border-top:1px solid var(--rule);padding-top:16px}} h3{{font-size:1.08rem}}
p,ul{{margin:0}} ul{{padding-left:1.2em;display:flex;flex-direction:column;gap:6px}} .prose{{max-width:72ch;display:flex;flex-direction:column;gap:10px}}
.muted{{color:var(--ink-3);font-weight:400}} .small{{font-size:.85rem}} .lede{{color:var(--ink-2);font-size:1.05rem;max-width:70ch}}
.eyebrow{{font-family:var(--f-m);font-size:.78rem;color:var(--ink-3);letter-spacing:.05em;text-transform:uppercase}}
.panel,.protein{{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px 18px;display:flex;flex-direction:column;gap:10px}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}}
.maps{{display:flex;flex-wrap:wrap;gap:16px}} .maps figure{{flex:1 1 380px}} figure{{margin:0}} figcaption{{font-size:.82rem;color:var(--ink-2);font-weight:500}}
.scroll{{overflow-x:auto}} .profile svg{{max-width:620px}} svg{{display:block;width:100%;height:auto}} .maps svg{{min-width:360px}}
table{{border-collapse:collapse;width:100%;min-width:640px;font-size:.84rem}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule)}}
th{{font-size:.7rem;letter-spacing:.05em;text-transform:uppercase;color:var(--ink-2)}} td.num,th.num{{text-align:right;font-family:var(--f-m);font-variant-numeric:tabular-nums}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.82rem;color:var(--ink-2);align-items:center}}
.ramp{{display:inline-flex;height:10px;width:160px;border-radius:2px;overflow:hidden;vertical-align:middle;margin:0 6px}} .ramp span{{flex:1}}
{q_cls}
svg .tick{{fill:var(--ink-3);font-family:var(--f-m);font-size:10px}} svg .axl{{fill:var(--ink-2);font-size:11px}} svg .grid{{stroke:var(--rule)}} svg .ref{{stroke:var(--ink-3);stroke-dasharray:3 3}}
svg .mark{{fill:var(--surface);stroke:var(--ink);stroke-width:1.5}} svg .marklab{{fill:var(--ink);font-size:10px;font-weight:600}}
svg .fail{{fill:var(--rule)}} svg .minmark{{fill:var(--s2);stroke:var(--surface);stroke-width:2}}
svg .line{{fill:none;stroke-width:2}} svg .line.s1{{stroke:var(--s1)}} svg .line.s2{{stroke:var(--s2)}}
svg .pt{{stroke:var(--surface);stroke-width:2}} svg .pt.s1{{fill:var(--s1)}} svg .pt.s2{{fill:var(--s2)}} svg .dlab{{fill:var(--ink-2);font-size:11px}}
</style>
<div class="wrap">
<header style="display:flex;flex-direction:column;gap:10px">
<div class="eyebrow">free-group-structure-decomp · Part 2 · zero-temperature domain landscapes</div>
<h1>Domain Energy Landscapes</h1>
<p class="lede">Hold each domain rigid, place the domains in many arrangements along and around the path between the two observed states, let side chains and hinges relax in a physical force field, and read off the energy. If the protein’s second observed state sits in its own energy dip, a physical model can predict it; if the only dip is the starting structure, it can’t.</p>
</header>
<div class="panel" id="result"><div class="eyebrow">Result</div>
<ul id="findings">
<li><strong>Every scan prefers the structure it started from.</strong> With A’s atoms, all four proteins have an energy minimum near A and none near B. With B’s atoms, all four have one near B (and two, maltose-binding protein and T4 lysozyme, also have a shallow dip near A). Putting the domains in the <em>other</em> state’s arrangement costs 18–313 kcal/mol, against a thermal energy of 0.6 kcal/mol.</li>
<li><strong>That is memory of the crystal structure, not the energy landscape.</strong> Side chains and hinges are packed for the arrangement they were crystallised in, and minimisation only finds the nearest local minimum; it can’t repack. Neighbouring grid points a few degrees apart differ by a median 21–29 kcal/mol (table below). That noise is larger than any real energy difference between two states of a protein (a few kcal/mol).</li>
<li><strong>Comparing the two crystal structures directly is just as uninformative:</strong> relaxed B minus relaxed A ranges from −310 to +220 kcal/mol across the four proteins.</li>
<li><strong>So the zero-temperature scan can’t say whether B is a minimum.</strong> This doesn’t mean the physics says no. Single minimised all-atom structures are too rugged to compare. The answer needs thermal averaging (Langevin dynamics, so side chains repack as domains move) or a smoother, coarser energy function. Calmodulin was left out because its lobes change shape between the states.</li>
</ul></div>
<section><h2>Summary</h2>
<div class="scroll"><table><thead><tr><th>Protein</th><th>States (A ↔ B)</th><th>Moving domains</th><th class="num">Free res.</th><th class="num">E(B)−E(A) from A</th><th class="num">E(B)−E(A) from B</th><th class="num">Noise</th><th>Verdict</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="prose muted small">Energies in kcal/mol (kT at 300 K is 0.6), AMBER ff14SB with GBn2 implicit solvent and 0.15 M salt, after minimising side chains, hinges and loops with the domain cores held in place. A positive E(B)−E(A) means B’s arrangement costs more energy than A’s. Noise: median energy difference between neighbouring grid points (a few degrees apart), averaged over both scans. “Local minimum” means lower than all neighbouring grid points, within one grid step of the observed arrangement.</p>
</section>
<section><h2>Landscapes</h2>
<div class="legend"><span>ΔE above the scan’s minimum: 0<span class="ramp">{"".join(f'<span style="background:var(--q{i})"></span>' for i in reversed(range(len(RAMP))))}</span>≥ {CLIP:.0f} kcal/mol</span><span><span style="display:inline-block;width:10px;height:10px;background:var(--s1);border-radius:50%;margin-right:5px"></span>from A’s atoms</span><span><span style="display:inline-block;width:10px;height:10px;background:var(--s2);border-radius:50%;margin-right:5px"></span>from B’s atoms</span></div>
{"".join(cards)}
</section>
<section><h2>How to read this</h2><div class="grid2">
<div class="panel"><h3>Why two scans</h3><p class="small">Side chains are packed for the arrangement they were crystallised in. Scanning with A’s atoms favours A; scanning with B’s atoms favours B. A dip that appears in both scans is supported by the energy function, not by the packing.</p></div>
<div class="panel"><h3>Zero temperature</h3><p class="small">Each point is a minimised energy, not a free energy: no thermal motion and no entropy. Minima here are where a simulation at zero temperature would settle; at 300 K the protein spreads over everything within a few kT of them.</p></div>
<div class="panel"><h3>The path uses B</h3><p class="small">The scan axes come from the observed A→B motion, so this asks whether B is a minimum along a path we already know. Finding B without being told is the job of the dynamics that comes next.</p></div>
</div></section>
<p class="muted small">Data: results/hinge_scan/*.json (experiments/hinge_scan/run.py). Hover a cell or point for its value.</p>
</div>'''
    out = ROOT / "reports" / "hinge-scan.html"
    out.write_text(page)
    print(f"wrote {out}")
    for d in data:
        s = summarise(d)
        print(d["name"], {k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in s.items()})


if __name__ == "__main__":
    main()
