"""PyMOL viewer for iterated subtraction (fgsd).

Load in PyMOL with:    run /path/to/pymol/fgsd_pymol.py
Then:                  fgsd_load /path/to/traces/2SRCA_1GRIA
                       fgsd_next / fgsd_prev   (or PgDn / PgUp)   step through the process
                       fgsd_refine 1           animate pass 1's refinement
                       fgsd_help

A trace folder is written by `python -m fgsd.viz.trace A B` in the fgsd environment. This file
uses only PyMOL and the Python standard library, so it works in any PyMOL (open-source or
Incentive). If fgsd itself is importable from PyMOL's Python (the fgsd-viz environment), the
command `fgsd_trace 2SRC.A, 1GRI.A` computes a new trace live and loads it.

What is shown (chain B never moves; chain A is moved onto B by each pass's superposition):
  pK · align     US-align superposes the residues still left in both chains. Lines join
                 aligned residue pairs: green = coincide (CA < 2 Å and frames < 45°),
                 red = too far, pink = turned, yellow = coincides but in a run that's too short.
  pK · refined   the superposition is refit on the coinciding pairs; verdicts recomputed.
  pK · matched   the accepted pairs form part K (its own rigid transform), coloured on both
                 chains. Residues matched in earlier passes are drawn as a thin grey ribbon:
                 they've been subtracted and take no further part.
  result         A beside B, coloured by part; A∖B and B∖A in the base colours.
"""
from __future__ import annotations

import json
import os

from pymol import cgo, cmd

PART = ["0x2a78d6", "0xeb6834", "0x1baf7a", "0xeda100", "0xe87ba4", "0x6250d6"]
COLORS = {
    "fgsd_a": (0.88, 0.76, 0.52),        # chain A, not (yet) matched (sand)
    "fgsd_b": (0.66, 0.66, 0.70),        # chain B, not (yet) matched (neutral grey)
    "fgsd_gone": (0.86, 0.86, 0.86),     # subtracted in an earlier pass (pale, thin ribbon)
}
VERDICT = {"ok": (0.11, 0.69, 0.48), "far": (0.89, 0.29, 0.28), "turned": (0.84, 0.32, 0.51),
           "short": (0.93, 0.63, 0.0)}
FAR_LINE_MAX = 10.0                      # don't draw 'far' lines longer than this (Å): clutter

_state = {"dir": None, "trace": None, "scenes": []}


# --------------------------------------------------------------------------- helpers

def _resi(positions) -> str:
    """0-based positions -> PyMOL resi string of 1-based numbers with ranges, e.g. '1-5+9'."""
    nums = sorted(int(p) + 1 for p in positions)
    if not nums:
        return "none"
    out, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = n
    out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return "+".join(out)


def _sel(obj: str, positions) -> str:
    return f"{obj} and resi {_resi(positions)}" if len(positions) else "none"


def _matrix(R, t):
    return [R[0][0], R[0][1], R[0][2], t[0],
            R[1][0], R[1][1], R[1][2], t[1],
            R[2][0], R[2][1], R[2][2], t[2],
            0.0, 0.0, 0.0, 1.0]


def _apply(R, t, x):
    return [sum(R[r][c] * x[c] for c in range(3)) + t[r] for r in range(3)]


def _lines(name: str, tr: dict, pairs: list, R, t, radius: float = 0.22):
    """CGO cylinders from transformed A CA to B CA, coloured by verdict."""
    obj = []
    ca_a, ca_b = tr["A"]["ca"], tr["B"]["ca"]
    for p in pairs:
        if p["verdict"] == "far" and p["d"] > FAR_LINE_MAX:
            continue
        a = _apply(R, t, ca_a[p["i"]])
        b = ca_b[p["j"]]
        r, g, bl = VERDICT[p["verdict"]]
        obj += [cgo.CYLINDER, *a, *b, radius, r, g, bl, r, g, bl]
    if obj:
        cmd.load_cgo(obj, name)
    return bool(obj)


def _base_look(obj: str, color: str):
    cmd.hide("everything", obj)
    cmd.show("cartoon", obj)
    cmd.color(color, obj)


def _subtracted(obj: str, positions):
    """Residues removed in earlier passes: thin grey ribbon instead of cartoon."""
    if not len(positions):
        return
    s = _sel(obj, positions)
    cmd.hide("cartoon", s)
    cmd.show("ribbon", s)
    cmd.color("fgsd_gone", s)


_ASCII = {"·": "-", "×": "x", "Å": "A", "∩": " and ", "∖": " minus ", "≥": ">=", "≤": "<=", "→": "->", "°": " deg"}


def _ascii(text: str) -> str:
    """Scene messages must be ASCII: PyMOL 3.1 corrupts its heap when recalling a scene whose
    message holds several multi-byte UTF-8 characters (it crashes later, often at exit)."""
    for a, b in _ASCII.items():
        text = text.replace(a, b)
    return text.encode("ascii", "replace").decode("ascii")


def _store(key: str, message: str, view=None):
    if view is not None:
        cmd.set_view(view)
    cmd.scene(key, "store", message=_ascii(message))
    _state["scenes"].append((key, message))


# --------------------------------------------------------------------------- building

def fgsd_load(path, quiet=0):
    """
DESCRIPTION
    Load an fgsd subtraction trace folder (trace.json, A.pdb, B.pdb) and build one scene per
    step. Step with fgsd_next / fgsd_prev or PgDn / PgUp.

USAGE
    fgsd_load path
    """
    path = os.path.expanduser(str(path))
    with open(os.path.join(path, "trace.json")) as fh:
        tr = json.load(fh)
    _state.update(dir=path, trace=tr, scenes=[], pos=0)
    _drop_animations()
    for name in cmd.get_names("all"):
        if name.startswith("fgsd_"):
            cmd.delete(name)
    cmd.scene("*", "clear")
    for k, rgb in COLORS.items():
        cmd.set_color(k, list(rgb))
    for i, hexc in enumerate(PART, start=1):
        v = int(hexc, 16)
        cmd.set_color(f"fgsd_part{i}", [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255])
    cmd.set("cartoon_transparency", 0)
    cmd.set("ribbon_width", 1.5)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("ray_opaque_background", 0)
    cmd.bg_color("white")
    auto_zoom = cmd.get("auto_zoom")
    cmd.set("auto_zoom", 0)        # creating objects must not move the camera between stored steps

    cmd.load(os.path.join(path, tr["B"]["file"]), "fgsd_B")
    cmd.load(os.path.join(path, tr["A"]["file"]), "fgsd_A_src")
    cmd.disable("fgsd_A_src")
    cmd.dss("fgsd_B or fgsd_A_src")
    _base_look("fgsd_B", "fgsd_b")
    nA, nB = tr["A"]["name"], tr["B"]["name"]

    gone_a, gone_b, part_of_a, part_of_b = [], [], {}, {}
    passes = [x for x in tr["passes"] if "align" in x]
    objects = []
    for x in passes:
        k = x["k"]
        al = x["align"]
        a_align, a_fin = f"fgsd_A_{k}_align", f"fgsd_A_{k}"
        cmd.create(a_align, "fgsd_A_src")
        cmd.transform_object(a_align, _matrix(al["R"], al["t"]), homogenous=1)
        objects.append(a_align)
        _lines(f"fgsd_lines_{k}_align", tr, al["pairs"], al["R"], al["t"])
        if "refined" in x:
            rf = x["refined"]
            cmd.create(a_fin, "fgsd_A_src")
            cmd.transform_object(a_fin, _matrix(rf["R"], rf["t"]), homogenous=1)
            objects.append(a_fin)
            _lines(f"fgsd_lines_{k}", tr, rf["pairs"], rf["R"], rf["t"])
            # The refinement animation (a multi-state object) is built on demand by fgsd_refine,
            # so the stored steps stay simple and the movie state never leaks into them.

    # one camera for every step, framed on B (B never moves, and every match lands on it);
    # the margin keeps the parts of A that overhang B in view
    cmd.orient("fgsd_B")
    cmd.zoom("fgsd_B", buffer=8)
    base_view = cmd.get_view()

    for x in passes:
        k = x["k"]
        al = x["align"]
        a_align, a_fin = f"fgsd_A_{k}_align", f"fgsd_A_{k}"

        def stage(a_obj, lines_obj, highlight):
            for o in cmd.get_names("objects"):
                if o.startswith("fgsd_"):
                    cmd.disable(o)
            cmd.enable("fgsd_B")
            cmd.enable(a_obj)
            if lines_obj and lines_obj in cmd.get_names("objects"):
                cmd.enable(lines_obj)
            _base_look("fgsd_B", "fgsd_b")
            _base_look(a_obj, "fgsd_a")
            _subtracted("fgsd_B", gone_b)
            _subtracted(a_obj, gone_a)
            if highlight:
                col = f"fgsd_part{(k - 1) % len(PART) + 1}"
                cmd.color(col, _sel("fgsd_B", highlight[1]))
                cmd.color(col, _sel(a_obj, highlight[0]))

        n_al = al["n_aligned"]
        rem = f"{len(x['remaining_a'])} of {tr['A']['n_res']} residues of A and {len(x['remaining_b'])} of {tr['B']['n_res']} of B are left"
        stage(a_align, f"fgsd_lines_{k}_align", None)
        _store(f"p{k}_1_align", view=base_view, message=f"Pass {k} · align: {rem}. US-align superposes them and aligns {n_al} pairs. "
                                f"Lines: green coincide, red too far, pink turned, yellow short run.")
        if "refined" in x:
            c = x["refined"]["counts"]
            stage(a_fin, f"fgsd_lines_{k}", None)
            _store(f"p{k}_2_refined", view=base_view, message=f"Pass {k} · refined: superposition refit {len(x.get('refine', []))}× on coinciding pairs. "
                                      f"Coincide {c['ok']}, too far {c['far']}, turned {c['turned']}, short run {c['short']}.")
        if x.get("accepted"):
            m = x["match"]
            stage(a_fin, None, (m["idx_a"], m["idx_b"]))
            _store(f"p{k}_3_matched", view=base_view, message=f"Pass {k} · matched: {m['n']} residues coincide (RMSD {m['rmsd']} Å) and form part {k}, "
                                      f"with its own rigid transform. They are subtracted from both chains before the next pass.")
            gone_a += m["idx_a"]; gone_b += m["idx_b"]
            for i in m["idx_a"]:
                part_of_a[i] = k
            for j in m["idx_b"]:
                part_of_b[j] = k
        else:
            stage(a_fin if "refined" in x else a_align, None, None)
            _store(f"p{k}_3_stop", view=base_view, message=f"Pass {k} · stop: {x.get('stop', tr['stop'])}. Subtraction ends here.")

    # result: A placed beside B (pass-1 frame if available), both coloured by part
    first = next((x for x in passes if x.get("accepted")), passes[0] if passes else None)
    cmd.create("fgsd_A_side", "fgsd_A_src")
    if first is not None:
        R, t = (first["match"]["R"], first["match"]["t"]) if first.get("accepted") else (first["align"]["R"], first["align"]["t"])
        cmd.transform_object("fgsd_A_side", _matrix(R, t), homogenous=1)
    (bmin, bmax) = cmd.get_extent("fgsd_B")
    (amin, amax) = cmd.get_extent("fgsd_A_side")
    shift = (bmax[0] - amin[0]) + 12.0
    cmd.translate([shift, 0, 0], "fgsd_A_side", camera=0)
    for o in cmd.get_names("objects"):
        if o.startswith("fgsd_"):
            cmd.disable(o)
    cmd.enable("fgsd_B"); cmd.enable("fgsd_A_side")
    _base_look("fgsd_B", "fgsd_b")
    _base_look("fgsd_A_side", "fgsd_a")
    for kk in sorted(set(part_of_a.values())):
        col = f"fgsd_part{(kk - 1) % len(PART) + 1}"
        cmd.color(col, _sel("fgsd_A_side", [i for i, v in part_of_a.items() if v == kk]))
        cmd.color(col, _sel("fgsd_B", [j for j, v in part_of_b.items() if v == kk]))
    view = cmd.get_view()
    cmd.orient("fgsd_B or fgsd_A_side")
    n_parts = len(set(part_of_a.values()))
    _store("result", f"Result: {n_parts} shared part(s) A∩B (same colour in both). "
                     f"{len(tr['a_only'])} residues are A∖B ({nA}, sand) and {len(tr['b_only'])} are B∖A ({nB}, blue-grey). "
                     f"Left: {nB} · right: {nA}.")
    cmd.set_view(view)
    cmd.set("auto_zoom", auto_zoom)
    cmd.scene(_state["scenes"][0][0], "recall")
    if not int(quiet):
        print(_summary())
        print("Step with fgsd_next / fgsd_prev (or PgDn / PgUp); fgsd_scenes lists them; fgsd_refine K animates pass K.")


def _summary() -> str:
    tr = _state["trace"]
    if not tr:
        return "No trace loaded. Use fgsd_load <folder>."
    lines = [f"fgsd: {tr['A']['name']} ({tr['A']['n_res']} res) vs {tr['B']['name']} ({tr['B']['n_res']} res)"]
    for x in tr["passes"]:
        if x.get("accepted"):
            lines.append(f"  pass {x['k']}: part of {x['match']['n']} residues, RMSD {x['match']['rmsd']} Å")
        elif "align" in x:
            lines.append(f"  pass {x['k']}: stop ({x.get('stop')})")
    lines.append(f"  A only {len(tr['a_only'])}, B only {len(tr['b_only'])} residues")
    return "\n".join(lines)


# --------------------------------------------------------------------------- navigation

def _drop_animations():
    for o in cmd.get_names("objects"):
        if o.startswith("fgsd_A_") and o.endswith("_refine"):
            cmd.delete(o)
    cmd.mset("")


def _go(i: int):
    _drop_animations()
    sc = _state["scenes"]
    if not sc:
        print("No trace loaded. Use fgsd_load <folder>.")
        return
    i %= len(sc)
    _state["pos"] = i
    key, msg = sc[i]
    cmd.scene(key, "recall")
    print(f"[{i + 1}/{len(sc)}] {key}: {msg}")


def fgsd_next():
    """Go to the next step (scene)."""
    _go(_state.get("pos", 0) + 1)


def fgsd_prev():
    """Go to the previous step (scene)."""
    _go(_state.get("pos", 0) - 1)


def fgsd_go(step):
    """
DESCRIPTION
    Go to a step by number (1-based) or scene name, e.g. fgsd_go 3 or fgsd_go p2_3_matched.
    """
    sc = _state["scenes"]
    s = str(step)
    if s.isdigit():
        _go(int(s) - 1)
        return
    for i, (k, _) in enumerate(sc):
        if k == s:
            _go(i)
            return
    print(f"No step {s}. Steps: " + ", ".join(k for k, _ in sc))


def fgsd_scenes():
    """List all steps with their explanations."""
    for i, (k, m) in enumerate(_state["scenes"], start=1):
        print(f"{i:2d}. {k}: {m}")


def fgsd_refine(k=1, fps=2):
    """
DESCRIPTION
    Animate pass K's refinement: chain A starts at US-align's superposition and moves through
    each refit onto the coinciding residues. Uses the movie controls (play/stop).

USAGE
    fgsd_refine [k [, fps]]
    """
    tr = _state["trace"]
    x = next((p for p in (tr or {}).get("passes", []) if p["k"] == int(k) and "refined" in p), None)
    if x is None:
        print(f"Pass {k} has no refinement to show.")
        return
    _drop_animations()
    obj = f"fgsd_A_{int(k)}_refine"
    for s, step in enumerate([x["align"]] + x.get("refine", []), start=1):
        cmd.create(obj, "fgsd_A_src", 1, s)
        cmd.transform_object(obj, _matrix(step["R"], step["t"]), state=s, homogenous=1)
    for o in cmd.get_names("objects"):
        if o.startswith("fgsd_"):
            cmd.disable(o)
    cmd.enable("fgsd_B"); cmd.enable(obj)
    if f"fgsd_lines_{int(k)}" in cmd.get_names("objects"):
        cmd.enable(f"fgsd_lines_{int(k)}")
    _base_look("fgsd_B", "fgsd_b"); _base_look(obj, "fgsd_a")
    n = cmd.count_states(obj)
    cmd.mset(f"1 -{n}")
    cmd.set("movie_fps", float(fps))
    cmd.frame(1)
    try:
        from pymol import invocation
        headless = bool(invocation.options.no_gui)
    except Exception:
        headless = False
    if not headless:
        cmd.mplay()
    print(f"Pass {k}: {n} states (1 = US-align, then each refit). Stop with 'mstop'; step with the arrow keys; "
          "fgsd_next returns to the steps.")


def fgsd_help():
    """Show the fgsd commands."""
    print(__doc__)


def fgsd_trace(a, b, out=None):
    """
DESCRIPTION
    Live mode: compute a subtraction trace with fgsd and load it. Needs fgsd importable from
    PyMOL's Python (the fgsd-viz environment). Chains are PDB.CHAIN with author chain ids.

USAGE
    fgsd_trace 2SRC.A, 1GRI.A [, out_folder]
    """
    try:
        from fgsd.viz.trace import describe, load_spec, save
    except ImportError:
        print("fgsd is not importable from this PyMOL. Compute the trace in the fgsd environment:\n"
              f"  python -m fgsd.viz.trace {a} {b}\nthen: fgsd_load <folder>")
        return
    from pathlib import Path
    A, B = load_spec(str(a)), load_spec(str(b))
    folder = Path(out) if out else Path.cwd() / "traces" / f"{A.name}_{B.name}".replace(".", "")
    tr = save(A, B, folder)
    print(describe(tr))
    fgsd_load(str(folder), quiet=1)
    print(_summary())


for _f in (fgsd_load, fgsd_next, fgsd_prev, fgsd_go, fgsd_scenes, fgsd_refine, fgsd_help, fgsd_trace):
    cmd.extend(_f.__name__, _f)
cmd.auto_arg[0]["fgsd_load"] = [cmd.Shortcut([]), "folder", ""]
print("fgsd viewer loaded: fgsd_load <trace folder> (or fgsd_trace 2SRC.A, 1GRI.A); fgsd_help for more.")
