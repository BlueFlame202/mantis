"""Render pilot chains in 3D, coloured by CATH domain and by generator, without a window.

    micromamba run -n fgsd-viz pymol -cq pymol/render_domains.py -- reports/figures/structures_report.json [width height]

The spec comes from experiments.pilot.figures. For each chain, two PNGs with the same view are
written to <spec folder>/structures_<source>/: <id>_cath.png and <id>_generators.png. If ImageMagick
is installed, they are combined into one panel, <spec folder>/structures_<source>.png (left column
CATH, right column generators). Residues outside every range (linkers, unannotated ends) are very
light grey; private generators are the darker grey from Figure 1. The view frames the CATH-annotated
residues. Exits with status 1 if a structure fails to load or nothing is rendered.
"""
import json
import os
import shutil
import subprocess
import sys

from pymol import cmd

UNCOVERED = "#eeeeee"

args = [a for a in sys.argv[1:] if a != "--"]
if not args:
    print(__doc__)
    cmd.quit(2)
spec_path = os.path.abspath(args[0])
width, height = (int(args[1]), int(args[2])) if len(args) >= 3 else (900, 750)
spec = json.load(open(spec_path))
tag = os.path.splitext(os.path.basename(spec_path))[0]          # structures_report
out = os.path.join(os.path.dirname(spec_path), tag)
os.makedirs(out, exist_ok=True)


def color_name(hexcode):
    """Register a hex colour with PyMOL and return its name."""
    name = "c_" + hexcode.lstrip("#").lower()
    cmd.set_color(name, [int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return name


def paint(obj, ranges):
    cmd.color(color_name(UNCOVERED), obj)
    for b, e, hexcode, _ in ranges:
        cmd.color(color_name(hexcode), f"{obj} and resi {b}-{e}")


cmd.set("auto_zoom", 0)
cmd.set("cif_use_auth", 0)          # resi = label_seq_id, chain = label_asym_id (CATH numbering)
cmd.bg_color("white")
cmd.set("ray_opaque_background", 1)
cmd.set("ray_shadows", 0)
cmd.set("depth_cue", 0)
cmd.set("cartoon_transparency", 0)
cmd.set("antialias", 2)
cmd.set("cartoon_fancy_helices", 1)

rows = []
for ch in spec["chains"]:
    cid = ch["id"].replace(".", "")
    cmd.delete("all")
    cmd.load(ch["cif"], "prot")
    cmd.remove(f"not (polymer.protein and chain {ch['asym']})")
    cmd.remove("not alt ''+A")
    if cmd.count_atoms("prot") == 0:
        print(f"render_domains: no atoms for {ch['id']}")
        cmd.quit(1)
    cmd.dss("prot")
    cmd.hide("everything")
    cmd.show("cartoon", "prot")
    # frame the CATH-annotated residues, so disordered tails don't shrink the protein
    core = "prot and (" + " or ".join(f"resi {b}-{e}" for b, e, _, _ in ch["cath"]) + ")"
    cmd.orient(core)
    cmd.zoom(core, 3)
    files = []
    for kind in ("cath", "generators"):
        paint("prot", ch[kind])
        f = os.path.join(out, f"{cid}_{kind}.png")
        cmd.png(f, width=width, height=height, dpi=300, ray=1)
        files.append(f)
    rows.append((ch, files))

if not rows:
    print("render_domains: nothing rendered")
    cmd.quit(1)

magick = shutil.which("magick")
if magick:
    tiles = []
    for ch, (fc, fg) in rows:
        tiles += ["-label", f"{ch['label']} {ch['id']}  CATH", fc,
                  "-label", f"{ch['label']} {ch['id']}  generators", fg]
    panel = os.path.join(os.path.dirname(spec_path), tag + ".png")
    subprocess.run([magick, "montage", *tiles, "-tile", "2x", "-geometry", "+16+12",
                    "-pointsize", "30", "-background", "white", panel], check=True)
    print("render_domains: wrote " + panel)
print("render_domains: wrote %d chains to %s" % (len(rows), out))
cmd.quit(0)
