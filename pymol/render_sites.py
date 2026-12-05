"""Render identified functional sites against known annotations, without a window.

    micromamba run -n fgsd-viz pymol -cq pymol/render_sites.py -- reports/figures/sites.json [width height]

The spec comes from experiments.stage_b.site_figures. For each example chain, two PNGs are written
to <spec folder>/sites/: <n>_<chain>_overview.png (whole chain) and <n>_<chain>_closeup.png (the site
with catalytic residues labelled). If ImageMagick is installed they are also combined into
<spec folder>/sites_panel.png, one row per example.

Colours: protein light grey; identified site (the generator instance) blue cartoon; residues
within 4.5 A of a ligand green cartoon (blue where they are inside the site), with thin side chains
near the site in the close-up; M-CSA catalytic residues magenta sticks; ligands gold sticks. In the
close-up, protein more than 12 A from the site is faded. Residue numbers in labels are author numbers (the literature numbering, e.g. S195).
Exits with status 1 if a structure fails to load or nothing is rendered.
"""
import json
import os
import shutil
import subprocess
import sys

from pymol import cmd

COL = {"protein": "#d9dde2", "site": "#2a78d6", "catalytic": "#c2185b", "binding": "#1baf7a",
       "ligand": "#eda100"}
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
       "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
       "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

args = [a for a in sys.argv[1:] if a != "--"]
if not args:
    print(__doc__)
    cmd.quit(2)
spec_path = os.path.abspath(args[0])
width, height = (int(args[1]), int(args[2])) if len(args) >= 3 else (1000, 800)
spec = json.load(open(spec_path))
out = os.path.join(os.path.dirname(spec_path), "sites")
os.makedirs(out, exist_ok=True)

for k, v in COL.items():
    cmd.set_color("s_" + k, [int(v[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def resi(nums):
    """PyMOL selection for a list of residue numbers (empty selection if none)."""
    return "resi " + "+".join(str(n) for n in nums) if nums else "none"


cmd.set("auto_zoom", 0)
cmd.set("cif_use_auth", 0)          # resi = label_seq_id, chain = label_asym_id
cmd.bg_color("white")
cmd.set("ray_opaque_background", 1)
cmd.set("ray_shadows", 0)
cmd.set("depth_cue", 0)
cmd.set("antialias", 2)
cmd.set("cartoon_fancy_helices", 1)
cmd.set("cartoon_gap_cutoff", 0)     # no dashed lines where the close-up splits the chain
cmd.set("stick_radius", 0.22)
cmd.set("label_size", 21)
cmd.set("label_font_id", 7)
cmd.set("label_color", "black")
cmd.set("label_outline_color", "white")
cmd.set("float_labels", 1)
cmd.set("label_position", (0.6, 0.6, 6))

rendered = []
n = 0
for t in spec["targets"]:
    for ex in t["examples"]:
        n += 1
        stem = os.path.join(out, "%02d_%s" % (n, ex["chain"].replace(".", "")))
        cmd.delete("all")
        cmd.load(ex["cif"], "entry")
        cmd.create("prot", "entry and polymer.protein and chain %s and alt ''+A" % ex["asym"])
        if cmd.count_atoms("prot") == 0:
            print("render_sites: no atoms for " + ex["chain"])
            cmd.quit(1)
        lig_names = "+".join(ex["ligands"])
        if lig_names:
            cmd.create("lig", "entry and not polymer and resn %s and (byres (entry within 4.5 of prot))"
                       % lig_names)
        if "lig" not in cmd.get_names("objects"):
            cmd.select("lig", "none")      # no ligand: keep later selections valid
        cmd.delete("entry")
        cmd.dss("prot")
        cmd.hide("everything")
        b, e = ex["site"]
        cmd.select("site", "prot and resi %d-%d" % (b, e))
        cmd.select("bindres", "prot and %s" % resi(ex["binding"]))
        cmd.select("catres", "prot and %s" % resi([r["seq"] for r in ex["catalytic"]]))
        cmd.select("cat", "catres and not name N+C+O")
        # cartoon colour is set apart from atom colours, so catalytic atoms inside the site
        # don't repaint the site's cartoon; later rules win: protein, ligand contact, site
        cmd.show("cartoon", "prot")
        cmd.color("s_protein", "prot")
        cmd.set("cartoon_color", "s_protein", "prot")
        cmd.set("cartoon_color", "s_binding", "bindres")
        cmd.set("cartoon_color", "s_site", "site")
        cmd.set("cartoon_side_chain_helper", 1)
        # known catalytic residues: sticks with a CA sphere, always drawn
        cmd.show("sticks", "cat")
        cmd.show("spheres", "cat and name CA")
        cmd.set("sphere_scale", 0.3, "prot")
        cmd.color("s_catalytic", "cat and elem C")
        if cmd.count_atoms("lig"):
            cmd.show("sticks", "lig")
            cmd.color("s_ligand", "lig and elem C")
            cmd.color("orange", "lig and elem P")
        cmd.color("red", "(cat or lig or bindres) and elem O and not name O")
        cmd.color("blue", "(cat or lig or bindres) and elem N and not name N")
        cmd.color("yelloworange", "(cat or lig or bindres) and elem S")

        # overview: whole chain
        cmd.orient("prot")
        cmd.zoom("prot", 2)
        cmd.png(stem + "_overview.png", width=width, height=height, dpi=300, ray=1)

        # close-up: site, catalytic residues near it, and the ligand touching it
        focus = "site or (cat within 12 of site)"
        if cmd.count_atoms("lig"):
            focus += " or (lig within 6 of site)"
        cmd.select("focus", focus)
        # fade protein far from the focus; thin side chains for ligand contacts near the site
        cmd.create("far", "prot and not byres (prot within 12 of focus)")
        cmd.remove("prot and not byres (prot within 12 of focus)")
        cmd.show("cartoon", "far")
        cmd.set("cartoon_transparency", 0.75, "far")
        cmd.select("bindnear", "bindres and not name N+C+O and not catres and byres (bindres within 8 of site)")
        cmd.show("sticks", "bindnear")
        cmd.set_bond("stick_radius", 0.12, "bindnear")
        cmd.color("s_binding", "bindnear and elem C")
        cmd.orient("focus")
        cmd.zoom("focus", 7)
        # label each catalytic residue at its outermost side-chain atom, so neighbours separate
        for r in ex["catalytic"]:
            sel = "cat and resi %d" % r["seq"]
            if not cmd.count_atoms(sel):
                continue
            ca = cmd.get_coords(sel + " and name CA")
            atoms = cmd.get_model(sel).atom
            if ca is not None and len(atoms) > 1:
                d = lambda a: sum((a.coord[i] - ca[0][i]) ** 2 for i in range(3))
                tip = max(atoms, key=d).name
            else:
                tip = "CA"
            cmd.label("%s and name %s" % (sel, tip), '"%s%d"' % (ONE.get(r["name"], "X"), r["auth"]))
        # larger canvas: labels have a fixed pixel size, so neighbouring labels spread apart
        cmd.png(stem + "_closeup.png", width=int(width * 1.5), height=int(height * 1.5), dpi=300, ray=1)
        cmd.label("all", "")
        rendered.append((t, ex, stem))

if not rendered:
    print("render_sites: nothing rendered")
    cmd.quit(1)

magick = shutil.which("magick")
if magick:
    tiles = []
    for t, ex, stem in rendered:
        title = "%s  %s %d-%d" % (t["name"], ex["chain"], ex["site_auth"][0], ex["site_auth"][1])
        tiles += ["-label", title + "  overview", stem + "_overview.png",
                  "-label", title + "  close-up", stem + "_closeup.png"]
    panel = os.path.join(os.path.dirname(spec_path), "sites_panel.png")
    subprocess.run([magick, "montage", *tiles, "-tile", "2x", "-geometry", "1000x800+16+12",
                    "-pointsize", "28", "-background", "white", panel], check=True)
    print("render_sites: wrote " + panel)
print("render_sites: wrote %d examples to %s" % (len(rendered), out))
cmd.quit(0)
