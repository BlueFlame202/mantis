"""Render every step of an fgsd trace to PNG files, without a window.

Useful for figures and as a smoke test of the viewer:

    micromamba run -n fgsd-viz pymol -cq pymol/render_trace.py -- traces/2SRCA_1GRIA out_folder [width height]

Writes one PNG per step (01_p1_1_align.png, …, NN_result.png) plus steps.txt with each step's
explanation. Exits with status 1 if the viewer fails to build its steps.
"""
import os
import sys

from pymol import cmd

# Inside a PyMOL-run script, __file__ points at PyMOL's own package; sys.argv[0] is this script.
here = os.path.dirname(os.path.abspath(sys.argv[0]))
args = [a for a in sys.argv[1:] if a != "--"]
if len(args) < 2:
    print(__doc__)
    cmd.quit(2)
trace, out = args[0], args[1]
width, height = (int(args[2]), int(args[3])) if len(args) >= 4 else (1200, 900)

viewer = os.path.join(here, "fgsd_pymol.py")
if not os.path.exists(viewer):
    print(f"render_trace: viewer not found at {viewer}")
    cmd.quit(1)
cmd.do(f"run {viewer}")
if "fgsd_load" not in cmd.keyword:
    print("render_trace: the viewer failed to load")
    cmd.quit(1)
cmd.do(f"fgsd_load {trace}, quiet=1")
scenes = cmd.get_scene_list()
if not scenes:
    print("render_trace: no steps were built")
    cmd.quit(1)
os.makedirs(out, exist_ok=True)
cmd.set("ray_trace_mode", 0)
cmd.set("ray_shadows", 0)
cmd.set("depth_cue", 0)
with open(os.path.join(out, "steps.txt"), "w") as fh:
    for i, key in enumerate(scenes, start=1):
        cmd.scene(key, "recall")
        cmd.png(os.path.join(out, f"{i:02d}_{key}.png"), width=width, height=height, dpi=150, ray=1)
        fh.write(f"{i:02d} {key}\n")
print(f"render_trace: wrote {len(scenes)} images to {out}")
cmd.quit(0)
