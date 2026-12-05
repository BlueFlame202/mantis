"""Backbone geometry and sequence mapping."""
import numpy as np

from fgsd.rcsb import fetch_cif
from fgsd.structure import Chain, backbone_geometry, load_chain, map_to_reference

THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
         "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "W": "TRP"}


def _fake(seq):
    z = np.zeros((len(seq), 3))
    return Chain("t", [THREE[c] for c in seq], np.arange(1, len(seq) + 1), z, z, z)


def test_backbone_geometry_textbook_values():
    c = load_chain(fetch_cif("1UBQ"), "A", name="1UBQ.A")
    g = backbone_geometry(c)
    assert 108 < np.nanmean(g["tau"]) < 113                    # N-CA-C bond angle
    assert abs(np.nanmean(g["phi"][23:32]) + 62) < 8           # α-helix 23-34
    assert abs(np.nanmean(g["psi"][23:32]) + 42) < 8
    assert 40 < np.nanmean(g["ca_dihedral"][23:30]) < 60       # helical CA pseudo-dihedral ≈ 50°
    assert np.nanmean(g["psi"][1:6]) > 100                     # β-strand
    assert np.isnan(g["phi"][0]) and np.isnan(g["psi"][-1])    # undefined at the chain ends


def test_chain_break_leaves_nan():
    c = load_chain(fetch_cif("1UBQ"), "A", name="1UBQ.A")
    cut = c.subset(np.r_[0:30, 40:76])                         # remove residues 31-40
    g = backbone_geometry(cut)
    assert np.isnan(g["psi"][29]) and np.isnan(g["phi"][30])   # no angle spans the gap
    assert np.isnan(g["ca_dihedral"][28])


def test_map_to_reference_handles_indels_and_tags():
    ref = "ACDEFGHIKLM"
    pos, ident = map_to_reference(_fake("MMACDEFGHIKLM"), ref)     # N-terminal tag
    assert list(pos[:3]) == [-1, -1, 0] and ident == 1.0
    pos, _ = map_to_reference(_fake("ACDWEFGHIKLM"), ref)          # insertion
    assert pos[3] == -1 and pos[4] == 3
    pos, _ = map_to_reference(_fake("ACDFGHIKLM"), ref)            # deletion
    assert pos[3] == 4
