"""All-atom energies of domain arrangements with a physical force field (OpenMM).

The elastic networks in fgsd.dynamics are anchored to the starting structure. Here the energy is
a standard force field (AMBER ff14SB) with an implicit-solvent model (generalised Born), so any arrangement of the domains can be scored on the same footing.

Two solvent models are used: native OBC2 for speed during minimisation, and GBn2 with
Debye–Hückel salt screening to rescore the minimised geometries.

Typical use: prepare one chain with `prepare_chain`, build a `RestrainedMinimizer`, then for each
arrangement hold the domain cores at target positions (harmonic restraints on backbone N, CA, C)
while side chains, hinges and loops relax, and read off the energy without the restraint term.
Energies are in kcal/mol; kT at 300 K is 0.6 kcal/mol.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np

KJ_PER_KCAL = 4.184
GROUPS = {"bonded": 0, "restraint": 1, "coulomb_lj": 2, "solvation": 3}   # force groups


def prepare_chain(cif: str | Path, ca_ref: np.ndarray, ph: float = 7.0, trim_to: np.ndarray | None = None,
                  max_gap: int = 12):
    """Load the polymer chain of an mmCIF file whose Cα atoms match `ca_ref`, strip ligands and
    water and any deposited hydrogens, replace non-standard residues, rebuild missing internal residues and atoms, add
    hydrogens. Missing terminal residues are not built. With `trim_to` (Cα coordinates), only the
    longest run of residues matching them (gaps of at most `max_gap` unmatched residues) is kept,
    removing tags and fusion partners.
    Returns (topology, positions in Å)."""
    from pdbfixer import PDBFixer
    text = gzip.open(cif, "rt").read() if str(cif).endswith(".gz") else Path(cif).read_text()
    fx = PDBFixer(pdbxfile=io.StringIO(text))
    pos = np.array(fx.positions.value_in_unit(_nm())) * 10
    keep = None
    for ch in fx.topology.chains():
        ca = [a.index for a in ch.atoms() if a.name == "CA"]
        if ca and np.min(np.linalg.norm(pos[ca][:, None] - ca_ref[None, :5], axis=2), axis=0).max() < 0.05:
            keep = ch.index
    if keep is None:
        raise ValueError(f"no chain in {cif} matches the reference Cα coordinates")
    fx.removeChains([c.index for c in fx.topology.chains() if c.index != keep])
    fx.removeHeterogens(keepWater=False)
    from openmm.app import Modeller, element
    hyd = [a for a in fx.topology.atoms() if a.element in (element.hydrogen, element.deuterium)]
    if hyd:                                  # neutron / NMR-refined entries: re-add uniformly
        md = Modeller(fx.topology, fx.positions)
        md.delete(hyd)
        fx.topology, fx.positions = md.topology, md.positions
    if trim_to is not None:
        pos = np.array(fx.positions.value_in_unit(_nm())) * 10
        res = list(fx.topology.residues())
        hit = np.sort(match_residues(fx.topology, pos, trim_to))
        hit = hit[hit >= 0]
        runs = np.split(hit, np.flatnonzero(np.diff(hit) > max_gap) + 1)   # stray matches in a fusion partner
        best = max(runs, key=len)
        lo, hi = best[0], best[-1]
        md = Modeller(fx.topology, fx.positions)
        md.delete([r for r in res if r.index < lo or r.index > hi])
        fx.topology, fx.positions = md.topology, md.positions
    fx.findNonstandardResidues()
    fx.replaceNonstandardResidues()
    fx.findMissingResidues()
    chain = list(fx.topology.chains())[0]
    n = len(list(chain.residues()))
    fx.missingResidues = {k: v for k, v in fx.missingResidues.items() if 0 < k[1] < n}
    fx.findMissingAtoms()
    fx.addMissingAtoms()
    fx.addMissingHydrogens(ph)
    return fx.topology, np.array(fx.positions.value_in_unit(_nm())) * 10


def debye_kappa(salt: float, dielectric: float = 78.5, temperature: float = 300.0) -> float:
    """Inverse Debye screening length (1/Å) for a 1:1 salt at `salt` molar; 0.15 M gives
    0.127 Å⁻¹, i.e. charges are screened over about 8 Å."""
    return 50.33355 * np.sqrt(salt / dielectric / temperature)


def _nm():
    from openmm import unit
    return unit.nanometer


def match_residues(topology, positions: np.ndarray, ca_ref: np.ndarray, tol: float = 0.05) -> np.ndarray:
    """For each reference Cα, the index of the topology residue whose Cα sits on it (−1 if none)."""
    ca = [(a.residue.index, a.index) for a in topology.atoms() if a.name == "CA"]
    xyz = positions[[i for _, i in ca]]
    out = np.full(len(ca_ref), -1)
    for k, p in enumerate(ca_ref):
        d = np.linalg.norm(xyz - p, axis=1)
        j = int(d.argmin())
        if d[j] < tol:
            out[k] = ca[j][0]
    return out


def backbone_atoms(topology, residues) -> np.ndarray:
    """Atom indices of backbone N, CA, C in the given topology residues."""
    want = set(int(r) for r in residues)
    return np.array([a.index for a in topology.atoms()
                     if a.residue.index in want and a.name in ("N", "CA", "C")], int)


def residue_atoms(topology, residues) -> np.ndarray:
    """All atom indices in the given topology residues."""
    want = set(int(r) for r in residues)
    return np.array([a.index for a in topology.atoms() if a.residue.index in want], int)


def build_system(topology, solvent: str = "obc2", cutoff: float = 12.0, salt: float = 0.15):
    """AMBER ff14SB system with implicit solvent, forces split into GROUPS.

    solvent="obc2": OpenMM's native GBSAOBCForce (OBC2 radii, with the default surface-area
    term, no salt); about 5× faster on CPU than the scripted models, used for minimisation.
    solvent="gbn2": the GBn2 model with Debye–Hückel salt screening at `salt` molar; used to
    rescore final geometries. `cutoff` in Å."""
    import openmm as mm
    from openmm import app, unit
    kw = dict(nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=cutoff / 10 * unit.nanometer,
              constraints=app.HBonds)
    if solvent == "gbn2":
        system = app.ForceField("amber14-all.xml", "implicit/gbn2.xml").createSystem(
            topology, implicitSolventKappa=debye_kappa(salt) / unit.angstrom, **kw)
    elif solvent == "obc2":
        ref = app.ForceField("amber14-all.xml", "implicit/obc2.xml").createSystem(topology, **kw)
        cg = next(f for f in ref.getForces() if type(f).__name__ == "CustomGBForce")
        system = app.ForceField("amber14-all.xml").createSystem(topology, **kw)
        gb = mm.GBSAOBCForce()
        gb.setNonbondedMethod(mm.GBSAOBCForce.CutoffNonPeriodic)
        gb.setCutoffDistance(cutoff / 10)
        for i in range(cg.getNumParticles()):
            q, offset_radius, scaled = cg.getParticleParameters(i)     # OBC2 offset is 0.009 nm
            gb.addParticle(q, offset_radius + 0.009, scaled / offset_radius)
        system.addForce(gb)
    else:
        raise ValueError(solvent)
    for f in system.getForces():
        name = type(f).__name__
        f.setForceGroup(GROUPS["coulomb_lj"] if name == "NonbondedForce" else
                        GROUPS["solvation"] if "GB" in name else GROUPS["bonded"])
    return system


def _energies(ctx) -> dict:
    out = {}
    for name, g in GROUPS.items():
        out[name] = ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy()._value / KJ_PER_KCAL
    out["total"] = out["bonded"] + out["coulomb_lj"] + out["solvation"]
    return out


class RestrainedMinimizer:
    """Energy-minimise one chain with chosen atoms held near target positions, then rescore.

    `restrained` are the atom indices that get a harmonic restraint of stiffness `k`
    (kcal/mol/Å²). Minimisation uses native OBC2 solvent; with `rescore` the minimised geometry
    is also scored in GBn2 with salt at `salt` molar (see `build_system`)."""

    def __init__(self, topology, restrained: np.ndarray, k: float = 5.0, salt: float = 0.15,
                 rescore: bool = True, threads: int = 1):
        import openmm as mm
        system = build_system(topology, "obc2")
        rest = mm.CustomExternalForce("0.5*kr*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        rest.addGlobalParameter("kr", k * KJ_PER_KCAL * 100)          # kcal/mol/Å² → kJ/mol/nm²
        for p in ("x0", "y0", "z0"):
            rest.addPerParticleParameter(p)
        self.restrained = np.asarray(restrained, int)
        for i in self.restrained:
            rest.addParticle(int(i), [0.0, 0.0, 0.0])
        rest.setForceGroup(GROUPS["restraint"])
        system.addForce(rest)
        self.rest = rest
        plat = mm.Platform.getPlatformByName("CPU")
        self.ctx = mm.Context(system, mm.VerletIntegrator(0.001), plat, {"Threads": str(threads)})
        self.score = None
        if rescore:
            self.score = mm.Context(build_system(topology, "gbn2", cutoff=20.0, salt=salt),
                                    mm.VerletIntegrator(0.001), plat, {"Threads": str(threads)})

    def minimise(self, positions: np.ndarray, targets: np.ndarray, tolerance: float = 10.0,
                 max_iterations: int = 0) -> dict:
        """Minimise from `positions` (Å, all atoms) with restrained atoms pulled towards
        `targets` (Å, one row per restrained atom). Returns energies (kcal/mol) by component
        and their total without the restraint (OBC2), the GBn2 + salt rescoring under keys
        prefixed "salt_", and the final positions (Å)."""
        import openmm as mm
        for k, (i, xyz) in enumerate(zip(self.restrained, targets)):
            self.rest.setParticleParameters(k, int(i), list(map(float, xyz / 10)))
        self.rest.updateParametersInContext(self.ctx)
        self.ctx.setPositions(positions / 10)
        mm.LocalEnergyMinimizer.minimize(self.ctx, tolerance, max_iterations)
        out = _energies(self.ctx)
        st = self.ctx.getState(getPositions=True)
        out["positions"] = np.array(st.getPositions(asNumpy=True)._value) * 10
        if self.score is not None:
            self.score.setPositions(out["positions"] / 10)
            out.update({f"salt_{k}": v for k, v in _energies(self.score).items() if k != "restraint"})
        return out
