"""Sensitivity of the pilot result to the untested thresholds (CA tolerance, minimum match,
link coverage). Ground truth = CATH domains; λ is chosen by MDL in each setting."""
import json, itertools
from fgsd.rcsb import CIF_DIR
from fgsd.structure import load_chain

from ..paths import RESULTS
from .chains import ANN_FILE, PILOT
from fgsd.align import Params, all_pairs
from fgsd.decompose import decompose, simplify
from fgsd.evaluate import evaluate
from fgsd.mdl import select_lambda


if __name__ == "__main__":

    ann = json.loads(ANN_FILE.read_text())
    chains = [load_chain(CIF_DIR / f"{i.split('.')[0]}.cif", i.split(".")[1], name=i) for i in PILOT]
    rows = []
    print(f"{'CA Å':>5} {'minM':>5} {'cover':>5} | {'matches':>7} {'λ':>5} {'gens':>5} {'shared':>6} {'ARI':>5} {'rand':>5} {'minPur':>6} {'4 domains found':>16}")
    cache = {}
    for ca, mm, cov in itertools.product([1.5, 2.0, 2.5, 3.0], [15, 25, 40], [0.5, 0.7]):
        if (ca, mm) not in cache:
            cache[(ca, mm)] = all_pairs(chains, Params(ca_cut=ca, min_match=mm), workers=16)
        ms = cache[(ca, mm)]
        lam, _ = select_lambda(chains, ms, cover=cov, workers=16)
        d = simplify(decompose(chains, ms, lam=lam, cover=cov, workers=16))
        r = evaluate(chains, d, ann, n_random=200)
        gens = r["generators"].values()
        labels = {v["label"].split(";")[0][:12] for v in gens if v["n"] >= 5 and v["purity"] >= 0.9}
        found = sum(any(k in l for l in labels) for k in ("SH3", "SH2", "Phosphoryla", "Transferase"))
        minp = min((v["purity"] for v in gens), default=float("nan"))
        rows.append(dict(ca=ca, min_match=mm, cover=cov, matches=len(ms), lam=lam, gens=r["n_generators"],
                         shared=r["n_shared_generators"], ari=r["mean_ari"], rand=r["random_mean_ari"],
                         min_purity=minp, domains_found=found))
        print(f"{ca:5.1f} {mm:5d} {cov:5.1f} | {len(ms):7d} {lam:5g} {r['n_generators']:5d} {r['n_shared_generators']:6d} "
              f"{r['mean_ari']:5.2f} {r['random_mean_ari']:5.2f} {minp:6.2f} {found:>13d}/4", flush=True)
    json.dump(rows, open(RESULTS / "sweep_pilot.json", "w"), indent=1)
