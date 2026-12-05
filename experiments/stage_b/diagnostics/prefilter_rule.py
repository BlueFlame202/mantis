"""Which Foldseek score predicts that iterated subtraction will find a rigid match?"""
import random
import numpy as np
from experiments.stage_b.run import load_set
from fgsd.align import Params, all_pairs
from sklearn.metrics import roc_auc_score


if __name__ == "__main__":

    chains, _ = load_set()
    names = {c.name for c in chains}
    cols = "query target evalue bits prob lddt alntmscore qtmscore ttmscore alnlen qlen tlen".split()
    best = {}
    for line in open("data/work_stage_b/full/ex_hits_full.tsv"):
        f = line.rstrip("\n").split("\t")
        q, t = f[0].removesuffix(".pdb"), f[1].removesuffix(".pdb")
        if q == t or q not in names or t not in names:
            continue
        k = tuple(sorted((q, t)))
        v = dict(zip(cols[2:], map(float, f[2:])))
        if k not in best or v["bits"] > best[k]["bits"]:
            best[k] = v
    keys = sorted(best)
    random.seed(3)
    sample = random.sample(keys, 4000)
    ms = all_pairs(chains, Params(), workers=16, pairs=sample)
    real = {tuple(sorted((m.a, m.b))) for m in ms}
    y = np.array([k in real for k in sample])
    print(f"{len(keys)} exhaustive pairs; sample {len(sample)}: {y.mean()*100:.1f}% have a rigid match")
    X = {c: np.array([best[k][c] for k in sample]) for c in cols[2:]}
    X["maxtm"] = np.maximum(X["qtmscore"], X["ttmscore"])
    X["neglogE"] = -np.log10(np.maximum(X["evalue"], 1e-300))
    for c in ["bits", "neglogE", "prob", "lddt", "alntmscore", "maxtm", "alnlen"]:
        print(f"  {c:10s} AUC {roc_auc_score(y, X[c]):.3f}")
    # keep-fraction needed for 90/95% recall with the best single score
    for c in ["bits", "maxtm", "lddt"]:
        v = X[c]; thr = np.sort(v[y])
        for rec in (0.9, 0.95):
            t = thr[int((1 - rec) * len(thr))]
            print(f"  {c:6s} >= {t:8.3f}: recall {rec:.0%} keeping {(v >= t).mean()*100:5.1f}% of exhaustive pairs")
