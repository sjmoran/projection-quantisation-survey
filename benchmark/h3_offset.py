#!/usr/bin/env python3
"""H3 operationalisation: how off-centre is each embedder?  For each embedder (documents of the scifact
corpus, from the BitBudget cache) report the fraction of coordinates whose sign is the same for >95% of
documents ("near-constant sign") and the mean of |mu_d|/sigma_d.  The sign statistic is computed from the scifact
documents only; it is paired in the paper with the gain, the three-corpus mean of unrounded retention (% of float nDCG@10) of a mean
threshold minus a zero threshold, read from benchmark/generality_cards/card_*.json."""
import glob, os, sys, json
import numpy as np
CACHE = os.path.expanduser("~/.cache/bitbudget")
# gain = three-corpus mean of unrounded retention (% of float nDCG@10), binary-mean minus binary, from generality_cards/
HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["openai-3-large", "openai-3-small", "mxbai", "bge-base", "gte-base", "minilm", "e5-base"]
RET = {}
for name in NAMES:
    agg = {r["method"]: r["pct_float"] for r in json.load(open(os.path.join(HERE, "generality_cards", f"card_{name}.json")))["aggregate"]}
    RET[name] = (agg["binary"], agg["binary-mean"])
rows = []
for name, (z0, zm) in RET.items():
    f = os.path.join(CACHE, f"emb_{name}_scifact.npz")
    X = np.load(f)["demb"].astype(np.float32)
    pos = (X > 0).mean(0)
    const = float(((pos > 0.95) | (pos < 0.05)).mean())
    off = float(np.mean(np.abs(X.mean(0)) / (X.std(0) + 1e-9)))
    rows.append((name, const, off, zm - z0))
    print(f"{name:16s} near-constant-sign coords {const:5.1%}  mean|mu|/sigma {off:5.2f}  mean-threshold gain {zm - z0:+.1f} pts")
from scipy.stats import spearmanr
c = [r[1] for r in rows]; g = [r[3] for r in rows]; o = [r[2] for r in rows]
print("Spearman(near-constant, gain) = %.2f ; Spearman(|mu|/sigma, gain) = %.2f (n=7)" % (spearmanr(c, g)[0], spearmanr(o, g)[0]))
json.dump([dict(embedder=r[0], near_constant=r[1], offset=r[2], gain=r[3]) for r in rows], open(os.path.join(os.path.dirname(__file__), "results", "pqo", "h3_offset.json"), "w"), indent=1)
