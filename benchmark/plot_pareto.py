#!/usr/bin/env python3
"""Recall-QPS-bytes Pareto curves from the per-point sweep CSVs (run_benchmark.py)."""
import csv, sys
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(path):
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        d[r["method"]].append((float(r["recall"]), float(r["qps"]), float(r["bpv"])))
    for m in d: d[m].sort()
    return d

def frontier(pts):
    """Pareto-optimal subset over (recall, qps): drop points dominated on both
    axes. A no-op for the one-dimensional sweeps; needed for IVF-PQ+rerank,
    whose two-dimensional nprobe x shortlist sweep would otherwise zigzag."""
    keep = [p for p in pts
            if not any(q[0] >= p[0] and q[1] > p[1] for q in pts if q is not p)]
    return sorted(keep)

data = load(sys.argv[1] if len(sys.argv) > 1 else "results/rerun/quora_minilm_points.csv")
# Quora is an unsupervised corpus, so supervised methods (e.g. GRH) are excluded:
# they have no label signal to exploit here and do not appear in tab:quora_pareto.
order = ["Exact (flat)", "HNSW", "IVF-PQ", "IVF-PQ+rerank", "LSH+rerank", "ITQ+rerank"]
mark  = {"Exact (flat)":"*","HNSW":"o","IVF-PQ":"s","IVF-PQ+rerank":"P","LSH+rerank":"^","ITQ+rerank":"D"}
methods = [m for m in order if m in data]

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
for m in methods:
    pts = frontier(data[m])
    rec = [p[0] for p in pts]; qps = [p[1] for p in pts]; bpv = [p[2] for p in pts]
    ax[0].plot(rec, qps, marker=mark.get(m, "."), ms=5, label=m)
    # Historical mixed code/index byte scopes, excluding every float rerank store.
    best = max(pts, key=lambda p: p[0])
    ax[1].scatter(best[0], best[2], marker=mark.get(m, "."), s=55, label=m)
ax[0].set(xlabel="recall@10", ylabel="queries / sec (1 thread)", yscale="log",
          title="(a) recall vs throughput")
ax[1].set(xlabel="recall@10 (best operating point)", ylabel="reported bytes / vector (mixed scopes)", yscale="log",
          title="(b) historical code/index bytes")
for a in ax: a.grid(True, which="both", alpha=0.3)
ax[0].legend(fontsize=7, loc="lower left")
plt.tight_layout()
out = "../figs/quora_pareto_curves.pdf"
plt.savefig(out, bbox_inches="tight"); print("wrote", out)
