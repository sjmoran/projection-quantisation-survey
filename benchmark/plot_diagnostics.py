#!/usr/bin/env python3
"""
Plot the CIFAR diagnostics into a two-panel figure for the survey:
  (a) mAP as a function of prefix length k;
  (b) cumulative marginal bit-class mutual information vs k.
      Class entropy bounds joint information, not this sum; E4 is not measured.

Usage:  python plot_diagnostics.py [results/cifar_diagnostics.csv]
Writes: ../figs/cifar_diagnostics.pdf
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/cifar_diagnostics.csv"
rows = list(csv.DictReader(open(src)))

methods = []
for r in rows:
    if r["method"] not in methods:
        methods.append(r["method"])
data = {m: {"k": [], "mAP": [], "cum": []} for m in methods}
for r in rows:
    m = r["method"]
    data[m]["k"].append(int(r["k"]))
    data[m]["mAP"].append(float(r["mAP"]))
    data[m]["cum"].append(float(r["cum_bit_mi"]))

# unsupervised dashed, supervised solid; consistent colours
style = {
    "LSH (unsup.)": dict(color="#888888", ls="--", marker="s"),
    "ITQ (unsup.)": dict(color="#1f77b4", ls="--", marker="^"),
    "GRH (sup.)":   dict(color="#d62728", ls="-",  marker="o"),
    "KSH (sup.)":   dict(color="#2ca02c", ls="-",  marker="D"),
    "DPSH (deep)":  dict(color="#9467bd", ls="-",  marker="*"),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
for m in methods:
    st = style.get(m, {})
    ax1.plot(data[m]["k"], data[m]["mAP"], label=m.replace("KSH (sup.)", "KSH0-style (sup.)"), markersize=4, **st)
    ax2.plot(data[m]["k"], data[m]["cum"], label=m.replace("KSH (sup.)", "KSH0-style (sup.)"), markersize=4, **st)

ax1.set_xlabel("code length $k$ (bits)")
ax1.set_ylabel("mAP (full ranking)")
ax1.set_title("(a) effectiveness vs code length")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=7)

ax2.axhline(math.log2(10), ls=":", color="black", lw=1.2,
            label=r"$\log_2 10 \approx 3.3$ (class entropy)")
ax2.set_xlabel("code length $k$ (bits)")
ax2.set_ylabel(r"cumulative $\sum_{j\leq k} I(b_j;Y)$ (bits)")
ax2.set_title("(b) cumulative marginal class information")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=7)

fig.tight_layout()
out = os.path.join(os.path.dirname(__file__) or ".", "..", "figs", "cifar_diagnostics.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", os.path.normpath(out))
