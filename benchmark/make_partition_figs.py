#!/usr/bin/env python3
"""Regenerate the scalar-vs-vector quantisation illustration (fig:ch2_partitions) as crisp vector
PDFs, replacing the original 100-dpi raster crops. Outputs figs/voronoi_vec.pdf (a true Voronoi
tessellation for vector quantisation) and figs/hyperplanes_vec.pdf (two hyperplanes partitioning
the plane into four two-bit regions, for scalar quantisation). Requires numpy, scipy, matplotlib."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, voronoi_plot_2d

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
rng = np.random.RandomState(7)

# (a) Vector quantisation: a true Voronoi tessellation with clustered data
cent = rng.rand(9, 2) * 4
vor = Voronoi(np.vstack([cent, [[-8, -8], [12, -8], [-8, 12], [12, 12]]]))  # pad so outer cells close
fig, ax = plt.subplots(figsize=(3.1, 2.95))
voronoi_plot_2d(vor, ax=ax, show_vertices=False, show_points=False, line_colors="0.55", line_width=1.0)
data = np.vstack([c + 0.17 * rng.randn(6, 2) for c in cent])
ax.plot(data[:, 0], data[:, 1], "o", color="black", ms=3.0, zorder=3)
ax.plot(cent[:, 0], cent[:, 1], "x", color="#b00000", mew=2.0, ms=8, zorder=4)
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
for s in ax.spines.values():
    s.set_edgecolor("0.45")
plt.tight_layout(pad=0.15); plt.savefig(os.path.join(OUT, "voronoi_vec.pdf")); plt.close()

# (b) Scalar quantisation: two hyperplanes -> four polytope regions with two-bit codes
fig, ax = plt.subplots(figsize=(3.1, 2.95))
ax.plot([1.45, 2.55], [0, 4], "-", color="0.15", lw=1.5)
ax.plot([0, 4], [1.55, 2.45], "-", color="0.15", lw=1.5)
d = rng.rand(46, 2) * 4
ax.plot(d[:, 0], d[:, 1], "o", color="black", ms=3.0)
for x, y, t in [(0.55, 3.45, "00"), (3.35, 3.55, "10"), (0.5, 0.5, "01"), (3.45, 0.6, "11")]:
    ax.text(x, y, t, fontsize=9, family="serif", color="0.25", ha="center")
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
for s in ax.spines.values():
    s.set_edgecolor("0.45")
plt.tight_layout(pad=0.15); plt.savefig(os.path.join(OUT, "hyperplanes_vec.pdf")); plt.close()
print("wrote figs/voronoi_vec.pdf and figs/hyperplanes_vec.pdf (vector)")
