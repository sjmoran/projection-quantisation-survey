#!/usr/bin/env python3
"""High-effort recalls and derived losses for the main paper's H1 diagnostic.

Reads results/pqo/<dataset>_boot.npz (per-query recall, the file `pqo_boot.py` uses for Table IX; written by `pqo_rqs.py --only boot`)
and writes ../supp/pqo_ceilings.tex, as the historical single-build companion to the later repeated-build results.
Quantities, all from one build and the first 2,000 queries:
  scan PQ recall            exhaustive product-quantised scan (the exhaustive float scan is the ground truth, recall 1)
  IVF/HNSW float, PQ recall  largest effort swept (128 probes; efSearch 512), same organisation over float32 and over PQ codes
  loss                      recall over float32 minus recall over the quantiser, same organisation and effort;
                            the scan's loss is 1 minus its PQ recall
"""
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
DS = [("quora-minilm", "Quora"), ("sift", "SIFT1M"), ("quora-mxbai", "mxbai")]


def load(ds):
    z = np.load(os.path.join(HERE, "results", "pqo", f"{ds}_boot.npz"))
    n2 = len(z["hnsw_float_ef512"])                      # the first 2,000 queries, as in pqo_boot.py
    return dict(scan=float(z["pq_adc"][:n2].mean()), ivf_f=float(z["ivf_float_np128"].mean()), ivf_p=float(z["ivf_pq_np128"].mean()),
                hn_f=float(z["hnsw_float_ef512"].mean()), hn_p=float(z["hnsw_pq_ef512"].mean()))


def sg(x):
    return f"{x:+.3f}".replace("-0.000", "+0.000").replace("-", "$-$")


rows = []
vals = {ds: load(ds) for ds, _ in DS}
for ds in vals:
    v = vals[ds]
    v["l_scan"], v["l_ivf"], v["l_hn"] = 1 - v["scan"], v["ivf_f"] - v["ivf_p"], v["hn_f"] - v["hn_p"]
spec = [("Scan, PQ recall", lambda v: f"{v['scan']:.3f}"),
        ("IVF over float32, recall", lambda v: f"{v['ivf_f']:.3f}"),
        ("IVF over PQ, recall", lambda v: f"{v['ivf_p']:.3f}"),
        ("HNSW over float32, recall", lambda v: f"{v['hn_f']:.3f}"),
        ("HNSW over PQ, recall", lambda v: f"{v['hn_p']:.3f}"),
        ("Loss under a scan", lambda v: f"{v['l_scan']:.3f}"),
        ("Loss under IVF", lambda v: f"{v['l_ivf']:.3f}"),
        ("Loss under HNSW", lambda v: f"{v['l_hn']:.3f}"),
        ("IVF loss $-$ scan loss", lambda v: sg(v["l_ivf"] - v["l_scan"])),
        ("Scan loss $-$ HNSW loss", lambda v: sg(v["l_scan"] - v["l_hn"]))]
out = [r"\begin{table}[!t]", r"\centering", r"\small",
       r"\caption[High-effort recalls and losses behind the same-code loss test]{High-effort recalls and losses for the same-code loss test (Q4) in Section~\ref{sec:h1_diagnostic} of the main paper: recall@10 at the largest effort swept ($128$ probes; $\mathit{efSearch}=512$), one build, first $2{,}000$ queries; bootstrap intervals are in Table~\ref{tab:pqo_boot}. The loss is the recall over float32 minus the recall over the product codes, for the same organisation and effort; a scan over float32 is exact, so its loss is one minus its product-code recall. The last two rows are the loss-difference quantities; they can conceal cancellation between separate organisation departures (Table~\ref{tab:pqo_hnsw_departures}).}",
       r"\label{tab:pqo_ceilings}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
       r"\textbf{Quantity} & \textbf{" + "} & \\textbf{".join(n for _, n in DS) + r"} \\", r"\midrule"]
for i, (lab, f) in enumerate(spec):
    if i == 5 or i == 8:
        out.append(r"\midrule")
    out.append(lab + " & " + " & ".join(f(vals[ds]) for ds, _ in DS) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
open(os.path.join(HERE, "..", "supp", "pqo_ceilings.tex"), "w").write("\n".join(out))
print("wrote supp/pqo_ceilings.tex")
for lab, f in spec:
    print(f"{lab:28s}", [f(vals[ds]) for ds, _ in DS])
