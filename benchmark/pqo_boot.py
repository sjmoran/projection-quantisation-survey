#!/usr/bin/env python3
"""Paired bootstrap over queries for the comparisons that carry the paper's claims.

Reads results/pqo/<dataset>_boot.npz (per-query recall@10 written by `pqo_rqs.py --only boot`),
resamples queries with replacement (5,000 resamples, seed 0), and writes
  ../supp/pqo_boot.tex          supplement table (mean difference and 95% percentile interval)
  ../supp/pqo_boot_numbers.tex  LaTeX macros for the prose
Resampling is over queries only: seeds and index builds are not resampled (single build per index).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DS = {"quora-minilm": ("Quora", "Quora, MiniLM-L6"), "sift": ("Sift", "SIFT1M"), "quora-mxbai": ("Mxbai", "Quora, mxbai-embed-large")}
B = 5000
TAG = {"np1": "A", "np16": "B", "np128": "C", "ef16": "A", "ef512": "B"}   # macro names cannot contain digits


def sg(x):
    """signed 3-d.p.; a value that rounds to zero prints without a minus sign"""
    return f"{x:+.3f}".replace("-0.000", "+0.000").replace("-", "$-$")


def ci(diff):
    rng = np.random.RandomState(0)
    n = len(diff)
    idx = rng.randint(0, n, size=(B, n))
    m = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def comparisons(z):
    c = []
    def add(key, label, f):
        try:
            c.append((key, label, f(z)))
        except KeyError:
            pass
    add("PqItqAsym", "PQ $-$ ITQ, asymmetric query (10{,}000 queries)", lambda z: z["pq_adc"] - z["itq_asym"])
    add("PqItqSym", "PQ $-$ ITQ, symmetric query", lambda z: z["pq_adc"] - z["itq_sym"])
    add("ItqAsymGain", "ITQ asymmetric $-$ symmetric", lambda z: z["itq_asym"] - z["itq_sym"])
    add("LshAsymGain", "centred LSH asymmetric $-$ symmetric", lambda z: z["lshc_asym"] - z["lshc_sym"])
    add("DirGain", "ITQ $-$ centred LSH (symmetric): directions plus calibration", lambda z: z["itq_sym"] - z["lshc_sym"])
    add("OpqGain", "OPQ $-$ PQ", lambda z: z["opq_adc"] - z["pq_adc"])
    for tag, name in (("ivf", "IVF"), ("hnsw", "HNSW")):
        for k in sorted({k.split("_")[-1] for k in z.files if k.startswith(f"{tag}_float_")}, key=lambda s: int("".join(ch for ch in s if ch.isdigit()))):
            a, b = f"{tag}_float_{k}", f"{tag}_pq_{k}"
            if a in z.files and b in z.files:
                add(f"Loss{name}{TAG[k]}", f"recall lost to PQ under {name}, {k.replace('np','nprobe=').replace('ef','efSearch=')} (first 2{{,}}000 queries)", lambda z, a=a, b=b: z[a] - z[b])
    if all(k in z.files for k in ("ivf_float_np128", "ivf_pq_np128", "hnsw_float_ef512", "hnsw_pq_ef512")):
        add("LossIvfMinusHnsw", "recall loss under IVF $-$ under HNSW", lambda z: (z["ivf_float_np128"] - z["ivf_pq_np128"]) - (z["hnsw_float_ef512"] - z["hnsw_pq_ef512"]))
    if all(k in z.files for k in ("pq_adc", "hnsw_float_ef512", "hnsw_pq_ef512")):
        n2 = len(z["hnsw_float_ef512"])
        add("LossScanMinusHnsw", "recall loss under a scan $-$ under HNSW (same product codes)", lambda z: (1.0 - z["pq_adc"][:n2]) - (z["hnsw_float_ef512"] - z["hnsw_pq_ef512"]))
        if "ivf_float_np128" in z.files:
            add("LossIvfMinusScan", "recall loss under IVF-PQ $-$ under a scan", lambda z: (z["ivf_float_np128"] - z["ivf_pq_np128"]) - (1.0 - z["pq_adc"][:n2]))
    return c


def main():
    rows, mac = [], []
    for ds, (D, label) in DS.items():
        f = os.path.join(HERE, "results", "pqo", f"{ds}_boot.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        for key, lab, diff in comparisons(z):
            m, lo, hi = ci(diff)
            rows.append((label, lab, m, lo, hi))
            mac += [f"\\newcommand{{\\boot{D}{key}U}}{{{m:.3f}}}", f"\\newcommand{{\\boot{D}{key}}}{{{sg(m)}}}", f"\\newcommand{{\\boot{D}{key}Lo}}{{{sg(lo)}}}", f"\\newcommand{{\\boot{D}{key}Hi}}{{{sg(hi)}}}"]
    out = os.path.join(HERE, "..", "supp")
    L = [r"\begin{table*}[!t]", r"\centering", r"\small",
         r"\caption[Paired bootstrap intervals for the key comparisons]{Paired bootstrap over queries (5{,}000 resamples, percentile $95\%$ interval) for recall@10 differences. Seeds and index builds are not resampled: ITQ and centred LSH use seed $0$ and each index is one build, so the intervals reflect query sampling only. The ITQ--centred-LSH contrast also changes the calibration mean; Table~\ref{tab:pqo_calibration_intervals} gives the shared-mean control for SIFT1M and MiniLM.}",
         r"\label{tab:pqo_boot}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l p{9.5cm} r r@{}}", r"\toprule",
         r"\textbf{Data} & \textbf{Comparison} & \textbf{Mean} & \textbf{95\% interval} \\", r"\midrule"]
    last = None
    for label, lab, m, lo, hi in rows:
        L.append(f"{label if label != last else ''} & {lab} & {sg(m)} & [{sg(lo)}, {sg(hi)}] \\\\")
        last = label
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(out, "pqo_boot.tex"), "w").write("\n".join(L) + "\n")
    open(os.path.join(out, "pqo_boot_numbers.tex"), "w").write("% generated by benchmark/pqo_boot.py; do not edit\n" + "\n".join(mac) + "\n")
    for r in rows:
        print(f"{r[0]:26s} {r[1][:70]:70s} {r[2]:+.3f} [{r[3]:+.3f}, {r[4]:+.3f}]")


if __name__ == "__main__":
    main()
