#!/usr/bin/env python3
"""
Turn the raw CSVs written by pqo_rqs.py into the LaTeX tables of the revised paper.

    python pqo_tables.py results/pqo/quora-minilm results/pqo/sift

Reads  <prefix>_rqp.csv-style files as produced by `pqo_rqs.py --only rqp` and
`--only flat,ivf,hnsw`, writes  supp/pqo_rqp.tex  and  supp/pqo_mem_<dataset>.tex.
No number is typed by hand: every cell is read from the CSV.

Operating-point rule (Q3 memory tables): for each configuration, the swept point with the highest
measured QPS among those whose recall@10 >= TARGET; if none reaches TARGET, the most accurate
point, marked with a dagger.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "supp")
TARGET = 0.90
DS_LABEL = {"quora-mxbai": "Quora, mxbai-embed-large (1024-d, 522,931 vectors)", "quora-minilm": "Quora, MiniLM-L6 (384-d, 522,931 vectors)", "sift": "SIFT1M (128-d, 1,000,000 vectors)"}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(r, k):
    return float(r[k])


def table_rqp(datasets):
    lines = [r"\begin{table}[!t]", r"\centering", r"\small",
             r"\caption[Projection directions and threshold placement under one sign bit]"
             r"{Q1: one sign bit per dimension ($D/8$ bytes nominal) and an exhaustive scan, with the projection directions "
             r"and the threshold placement varied; recall@10 against the exact float ranking, mean $\pm$ s.d.\ over five seeds "
             r"(PCA is deterministic). ``Re-rank'' re-scores the top-100 Hamming candidates against full-precision vectors, which "
             r"the code size does not include. Asymmetric rows score the same codes from $\pm1$ float32 vectors; Table~S15 measures the packed code.}",
             r"\label{tab:pqo_rqp}", r"\setlength{\tabcolsep}{2.5pt}", r"\footnotesize",
             r"\begin{tabular}{@{}l l l l c c@{}}", r"\toprule",
             r"\textbf{Data} & \textbf{$p$} & \textbf{$q$ thr.} & \textbf{Query} & \textbf{Scan only} & \textbf{+ re-rank} \\", r"\midrule"]
    desc = {"LSH-uncentred": ("random", "zero", "sym"), "LSH-centred": ("random", "mean", "sym"),
            "PCA-zero": ("PCA", "zero", "sym"), "PCA-sign": ("PCA", "mean", "sym"),
            "ITQ-zero": ("ITQ", "zero", "sym"), "ITQ": ("ITQ", "mean", "sym"),
            "LSH-centred-asym": ("random", "mean", "asym"), "ITQ-asym": ("ITQ", "mean", "asym")}
    order = ["LSH-uncentred", "LSH-centred", "PCA-sign", "ITQ-zero", "ITQ", "LSH-centred-asym", "ITQ-asym"]
    for ds, rows in datasets:
        g = defaultdict(lambda: defaultdict(list))
        for r in rows:
            g[r["P"]][r["param"]].append(fnum(r, "recall"))
        first = True
        for name in order:
            if name not in g:
                continue
            cells = []
            for par in ("hamming", "rerank100"):
                v = np.array(g[name][par])
                cells.append(f"${v.mean():.3f}$" if len(v) == 1 else f"${v.mean():.3f} \\pm {v.std(ddof=1):.3f}$")
            lab = ds if first else ""
            lines.append(f"{lab} & {desc[name][0]} & {desc[name][1]} & {desc[name][2]} & {cells[0]} & {cells[1]} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def pick(rows):
    """rows: one configuration's operating points (same Q, O, rerank flag)."""
    rows = sorted(rows, key=lambda r: fnum(r, "qps"), reverse=True)  # fastest observed QPS first; not necessarily lowest effort
    for r in rows:
        if fnum(r, "recall") >= TARGET:
            return r, False
    return max(rows, key=lambda r: fnum(r, "recall")), True


def table_mem(ds, rows, label):
    with open(os.path.join(HERE, "results", "pqo", f"{ds}_flat-ivf-hnsw.json")) as source:
        query_count = int(json.load(source)["nq_rq12"])
    query_tex = f"{query_count:,}".replace(",", "{,}")
    cfg = defaultdict(list)
    for r in rows:
        if r["rq"] != "RQ1/2" or r["P"] != "identity":
            continue
        rer = "rerank" in r["param"]
        cfg[(r["Q"], r["O"], rer)].append(r)
    order_q = {"float32": 0, "sq8": 1, "pq": 2}
    order_o = {"scan": 0, "ivf": 1, "hnsw": 2}
    if ds == "quora-minilm":  # main-paper table: full caption
        caption = (r"\caption[Memory by component and recall for each quantiser and organisation]{"
             f"Q3: bytes per vector by component and recall@$10$ on {DS_LABEL.get(ds, ds)}, for each quantiser $q$ under each organisation $\\mathcal{{I}}$. "
             r"Memory terms follow Section~\ref{sec:ch4_rqs}, with HNSW $M{=}32$ and a float32 re-ranking store. "
             f"Recall (first ${query_tex}$ queries) and single-thread QPS are given at the fastest swept point reaching recall $0.90$ ($\\dagger$: not reached, most accurate point shown; n/c: not compared). The selected $n_{{\\rm probe}}$ or $\\mathit{{efSearch}}$ of each row is listed in \\notkde{{the supplement}}\\tkdeonly{{Table~S30}}.}}")
    else:  # supplement tables: encodings, sizes and selection rule are stated in the supplement prose and S1
        caption = (r"\caption[Memory by component and recall for each quantiser and organisation]{"
                   f"Q3 on {DS_LABEL.get(ds, ds)[:-1]}; first ${query_tex}$ queries): memory per vector by component and recall@10 against the exact float ranking for each quantiser $q$ (float32, int8 scalar, PQ with $D/8$ bytes) under each organisation $\\mathcal{{I}}$, identity projection. "
                   r"Recall and single-thread QPS are at the fastest swept point reaching recall $0.90$ ($\dagger$: not reached, most accurate point shown; settings in Table~\ref{tab:operating_points}); n/c marks scan QPS, which is not comparable across quantisers. "
                   r"Encodings, memory terms and selection follow Section~\ref{sec:ch4_rqs} and Section~\ref{supp:scope}.}")
    lines = [r"\begin{table*}[!t]", r"\centering", r"\small", caption,
             f"\\label{{{label}}}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}l l l r r r r r r r@{}}", r"\toprule",
             r"\textbf{$q$} & \textbf{$\mathcal{I}$} & \textbf{Re-rank} & \textbf{Code (B)} & \textbf{Index (B)} & \textbf{Graph (B)} & \textbf{Re-rank (B)} & \textbf{Total (B)} & \textbf{Recall@10} & \textbf{QPS} \\",
             r"\midrule"]
    for key in sorted(cfg, key=lambda k: (order_q[k[0]], order_o[k[1]], k[2])):
        r, short = pick(cfg[key])
        q, o, rer = key
        qn = {"float32": "float32", "sq8": "int8", "pq": "PQ"}[q]
        on = {"scan": "scan", "ivf": "IVF", "hnsw": "HNSW"}[o]
        graph = fnum(r, "graph_B")
        gcell = "--" if graph == 0 else f"{graph:.0f}"
        dag = "$^\\dagger$" if short else ""
        qps = f"{fnum(r, 'qps'):,.0f}".replace(",", "{,}")
        if o == "scan":
            qps = "n/c"          # scan kernels differ by quantiser (BLAS for float32); not comparable
        lines.append(
            f"{qn} & {on} & {'100' if rer else '--'} & {fnum(r, 'nominal_code_B'):.0f} & {fnum(r, 'index_B'):.0f} & "
            f"{gcell} & {fnum(r, 'rerank_B'):.0f} & {fnum(r, 'total_B'):.0f} & ${fnum(r, 'recall'):.3f}${dag} & {qps} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def macros(ds, mem_rows, rqp_rows, q10k_rows=None):
    """Key numbers as LaTeX macros so that the prose cites generated values (no hand-typed numbers)."""
    D = {"quora-minilm": "Quora", "sift": "Sift", "quora-mxbai": "Mxbai"}.get(ds, ds.title())
    out = []
    def m(name, val):
        out.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    if rqp_rows:
        g = defaultdict(lambda: defaultdict(list))
        for r in rqp_rows:
            g[r["P"]][r["param"]].append(fnum(r, "recall"))
        tag = {"LSH-uncentred": "LshU", "LSH-centred": "LshC", "PCA-sign": "Pca", "ITQ": "Itq", "PCA-zero": "PcaZ", "ITQ-zero": "ItqZ", "LSH-centred-asym": "LshCAsym", "ITQ-asym": "ItqAsym"}
        for p, t in tag.items():
            for par, pt in (("hamming", "Ham"), ("rerank100", "Rr")):
                v = np.array(g[p][par])
                if len(v):
                    m(f"rqp{D}{t}{pt}", f"{v.mean():.3f}")
                    m(f"rqp{D}{t}{pt}Sd", f"{(v.std(ddof=1) if len(v) > 1 else 0.0):.3f}")
        for par, pt in (("hamming", "Ham"), ("rerank100", "Rr")):
            u, c, i = (np.mean(g[p][par]) for p in ("LSH-uncentred", "LSH-centred", "ITQ"))
            if g["ITQ-zero"][par] and g["PCA-zero"][par]:
                uz = np.mean(g["ITQ-zero"][par])
                m(f"rqp{D}DirShare{pt}", f"{100 * (uz - u) / (i - u):.0f}")   # % of the gain due to directions alone (threshold zero)
            m(f"rqp{D}ThrShare{pt}", f"{100 * (c - u) / (i - u):.0f}")   # % of the LSH->ITQ gain due to the threshold alone
    if q10k_rows and rqp_rows:
        pqno = next(fnum(r, "recall") for r in q10k_rows if r["P"] == "identity" and r["param"] == "adc")
        gg = defaultdict(list)
        for r in rqp_rows:
            if r["P"] in ("ITQ", "ITQ-asym") and r["param"] == "hamming":
                gg[r["P"]].append(fnum(r, "recall"))
        m(f"qtk{D}GapSym", f"{pqno - np.mean(gg['ITQ']):.3f}")
        m(f"qtk{D}GapAsym", f"{pqno - np.mean(gg['ITQ-asym']):.3f}")
    if q10k_rows:
        d = {("opq" if r["P"] == "opq" else "pq", "rr" if "rerank" in r["param"] else "no"): fnum(r, "recall") for r in q10k_rows}
        if ("opq", "no") in d and ("pq", "no") in d:
            m(f"qtk{D}OpqDelta", f"{d[('opq', 'no')] - d[('pq', 'no')]:+.3f}".replace("-", "$-$"))
    for r in (q10k_rows or []):
        name = "Opq" if r["P"] == "opq" else "Pq"
        m(f"qtk{D}{name}{'Rr' if 'rerank' in r['param'] else 'No'}", f"{fnum(r, 'recall'):.3f}")
    if mem_rows:
        cfg = defaultdict(list)
        for r in mem_rows:
            if r["rq"] == "RQ1/2" and r["P"] == "identity":
                cfg[(r["Q"], r["O"], "rerank" in r["param"])].append(r)
        qn = {"float32": "Float", "sq8": "Sq", "pq": "Pq"}
        on = {"scan": "Scan", "ivf": "Ivf", "hnsw": "Hnsw"}
        for (q, o, rer), rows in cfg.items():
            base = f"mem{D}{qn[q]}{on[o]}{'Rr' if rer else 'No'}"
            r, short = pick(rows)
            for fld, nm, fmt in (("recall", "Recall", "{:.3f}"), ("qps", "Qps", "{:,.0f}"), ("index_B", "Idx", "{:.0f}"),
                                 ("total_B", "Tot", "{:.0f}"), ("graph_B", "Graph", "{:.0f}"), ("nominal_code_B", "Code", "{:.0f}")):
                m(base + nm, fmt.format(fnum(r, fld)).replace(",", "\\,"))
            best = max(rows, key=lambda r: fnum(r, "recall"))
            m(base + "MaxRecall", f"{fnum(best, 'recall'):.3f}")
            m(base + "Ovh", f"{fnum(r, 'index_B') - fnum(r, 'nominal_code_B'):.0f}")      # index structure beyond the codes
            m(base + "Ratio", f"{fnum(r, 'index_B') / fnum(r, 'nominal_code_B'):.1f}")   # measured index / nominal code
        for (q, o, rer), rows in cfg.items():          # recall lost to q relative to float32, per organisation
            if q != "float32" and not rer and (("float32", o, False) in cfg):
                f = max(fnum(x, "recall") for x in cfg[("float32", o, False)])
                b = max(fnum(x, "recall") for x in rows)
                m(f"mem{D}Loss{qn[q]}{on[o]}", f"{f - b:.3f}")
        # recall lost to q at MATCHED search effort (same nprobe / efSearch), not just at the ceiling
        eff = {"ivf": ("nprobe=1", "nprobe=16", "nprobe=128"), "hnsw": ("efSearch=16", "efSearch=64", "efSearch=512")}
        byk = {(r["Q"], r["O"], r["param"]): r for r in mem_rows if r["P"] == "identity"}
        for o, params in eff.items():
            for tag, par in zip("ABC", params):
                for q in ("pq", "sq8"):
                    a, b = byk.get(("float32", o, par)), byk.get((q, o, par))
                    if a and b:
                        m(f"mem{D}Eff{qn[q]}{on[o]}{tag}", f"{fnum(a, 'recall') - fnum(b, 'recall'):.3f}")
        for r in mem_rows:
            if r["P"] == "opq":
                base = f"mem{D}OpqScan{'Rr' if 'rerank' in r['param'] else 'No'}"
                m(base + "Recall", f"{fnum(r, 'recall'):.3f}")
                m(base + "Idx", f"{fnum(r, 'index_B'):.0f}")
                m(base + "Tot", f"{fnum(r, 'total_B'):.0f}")
    cf = os.path.join(HERE, "results", "cifar_float_control.csv")
    if os.path.exists(cf) and ds == "quora-minilm":
        rows_ = list(csv.DictReader(open(cf)))
        for r_, nm in zip(rows_, ("cifarFloatUnsup", "cifarLdaNine", "cifarLdaTwo")):
            m(nm, f"{float(r_['mAP']):.3f}")
    pj = os.path.join(HERE, "results", "pqo", "opq_sift_probe.json")
    if os.path.exists(pj) and ds == "sift":
        import json as _j
        P_ = _j.load(open(pj))
        keys = ["opqPqContig", "opqPerm", "opqRot", "opqDefault", "opqDefaultBig", "opqIdentity"]
        for k_, row in zip(keys, P_):
            m(k_ + "Recall", f"{row[1]:.3f}")
            m(k_ + "Mse", f"{row[3]:,.0f}".replace(",", "\\,"))
    h3 = os.path.join(HERE, "results", "pqo", "h3_offset.json")
    if os.path.exists(h3) and ds == "quora-minilm":
        import json
        from scipy.stats import spearmanr
        J = json.load(open(h3))
        m("hthreeRho", f"{spearmanr([j['near_constant'] for j in J], [j['gain'] for j in J])[0]:.2f}")
        e5 = [j for j in J if j["embedder"] == "e5-base"][0]
        m("hthreeEFrac", f"{100 * e5['near_constant']:.0f}")
        m("hthreeOtherMax", f"{100 * max(j['near_constant'] for j in J if j['embedder'] != 'e5-base'):.0f}")
    return out


def opq_probe_table():
    import json as _j
    pj = os.path.join(HERE, "results", "pqo", "opq_sift_probe.json")
    if not os.path.exists(pj):
        return
    cap = (r"\caption[OPQ training configurations on SIFT1M]{OPQ training configurations on SIFT1M ($16\times8$-bit sub-quantisers, $16$ bytes; recall@10 over $10{,}000$ queries; "
           r"distortion is mean squared reconstruction error on $20{,}000$ vectors; permutation and random-rotation rows are means of three draws). "
           r"Permuting or randomly rotating dimensions lowers recall and raises distortion relative to contiguous blocks. "
           r"The FAISS and identity-start solvers differ in start, centring, sample cap, rounds and Procrustes updates, so their difference does not isolate initialisation.}")
    L = [r"\begin{table}[!t]", r"\centering", r"\small", cap, r"\label{tab:opq_probe}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l r r@{}}", r"\toprule",
         r"\textbf{Variant} & \textbf{Recall@10} & \textbf{Distortion} \\", r"\midrule"]
    for name, rec, sd, mse in _j.load(open(pj)):
        name = name.replace("(100k train)", "(100k pool)").replace("(500k train)", "(500k pool)").replace("OPQ16 initialised at identity", "Custom OPQ16, identity start")
        L.append(f"{name} & ${rec:.3f}$ & " + f"{mse:,.0f}".replace(",", "{,}") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "pqo_opq_probe.tex"), "w").write("\n".join(L) + "\n")
    print("wrote pqo_opq_probe.tex")


def main():
    opq_probe_table()
    prefixes = sys.argv[1:]
    rqp = []
    for p in prefixes:
        ds = os.path.basename(p)
        f = p + "_rqp.csv"
        if os.path.exists(f):
            rows = read(f)
            if os.path.exists(p + "_rqp2.csv"):
                rows += read(p + "_rqp2.csv")
            rqp.append((ds, rows))
        f = p + "_flat-ivf-hnsw.csv"
        if os.path.exists(f):
            out = os.path.join(OUT, f"pqo_mem_{ds}.tex")
            open(out, "w").write(table_mem(ds, read(f), f"tab:pqo_mem_{ds.replace('-', '_')}") + "\n")
            print("wrote", out)
    mac = []
    for p in prefixes:
        ds = os.path.basename(p)
        a = os.path.exists(p + "_rqp.csv") and read(p + "_rqp.csv") or None
        b = os.path.exists(p + "_flat-ivf-hnsw.csv") and read(p + "_flat-ivf-hnsw.csv") or None
        if b and os.path.exists(p + "_opq.csv"):
            b = b + read(p + "_opq.csv")
        if a and os.path.exists(p + "_rqp2.csv"):
            a = a + read(p + "_rqp2.csv")
        q = read(p + "_q10k.csv") if os.path.exists(p + "_q10k.csv") else None
        mac += macros(ds, b, a, q)
    if mac:
        out = os.path.join(OUT, "pqo_numbers.tex")
        open(out, "w").write("% generated by benchmark/pqo_tables.py from benchmark/results/pqo/*.csv; do not edit\n" + "\n".join(mac) + "\n")
        print("wrote", out)
    if rqp:
        out = os.path.join(OUT, "pqo_rqp.tex")
        open(out, "w").write(table_rqp([(DS_LABEL_SHORT.get(d, d), r) for d, r in rqp]) + "\n")
        print("wrote", out)


DS_LABEL_SHORT = {"quora-minilm": "Quora", "sift": "SIFT1M"}

if __name__ == "__main__":
    main()
