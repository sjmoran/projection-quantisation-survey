#!/usr/bin/env python3
"""Turn the RaBitQ, matched-byte product quantiser and pip-build timing results into ../supp/pqo_rabitq.tex (RaBitQ comparison),
../supp/pqo_blas.tex (speed of the float32 scoring under two FAISS builds) and ../supp/pqo_rabitq_numbers.tex (macros for the prose)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "pqo")
SUPP = os.path.join(HERE, "..", "supp")
DS = [("quora-minilm", "Quora, MiniLM-L6", "Quora"), ("sift", "SIFT1M", "Sift"), ("quora-mxbai", "Quora, mxbai-embed-large", "Mxbai")]


def rd(name):
    f = os.path.join(RES, name)
    return {r["method"]: r for r in json.load(open(f)) if "error" not in r} if os.path.exists(f) else {}


out = ["\\begin{table}[!t]", "\\centering", "\\scriptsize",
       "\\caption[The RaBitQ library next to the product quantiser and the packed sign code]{The RaBitQ authors' library (one-bit codes with per-vector factors, so stored bytes exceed $D/8$) next to the product quantiser at $D/8$ bytes, the product quantiser at the library's stored bytes, and the packed sign code of Table~\\ref{tab:pqo_packed}. RaBitQ rows use one cluster (centroid at the data mean) or $64$ clusters, all probed, with residual codes. RaBitQ runs in its own process and the other rows in FAISS, so speeds are not like for like; timing and recall follow Table~\\ref{tab:pqo_packed}, with one build per row. On mxbai-embed-large ($D{=}1024$) no subquantiser count between $D/8$ and the library's stored bytes divides $D$, so the $D/8$ row is also the closest byte match.}",
       "\\label{tab:pqo_rabitq}", "\\setlength{\\tabcolsep}{0.8pt}", "\\begin{tabular}{@{}l r r r r r@{}}", "\\toprule",
       "\\textbf{Method} & \\textbf{Stored B} & \\textbf{R@10} & \\textbf{+rerank} & \\shortstack{\\textbf{Native}\\\\\\textbf{scan}\\\\\\textbf{QPS}} & \\textbf{Library} \\\\"]
mac = []
for ds, title, tag in DS:
    p, m, rq = rd(f"packed_{ds}.json"), rd(f"packed_{ds}_matched.json"), rd(f"rabitq_{ds}.json")
    if not (p and m and rq):
        continue
    pm = next(iter(m.values()))
    rows = [("product quantiser, $D/8$ bytes", p["pq"], "FAISS")]
    # When no subquantiser count between D/8 and the library's stored bytes divides D, the
    # "matched" run is the D/8 configuration again; print it once.
    if pm["code_B"] != p["pq"]["code_B"]:
        rows.append((f"product quantiser, matched bytes ($m{{=}}{int(pm['code_B'])}$)", pm, "FAISS"))
    rows += [("sign code, packed, real-valued query", p["sign_packed"], "FAISS"), ("RaBitQ, one cluster", rq["rabitq_scan"], "RaBitQ"),
            ("RaBitQ, $64$ clusters", rq["rabitq_ivf"], "RaBitQ")]
    out += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
    for lab, r, lib in rows:
        out.append(f"{lab} & {r['serialised_B']:.1f} & {r['recall']:.3f} & {r['recall_rerank100']:.3f} & {r['qps']:.0f} & {lib} \\\\")
    mac += [f"\\newcommand{{\\rq{tag}ScanRecall}}{{{rq['rabitq_scan']['recall']:.3f}}}", f"\\newcommand{{\\rq{tag}ScanStored}}{{{rq['rabitq_scan']['serialised_B']:.0f}}}",
            f"\\newcommand{{\\rq{tag}ScanQps}}{{{rq['rabitq_scan']['qps']:.0f}}}", f"\\newcommand{{\\rq{tag}IvfRecall}}{{{rq['rabitq_ivf']['recall']:.3f}}}",
            f"\\newcommand{{\\rq{tag}MatchedRecall}}{{{pm['recall']:.3f}}}", f"\\newcommand{{\\rq{tag}MatchedQps}}{{{pm['qps']:.0f}}}"]
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
open(os.path.join(SUPP, "pqo_rabitq.tex"), "w").write("\n".join(out))

b = ["\\begin{table}[!t]", "\\centering", "\\scriptsize",
     "\\caption[Native scan timing across FAISS builds and query batches]{Native scan queries per second on one thread for the exact float32 scan, the sign code scored from $\\pm1$ float32 vectors, the packed sign code and the product quantiser, under two builds of FAISS: the Homebrew build (version 1.13.2, first $2{,}000$ queries) and the pip build (version 1.15.1, first $500$ queries). Version, backend and batch size change together, so this is a sensitivity check rather than an isolated BLAS comparison. Timings exclude query transformations/packing and re-ranking, as in Table~\\ref{tab:pqo_packed}; the packed code and product quantiser use lookup-table scans.}",
     "\\label{tab:pqo_blas}", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}l l r r r r@{}}", "\\toprule",
     "\\textbf{Data} & \\textbf{Build} & \\textbf{float32} & \\textbf{$\\pm1$ float32} & \\textbf{packed} & \\textbf{PQ} \\\\", "\\midrule"]
for ds, title, tag in DS:
    for bname, f in (("Homebrew", f"packed_{ds}.json"), ("pip", f"packed_{ds}_pip.json")):
        r = rd(f)
        if r and all(k in r for k in ("float32", "sign_float", "sign_packed", "pq")):
            b.append(f"{title if bname == 'Homebrew' else ''} & {bname} & {r['float32']['qps']:.0f} & {r['sign_float']['qps']:.0f} & {r['sign_packed']['qps']:.0f} & {r['pq']['qps']:.0f} \\\\")
            if bname == "pip":
                mac += [f"\\newcommand{{\\blas{tag}PipFloatSign}}{{{r['sign_float']['qps']:.0f}}}", f"\\newcommand{{\\blas{tag}PipPacked}}{{{r['sign_packed']['qps']:.0f}}}"]
b += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
open(os.path.join(SUPP, "pqo_blas.tex"), "w").write("\n".join(b))
open(os.path.join(SUPP, "pqo_rabitq_numbers.tex"), "w").write("\n".join(mac) + "\n")
print("wrote supp/pqo_rabitq.tex, supp/pqo_blas.tex, supp/pqo_rabitq_numbers.tex")
