#!/usr/bin/env python3
"""Turn results/pqo/packed_<dataset>.json (from pqo_packed.py) into ../supp/pqo_packed.tex and ../supp/pqo_packed_numbers.tex."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "pqo")
SUPP = os.path.join(HERE, "..", "supp")
DS = [("quora-minilm", "Quora, MiniLM-L6", "Quora"), ("sift", "SIFT1M", "Sift"), ("quora-mxbai", "Quora, mxbai-embed-large", "Mxbai")]
LABEL = {"float32": "float32 scan", "pq": "product quantiser", "sign_float": "sign code, $\\pm1$ float32 vectors",
         "sign_packed": "sign code, packed, real-valued query", "sign_hamming": "sign code, packed, binary query"}
ORDER = ["float32", "pq", "sign_float", "sign_packed", "sign_hamming"]

data = {}
for ds, _, _ in DS:
    f = os.path.join(RES, f"packed_{ds}.json")
    if os.path.exists(f):
        data[ds] = {r["method"]: r for r in json.load(open(f)) if "error" not in r}

out = ["\\begin{table}[!t]", "\\centering", "\\scriptsize",
       "\\caption[A packed sign code next to the product quantiser]{The ITQ sign code stored as $D/8$ packed bytes, a product quantiser whose $256$ centroids per $8$-d subvector are the $\\pm1$ sign patterns, next to the other quantisers at the same code size. Stored bytes are the serialised index and resident bytes are the memory added on loading it in a fresh process; recall@10 is on the first $2{,}000$ queries, with and without a top-$100$ re-rank. Native scan QPS is single-thread top-ten search, best of three, under the timing protocol of Section~\\ref{supp:scope}; ITQ is seed $0$ (Table~VI uses five-seed means), with one FAISS build per row on one machine.}",
       "\\label{tab:pqo_packed}", "\\setlength{\\tabcolsep}{0.8pt}",
       "\\begin{tabular}{@{}l r r r r r r@{}}", "\\toprule",
       "\\textbf{Method} & \\textbf{Code B} & \\textbf{Stored B} & \\textbf{Res.\\ B} & \\textbf{R@10} & \\textbf{+rerank} & \\shortstack{\\textbf{Native}\\\\\\textbf{scan}\\\\\\textbf{QPS}} \\\\"]
for ds, title, _ in DS:
    if ds not in data:
        continue
    out += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
    for m in ORDER:
        r = data[ds].get(m)
        if r:
            out.append(f"{LABEL[m]} & {r['nominal_B']:.0f} & {r['serialised_B']:.1f} & {r['resident_B']:.1f} & {r['recall']:.3f} & {r['recall_rerank100']:.3f} & {r['qps']:.0f} \\\\")
out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
open(os.path.join(SUPP, "pqo_packed.tex"), "w").write("\n".join(out))

mac = []
for ds, _, tag in DS:
    if ds in data and all(m in data[ds] for m in ORDER):
        d = data[ds]
        mac += [f"\\newcommand{{\\pack{tag}SignStored}}{{{d['sign_packed']['serialised_B']:.1f}}}",
                f"\\newcommand{{\\pack{tag}FloatStored}}{{{d['sign_float']['serialised_B']:.0f}}}",
                f"\\newcommand{{\\pack{tag}SignQps}}{{{d['sign_packed']['qps']:.0f}}}",
                f"\\newcommand{{\\pack{tag}PqQps}}{{{d['pq']['qps']:.0f}}}",
                f"\\newcommand{{\\pack{tag}FloatSignQps}}{{{d['sign_float']['qps']:.0f}}}",
                f"\\newcommand{{\\pack{tag}RecallDiff}}{{{abs(d['sign_packed']['recall'] - d['sign_float']['recall']):.4f}}}"]
open(os.path.join(SUPP, "pqo_packed_numbers.tex"), "w").write("\n".join(mac) + "\n")
print("wrote supp/pqo_packed.tex and supp/pqo_packed_numbers.tex for", [k for k in data])
