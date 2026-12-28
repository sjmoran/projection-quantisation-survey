#!/usr/bin/env python3
"""Apply the decision rules of PQO_GRID_PREREG.md to results/pqo/grid_all.csv.

Prints a report and writes ../supp/pqo_grid_summary.tex (prediction table), ../supp/pqo_grid_sets.tex (per-set maxima) and
../supp/pqo_grid_numbers.tex (macros for the prose). Nothing here is tuned: tolerances and the 90% rule are the pre-registered ones.
"""
import csv, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("GRID_OUT") or os.path.join(HERE, "results", "pqo", "grid_all.csv")
SUPP = os.path.join(HERE, "..", "supp")
TOL_G1, TOL_G2, TOL_G3, RULE, TOL_G4 = 0.005, 0.01, 0.10, 0.90, 0.005
PS, QS, OS = ("identity", "rot", "pca"), ("f32", "sq8", "pq"), ("scan", "ivf", "hnsw")

rows = list(csv.DictReader(open(SRC)))
R, B, ERR = {}, {}, set()
sets = []
for r in rows:
    key = (r["set"], r["P"], r["Q"], r["O"])
    if r["error"] or r["recall"] == "":
        ERR.add(key); continue
    R[key] = float(r["recall"]); B[key] = float(r["index_B"])
    if r["set"] not in sets:
        sets.append(r["set"])
complete = [s for s in sets if all((s, p, q, o) in R for p in PS for q in QS for o in OS)]
print(f"rows {len(rows)}, error cells {len(ERR)}, sets seen {len(sets)}, sets with all 27 cells {len(complete)}")


def tally(name, units):
    """units: list of (label, ok). Missing cells were already turned into ok=False by the caller."""
    ok = sum(1 for _, o in units if o)
    rate = ok / len(units) if units else float("nan")
    verdict = "supported" if units and rate >= RULE else "NOT supported"
    return dict(name=name, n=len(units), ok=ok, rate=rate, verdict=verdict, misses=[l for l, o in units if not o])


res = []
# G1: P is inert when Q is lossless. Unit: (set, O) at Q = f32.
u = []
for s in sets:
    for o in OS:
        ks = [(s, p, "f32", o) for p in PS]
        if any(k not in R for k in ks):
            u.append((f"{s}/{o}", False)); continue
        v = [R[k] for k in ks]
        u.append((f"{s}/{o}", max(v) - min(v) < TOL_G1))
res.append(tally("G1 P inert when Q is lossless (recall spread over P < 0.005)", u))

# G2: loss does not depend on O over the same stored codes. Unit: (set, P, Q) per O.
for o in ("hnsw", "ivf"):
    u = []
    for s in sets:
        for p in PS:
            for q in ("sq8", "pq"):
                ks = [(s, p, qq, oo) for qq in ("f32", q) for oo in ("scan", o)]
                if any(k not in R for k in ks):
                    u.append((f"{s}/{p}/{q}", False)); continue
                loss_o = R[(s, p, "f32", o)] - R[(s, p, q, o)]
                loss_s = R[(s, p, "f32", "scan")] - R[(s, p, q, "scan")]
                u.append((f"{s}/{p}/{q}", abs(loss_o - loss_s) < TOL_G2))
    res.append(tally(f"G2 loss under {o} equals loss under scan (|diff| < 0.01)", u))

# G3: overhead of O does not depend on Q. Unit: (set, P, Q) per O.
for o in ("hnsw", "ivf"):
    u = []
    for s in sets:
        for p in PS:
            for q in ("sq8", "pq"):
                ks = [(s, p, qq, oo) for qq in ("f32", q) for oo in ("scan", o)]
                if any(k not in B for k in ks):
                    u.append((f"{s}/{p}/{q}", False)); continue
                ov_f = B[(s, p, "f32", o)] - B[(s, p, "f32", "scan")]
                ov_q = B[(s, p, q, o)] - B[(s, p, q, "scan")]
                u.append((f"{s}/{p}/{q}", abs(ov_q - ov_f) < TOL_G3 * ov_f))
    res.append(tally(f"G3 overhead of {o} independent of Q (within 10%)", u))

for r in res:
    print(f"{r['name']:70s} {r['ok']:4d}/{r['n']:<4d} {r['rate']*100:5.1f}%  {r['verdict']}")
    if r["misses"]:
        print("    misses:", ", ".join(r["misses"][:12]), "..." if len(r["misses"]) > 12 else "")

# G4 (descriptive): does a PCA or random rotation beat identity under scan?
g4 = {}
for q in ("sq8", "pq"):
    for p in ("rot", "pca"):
        n = hit = 0
        for s in sets:
            a, b = (s, p, q, "scan"), (s, "identity", q, "scan")
            if a in R and b in R:
                n += 1; hit += (R[a] - R[b]) > TOL_G4
        g4[(q, p)] = (hit, n)
        print(f"G4 {q:3s} {p:4s} beats identity by > 0.005 under scan: {hit}/{n}")

# Per-set maxima (supplement table): worst G1 spread, worst |loss(hnsw)-loss(scan)|, worst |loss(ivf)-loss(scan)|.
per = []
for s in sets:
    g1 = max((max(R[(s, p, "f32", o)] for p in PS) - min(R[(s, p, "f32", o)] for p in PS)) for o in OS
             if all((s, p, "f32", o) in R for p in PS)) if any(all((s, p, "f32", o) in R for p in PS) for o in OS) else float("nan")
    def worst(o):
        v = []
        for p in PS:
            for q in ("sq8", "pq"):
                ks = [(s, p, qq, oo) for qq in ("f32", q) for oo in ("scan", o)]
                if all(k in R for k in ks):
                    v.append(abs((R[(s, p, "f32", o)] - R[(s, p, q, o)]) - (R[(s, p, "f32", "scan")] - R[(s, p, q, "scan")])))
        return max(v) if v else float("nan")
    per.append((s, g1, worst("hnsw"), worst("ivf")))

# ---- LaTeX outputs
def tex_escape(x):
    return x.replace("_", r"\_")


def ver(r):
    return "supported" if r["verdict"] == "supported" else "not supported"


with open(os.path.join(SUPP, "pqo_grid_summary.tex"), "w") as f:
    f.write("\\begin{table}[!t]\n\\centering\n\\small\n")
    f.write("\\caption[Pre-specified predictions of the factorial grid]{Outcome of predictions G1--G3 (defined in Section~\\ref{supp:components}), fixed before the factorial grid was run ($%d$ embedding sets, one build per cell). A prediction is supported when at least $90\\%%$ of its cells meet the tolerance: G1 spread below $0.005$, G2 difference below $0.01$, G3 within $10\\%%$.}\n" % len(sets))
    f.write("\\label{tab:pqo_grid}\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}p{.43\\columnwidth} r r p{.19\\columnwidth}@{}}\n\\toprule\n\\textbf{Prediction} & \\textbf{Cells} & \\textbf{Met} & \\textbf{Verdict} \\\\\n\\midrule\n")
    for r in res:
        short = r["name"].split(" (")[0]
        short = short.replace('G1 ', 'G1, ').replace('G2 ', 'G2, ').replace('G3 ', 'G3, ').replace('hnsw', 'HNSW').replace('ivf', 'IVF').replace('P inert', '$p$ inert').replace('when Q is', 'when $q$ is').replace('independent of Q', 'independent of $q$')
        f.write(f"{short} & {r['n']} & {r['ok']} ({r['rate']*100:.0f}\\%) & {ver(r)} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

with open(os.path.join(SUPP, "pqo_grid_sets.tex"), "w") as f:
    f.write("\\begin{table}[!t]\n\\centering\n\\scriptsize\n")
    f.write("\\caption[Worst-case deviations per embedding set]{Per embedding set, the largest deviation over the cells of each prediction: the recall spread over projections at a lossless quantiser (G1), and the largest difference between the loss under HNSW or IVF and the loss under a scan, over the three projections and the two lossy quantisers (G2).}\n")
    f.write("\\label{tab:pqo_grid_sets}\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}l r r r@{}}\n\\toprule\n\\textbf{Set} & \\textbf{G1} & \\textbf{G2 HNSW} & \\textbf{G2 IVF} \\\\\n\\midrule\n")
    for s, a, b, c in per:
        f.write(f"{tex_escape(s)} & {a:.3f} & {b:.3f} & {c:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

names = {"G1": "gridGOne", "G2 loss under hnsw": "gridGTwoHnsw", "G2 loss under ivf": "gridGTwoIvf", "G3 overhead of hnsw": "gridGThreeHnsw", "G3 overhead of ivf": "gridGThreeIvf"}
with open(os.path.join(SUPP, "pqo_grid_numbers.tex"), "w") as f:
    f.write(f"\\newcommand{{\\gridSets}}{{{len(sets)}}}\n")
    for r in res:
        for k, m in names.items():
            if r["name"].startswith(k):
                f.write(f"\\newcommand{{\\{m}Met}}{{{r['ok']}}}\n\\newcommand{{\\{m}N}}{{{r['n']}}}\n\\newcommand{{\\{m}Rate}}{{{r['rate']*100:.0f}}}\n")
    for (q, p), (h, n) in g4.items():
        f.write(f"\\newcommand{{\\gridGFour{q.capitalize().replace('8', 'Eight')}{p.capitalize()}}}{{{h}}}\n")
print("wrote supp/pqo_grid_summary.tex, supp/pqo_grid_sets.tex, supp/pqo_grid_numbers.tex")
