#!/usr/bin/env python3
"""Apply the decision rules of PQO_GRID2_PREREG.md to results/pqo/grid2_all.csv (with the scan and hnsw cells of grid_all.csv).

Writes ../supp/pqo_grid2_summary.tex and ../supp/pqo_grid2_numbers.tex. Nothing is tuned: tolerances and the 90% rule are the pre-registered ones.
"""
import csv, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "pqo")
SUPP = os.path.join(HERE, "..", "supp")
TOL_LOSS, TOL_OVH, RULE = 0.01, 0.10, 0.90


def read(f):
    R, B = {}, {}
    for r in csv.DictReader(open(os.path.join(RES, f))):
        if r["error"] or r["recall"] == "":
            continue
        k = (r["set"], r["P"], r["Q"], r["O"]); R[k] = float(r["recall"]); B[k] = float(r["index_B"])
    return R, B


R1, B1 = read("grid_all.csv")
R2, B2 = read("grid2_all.csv")
sets = sorted({k[0] for k in R2})
S = lambda s, q, o: (s, "identity", q, o)


def get(R, k):
    return R.get(k)


res = []
for o in ("nsg", "ivfhnsw"):
    u5, u6 = [], []
    for s in sets:
        for q in ("sq8", "pq"):
            ks = [(R2, S(s, "f32", o)), (R2, S(s, q, o)), (R1, S(s, "f32", "scan")), (R1, S(s, q, "scan"))]
            if any(get(R, k) is None for R, k in ks):
                u5.append((f"{s}/{q}", False))
            else:
                loss_o = R2[S(s, "f32", o)] - R2[S(s, q, o)]; loss_s = R1[S(s, "f32", "scan")] - R1[S(s, q, "scan")]
                u5.append((f"{s}/{q}", abs(loss_o - loss_s) < TOL_LOSS))
            bs = [(B2, S(s, "f32", o)), (B2, S(s, q, o)), (B1, S(s, "f32", "scan")), (B1, S(s, q, "scan"))]
            if any(get(B, k) is None for B, k in bs):
                u6.append((f"{s}/{q}", False))
            else:
                ov_f = B2[S(s, "f32", o)] - B1[S(s, "f32", "scan")]; ov_q = B2[S(s, q, o)] - B1[S(s, q, "scan")]
                u6.append((f"{s}/{q}", abs(ov_q - ov_f) < TOL_OVH * ov_f))
    for name, u in ((f"G5 loss under {o} equals loss under scan (|diff| < 0.01)", u5), (f"G6 overhead of {o} independent of Q (within 10%)", u6)):
        ok = sum(1 for _, v in u if v)
        res.append(dict(name=name, o=o, g=name[:2], n=len(u), ok=ok, rate=ok / len(u) if u else float("nan"),
                        verdict="supported" if u and ok / len(u) >= RULE else "NOT supported", misses=[l for l, v in u if not v]))
print(f"sets {len(sets)}, grid2 cells {len(R2)}")
for r in res:
    print(f"{r['name']:70s} {r['ok']:4d}/{r['n']:<4d} {r['rate']*100:5.1f}%  {r['verdict']}")
    if r["misses"]:
        print("    misses:", ", ".join(r["misses"][:14]), "..." if len(r["misses"]) > 14 else "")

# G7 descriptive: overhead at f32 and search recall at f32, medians over sets
def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else float("nan")
ovh = {}
for o, R, B, key in (("nsg", R2, B2, "nsg"), ("ivfhnsw", R2, B2, "ivfhnsw"), ("hnsw", R1, B1, "hnsw")):
    vals = []
    for s in sets:
        a = B.get(S(s, "f32", key)); b = B1.get(S(s, "f32", "scan"))
        vals.append(a - b if a is not None and b is not None else None)
    ovh[o] = med(vals)
rec = {o: med([(R2 if o != "hnsw" else R1).get(S(s, "f32", o)) for s in sets]) for o in ("nsg", "ivfhnsw", "hnsw")}
print("G7 overhead at f32 (B/vec, median):", {k: round(v, 1) for k, v in ovh.items()}, "| median recall at f32:", {k: round(v, 4) for k, v in rec.items()})

rise = []
for s in sets:
    f_ = B2.get(S(s, "f32", "nsg")); p_ = B2.get(S(s, "pq", "nsg")); sf = B1.get(S(s, "f32", "scan")); sp = B1.get(S(s, "pq", "scan"))
    if None not in (f_, p_, sf, sp):
        rise.append(((p_ - sp) - (f_ - sf)) / (f_ - sf) * 100)
print("NSG overhead rise under pq vs f32 (percent): median %.1f min %.1f max %.1f" % (statistics.median(rise), min(rise), max(rise)))
lab = {"nsg": "NSG", "ivfhnsw": "IVF over HNSW"}
with open(os.path.join(SUPP, "pqo_grid2_summary.tex"), "w") as f:
    f.write("\\begin{table}[!t]\n\\centering\n\\small\n")
    f.write("\\caption[Second organisation grid: NSG and IVF over an HNSW coarse quantiser]{Outcome of predictions G5 and G6 for the second organisation grid (identity projection, three quantisers, $%d$ embedding sets, one build per cell), fixed before it was run; a prediction is supported when at least $90\\%%$ of its cells meet the tolerance. G5: the recall a quantiser costs under the organisation is within $0.01$ of that under a scan over the same stored codes; G6: the organisation's index overhead is within $10\\%%$ across quantisers. Median float32 overhead in bytes per vector: NSG $%.0f$, IVF over HNSW $%.0f$, HNSW ($M{=}32$) $%.0f$.}\n" % (len(sets), ovh["nsg"], ovh["ivfhnsw"], ovh["hnsw"]))
    f.write("\\label{tab:pqo_grid2}\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}p{.43\\columnwidth} r r p{.19\\columnwidth}@{}}\n\\toprule\n\\textbf{Prediction} & \\textbf{Cells} & \\textbf{Met} & \\textbf{Verdict} \\\\\n\\midrule\n")
    for r in res:
        what = "loss equals the scan's" if r["g"] == "G5" else "overhead independent of $q$"
        f.write(f"{r['g']}, {lab[r['o']]}: {what} & {r['n']} & {r['ok']} ({r['rate']*100:.0f}\\%) & {'supported' if r['verdict']=='supported' else 'not supported'} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
nm = {("G5", "nsg"): "gridFiveNsg", ("G5", "ivfhnsw"): "gridFiveIvfHnsw", ("G6", "nsg"): "gridSixNsg", ("G6", "ivfhnsw"): "gridSixIvfHnsw"}
with open(os.path.join(SUPP, "pqo_grid2_numbers.tex"), "w") as f:
    for r in res:
        m = nm[(r["g"], r["o"])]
        f.write(f"\\newcommand{{\\{m}Met}}{{{r['ok']}}}\n\\newcommand{{\\{m}N}}{{{r['n']}}}\n")
    f.write(f"\\newcommand{{\\gridNsgRiseMed}}{{{statistics.median(rise):.0f}}}\n\\newcommand{{\\gridNsgRiseMin}}{{{min(rise):.0f}}}\n\\newcommand{{\\gridNsgRiseMax}}{{{max(rise):.0f}}}\n")
    f.write(f"\\newcommand{{\\gridNsgOverhead}}{{{ovh['nsg']:.0f}}}\n\\newcommand{{\\gridHnswOverhead}}{{{ovh['hnsw']:.0f}}}\n\\newcommand{{\\gridIvfHnswOverhead}}{{{ovh['ivfhnsw']:.0f}}}\n")
print("wrote supp/pqo_grid2_summary.tex, supp/pqo_grid2_numbers.tex")
