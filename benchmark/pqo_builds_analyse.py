#!/usr/bin/env python3
"""Apply unchanged B1--B4 rules to nine corrected builds; --check verifies artifacts.
Bootstrap intervals describe query sampling conditional on each build.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
DS = [("quora-minilm", "Quora, MiniLM-L6", "Quora", 522931, 384),
      ("sift", "SIFT1M", "Sift", 1000000, 128),
      ("quora-mxbai", "Quora, mxbai-embed-large", "Mxbai", 522931, 1024)]
TOL = Fraction(1, 100)
METHODS = ("pq_scan", "f32_scan", "hnsw_f32", "hnsw_pq", "ivf_f32", "ivf_pq")
QUANTITIES = ("pq", "d_hnsw", "d_ivf")


def validate_rows(rows):
    for ds, _, _, n, d in DS:
        rs = rows.get(ds, [])
        if len(rs) != 3 or {r["seed"] for r in rs} != {0, 1, 2}:
            raise ValueError(f"{ds}: need exactly one build for each seed 0,1,2")
        for r in rs:
            if tuple(r.get(k) for k in ("protocol", "dataset", "n", "d", "nq", "same_codes_verified", "build_threads")) != ("shared-pq-v2", ds, n, d, 2000, True, 8):
                raise ValueError(f"{ds}: protocol/dimensions/code verification mismatch")
            for key in ("codebook_sha256", "codes_sha256", "runner_sha256"):
                value = r.get(key, "")
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError(f"{ds}: missing {key}")
            for method in METHODS:
                hits = r.get("per_query_hits", {}).get(method, [])
                if len(hits) != 2000 or any(type(h) is not int or not 0 <= h <= 10 for h in hits):
                    raise ValueError(f"{ds}: invalid per-query hits for {method}")
                if abs(sum(hits) / 20000 - r[method]) > 1e-12:
                    raise ValueError(f"{ds}: recall disagrees with query hits for {method}")
            if r["f32_scan"] != 1:
                raise ValueError(f"{ds}: float32 reference is not exact")


def quants(r):
    # Exact arithmetic preserves the strict < 0.01 decision boundary.
    if "per_query_hits" in r:
        c = {m: Fraction(sum(r["per_query_hits"][m]), 10 * r["nq"]) for m in METHODS}
    else:  # legacy table only
        c = {m: Fraction(str(r[m])) for m in METHODS}
    scan = c["f32_scan"] - c["pq_scan"]
    return dict(pq=c["pq_scan"], d_hnsw=scan - c["hnsw_f32"] + c["hnsw_pq"],
                d_ivf=c["ivf_f32"] - c["ivf_pq"] - scan)


def verdicts(q):
    if set(q) != {ds for ds, *_ in DS} or any(len(v) != 3 for v in q.values()):
        raise ValueError("B1--B3 require all nine cells")
    ranges = [max(v["d_hnsw"] for v in vs) - min(v["d_hnsw"] for v in vs) for vs in q.values()]
    signs = [{(v["d_ivf"] > 0) - (v["d_ivf"] < 0) for v in q[ds]} for ds in ("sift", "quora-mxbai")]
    return {"B1": all(abs(v["d_hnsw"]) < TOL for vs in q.values() for v in vs),
            "B2": all(v < TOL for v in ranges),
            "B3": all(len(s) == 1 and 0 not in s for s in signs)}


def percentile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo = int(pos)
    return values[lo] + (pos - lo) * (values[min(lo + 1, len(values) - 1)] - values[lo])


def bootstrap(r, reps=5000):
    # Joint tuples preserve query pairing across all indexes in each resample.
    h = r["per_query_hits"]
    tuples = [(pq, f - pq - hf + hp, vf - vp - f + pq)
              for pq, f, hf, hp, vf, vp in zip(*(h[m] for m in METHODS))]
    counts = Counter(tuples)
    population, weights = list(counts), list(counts.values())
    rng = random.Random(0)
    samples = {k: [] for k in QUANTITIES}
    for _ in range(reps):
        a = b = c = 0
        for x, y, z in rng.choices(population, weights=weights, k=len(tuples)):
            a += x; b += y; c += z
        for k, total in zip(QUANTITIES, (a, b, c)):
            samples[k].append(total / (10 * len(tuples)))
    return {k: [percentile(v, .025), percentile(v, .975)] for k, v in samples.items()}


def number(value, signed=False):
    v = float(value)
    if abs(v) < .00005:
        v = 0.
    return "$" + format(v, "+.4f" if signed else ".4f") + "$"


def table(caption, label, rows, wide=False):
    env = "table*" if wide else "table"
    return "\n".join([r"\begin{" + env + "}[!t]", r"\centering\small",
                      r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l c r r r@{}}",
                      r"\toprule",
                      r"\textbf{Data} & \textbf{Seed} & \textbf{PQ R@10} & $\Delta_{\mathrm{HNSW}}$ & $\Delta_{\mathrm{IVF}}$ \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{" + env + "}", ""])


def render(rows, legacy):
    validate_rows(rows)
    q = {ds: [quants(r) for r in sorted(rs, key=lambda r: r["seed"])] for ds, rs in rows.items()}
    verdict = verdicts(q)
    body, intervals, macros = [], [], []
    summary = {"protocol": "shared-pq-v2", "verdicts": verdict, "datasets": {}}
    for ds, title, tag, _, _ in DS:
        rs = sorted(rows[ds], key=lambda r: r["seed"])
        summary["datasets"][ds] = {"builds": []}
        for i, (r, v) in enumerate(zip(rs, q[ds])):
            body.append(f"{title if i == 0 else ''} & {r['seed']} & " +
                        " & ".join(number(v[k], k != "pq") for k in QUANTITIES) + r" \\")
            ci = bootstrap(r)
            summary["datasets"][ds]["builds"].append({"seed": r["seed"], **{k: float(x) for k, x in v.items()}, "query_ci95": ci})
            intervals.append(f"{title if i == 0 else ''} & {r['seed']} & " +
                             " & ".join("[" + number(ci[k][0], k != "pq") + ", " + number(ci[k][1], k != "pq") + "]" for k in QUANTITIES) + r" \\")
        stats = {}
        for key, name in zip(QUANTITIES, ("Pq", "Hnsw", "Ivf")):
            values = [v[key] for v in q[ds]]
            stats[key] = {"mean": float(statistics.mean(values)), "min": float(min(values)),
                          "max": float(max(values)), "range": float(max(values) - min(values))}
            for stat, val in stats[key].items():
                fmt = format(val, "+.4f" if key != "pq" and stat != "range" else ".4f")
                macros.append(r"\newcommand{\build" + tag + name + stat.title() + "}{" + fmt + "}")
        summary["datasets"][ds]["summary"] = stats
        for stat in ("mean", "min", "max"):
            body.append(r"\emph{" + stat + "} & & " +
                        " & ".join(number(stats[k][stat], k != "pq") for k in QUANTITIES) + r" \\")
        body.append(r"\midrule")
        intervals.append(r"\midrule")
    body.pop(); intervals.pop()
    max_abs = max(abs(v["d_hnsw"]) for vs in q.values() for v in vs)
    max_range = max(s["summary"]["d_hnsw"]["range"] for s in summary["datasets"].values())
    macros.extend([r"\newcommand{\buildMaxAbsHnsw}{" + f"{float(max_abs):.4f}" + "}",
                   r"\newcommand{\buildMaxHnswRange}{" + f"{max_range:.4f}" + "}",
                   r"\newcommand{\buildBOneMet}{" + str(sum(abs(v["d_hnsw"]) < TOL for vs in q.values() for v in vs)) + "}"])
    for name, supported in verdict.items():
        macros.append(r"\newcommand{\build" + {"B1": "BOne", "B2": "BTwo", "B3": "BThree"}[name] + "Verdict}{" + ("supported" if supported else "not supported") + "}")
    legacy_rows = [f"SIFT1M & {r['seed']} & " + " & ".join(number(quants(r)[k], k != "pq") for k in QUANTITIES) + r" \\" for r in legacy]
    return {
        "pqo_builds.tex": table("Three builds per dataset, each using identical stored product codes under a scan and HNSW, on the first $2{,}000$ queries. $\\Delta_{\\mathrm{HNSW}}$ is scan loss minus HNSW loss; $\\Delta_{\\mathrm{IVF}}$ is IVF-PQ loss minus scan loss, where loss is float32 recall minus quantised recall at the same effort. Minima and maxima describe these builds and are not confidence intervals.", "tab:pqo_builds", body),
        "pqo_builds_intervals.tex": table("Paired $95\\%$ percentile bootstrap intervals for each build ($5{,}000$ resamples, seed $0$). Intervals describe query sampling conditional on that build, not uncertainty across builds; the quantities and protocol are those of Table~\\ref{tab:pqo_builds}.", "tab:pqo_builds_intervals", intervals, wide=True),
        "pqo_builds_legacy.tex": table("SIFT1M builds with separately trained scan and HNSW codebooks. They are excluded from the B1--B4 decisions because their stored codes differ.", "tab:pqo_builds_legacy", legacy_rows),
        "pqo_builds_numbers.tex": "\n".join(macros) + "\n",
        "pqo_builds_summary.json": json.dumps(summary, indent=2, sort_keys=True) + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results" / "pqo")
    parser.add_argument("--supp-dir", type=Path, default=HERE.parent / "supp")
    args = parser.parse_args()
    try:
        rows = {ds: json.loads((args.results_dir / f"builds_matched_{ds}.json").read_text()) for ds, *_ in DS}
        legacy = json.loads((args.results_dir / "builds_sift.json").read_text())
        outputs = render(rows, legacy)
        for name, content in outputs.items():
            destination = args.supp_dir / name
            if args.check:
                if not destination.exists() or destination.read_text() != content:
                    raise ValueError(f"generated artifact is missing or stale: {destination}")
            else:
                destination.write_text(content)
        summary = json.loads(outputs["pqo_builds_summary.json"])
        print("Decisions: " + json.dumps(summary["verdicts"], sort_keys=True))
        print("PASS: all nine builds and five generated artifacts verified" if args.check else "Wrote five corrected-build artifacts")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
