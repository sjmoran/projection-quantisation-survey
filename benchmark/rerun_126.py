#!/usr/bin/env python3
"""
Re-runs 1, 2 and 6 of RERUNS.md (referee-panel Tier 3).

  #1  Thread-pinned timings: BLAS pools (OpenBLAS/MKL/Accelerate) are pinned to one
      thread via environment BEFORE numpy/faiss import; faiss's own OpenMP pool is
      set to all cores for index BUILDS (legitimate) and to exactly one thread for
      every TIMED SEARCH. Full sweep curves are written per panel, plus an
      environment disclosure (CPU, core count, faiss/numpy/BLAS versions, pins).

  #2  IVF-PQ + full-precision re-ranking control: the same coarse-quantised index
      as the paper's IVF-PQ rows, with the identical exact re-ranking pass the
      binary pipelines receive, at the matched candidate-shortlist sweep.

  #6  Ground truth recomputed in the search metric: for the embedding corpora the
      vectors are L2-normalised BEFORE the exact ground-truth pass (the original
      harness computed GT on raw vectors and searched normalised ones). The old-
      convention exact-row recall is also reported so the size of the artefact is
      on record. The Quora query/corpus overlap is measured (max query-to-corpus
      inner product distribution) to answer the held-out question.

Outputs: results/rerun/<panel>_points.csv (full curves),
         results/rerun/summary.json (operating points + environment),
         and a console comparison against the paper's Table 2 values.

Run:  python3 rerun_126.py            # all three panels (sift, quora-minilm, quora-mxbai)
      python3 rerun_126.py --smoke    # tiny synthetic check of the plumbing
"""
import os

# --- re-run #1: pin every BLAS pool BEFORE numeric imports -----------------------
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
# NOTE: OMP_NUM_THREADS is deliberately NOT set globally -- faiss's OpenMP pool is
# controlled at runtime (all cores for builds, one for timed searches) so that
# index construction does not take hours while timings stay honest.

import argparse
import json
import platform
import subprocess
import time

import numpy as np
import faiss

import run_benchmark as rb

K = rb.K                       # recall@10
CAND_SWEEP = (10, 50, 100, 200, 500)
N_BUILD_THREADS = os.cpu_count() or 1

# Paper Table 2 operating points (sweep point nearest recall 0.9), for the delta report.
PAPER = {
    "sift": {"Exact (flat)": (0.999, 1375), "HNSW": (0.942, 11054),
             "IVF-PQ": (0.588, 3214), "LSH+rerank": (0.554, 698), "ITQ+rerank": (0.768, 695)},
    "quora_minilm": {"Exact (flat)": (1.000, 1781), "HNSW": (0.987, 13640),
                     "IVF-PQ": (0.755, 2485), "LSH+rerank": (0.943, 543), "ITQ+rerank": (0.967, 536)},
    "quora_mxbai": {"Exact (flat)": (0.997, 880), "HNSW": (0.984, 7029),
                    "IVF-PQ": (0.779, 859), "LSH+rerank": (0.975, 395), "ITQ+rerank": (0.987, 364)},
}


def env_report():
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                      text=True).strip()
    except Exception:
        cpu = platform.processor() or platform.machine()
    blas = []
    try:
        cfg = np.__config__.CONFIG["Build Dependencies"]["blas"]
        blas = [cfg.get("name", "?"), cfg.get("version", "?")]
    except Exception:
        pass
    rep = {
        "cpu": cpu, "cores": os.cpu_count(), "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__,
        "faiss": getattr(faiss, "__version__", "unknown"), "blas": blas,
        "pins": {v: os.environ.get(v) for v in
                 ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "faiss_threads": {"build": N_BUILD_THREADS, "timed_search": 1},
    }
    return rep


# --- pinned timing -----------------------------------------------------------------
def timed_search_pinned(index, xq, k):
    """Search the whole batch with faiss pinned to ONE thread (BLAS already pinned
    by environment). Best of 3 repeats, in line with the bitbudget convention."""
    faiss.omp_set_num_threads(1)
    best = float("inf"); I = None
    for _ in range(3):
        t0 = time.perf_counter()
        _, I = index.search(xq, k)
        best = min(best, time.perf_counter() - t0)
    return I, xq.shape[0] / best


# patch the harness so every imported method times under the pin
rb.timed_search = lambda index, xq, k, n_threads=1: timed_search_pinned(index, xq, k)


# --- re-run #6: ground truth in the search metric ----------------------------------
def load_emb_fixed(path):
    """As rb.load_emb, but vectors are normalised BEFORE the exact ground-truth pass,
    so the ground truth lives in the same (angular) metric the indexes search.
    Returns the fixed GT plus the OLD-convention GT for the artefact report."""
    z = np.load(path)
    xb = np.ascontiguousarray(z["demb"], dtype=np.float32)
    xq = np.ascontiguousarray(z["qemb"], dtype=np.float32)
    # old convention: GT on raw vectors
    idx_raw = faiss.IndexFlatIP(xb.shape[1]); idx_raw.add(xb)
    _, gt_old = idx_raw.search(xq, 100)
    # fixed convention: normalise first, then GT
    xb_n = xb.copy(); xq_n = xq.copy()
    faiss.normalize_L2(xb_n); faiss.normalize_L2(xq_n)
    idx = faiss.IndexFlatIP(xb_n.shape[1]); idx.add(xb_n)
    _, gt = idx.search(xq_n, 100)
    return xb_n, xq_n, gt.astype(np.int64), gt_old.astype(np.int64)


def overlap_report(xb_n, xq_n):
    """#6b: are the queries effectively in the corpus? Distribution of each query's
    maximum inner product with the corpus (1.0 = exact duplicate at unit norm)."""
    idx = faiss.IndexFlatIP(xb_n.shape[1]); idx.add(xb_n)
    faiss.omp_set_num_threads(N_BUILD_THREADS)
    D, _ = idx.search(xq_n, 1)
    mx = D[:, 0]
    return {"n_queries": int(len(mx)),
            "frac_maxIP_ge_0.9999": float(np.mean(mx >= 0.9999)),
            "frac_maxIP_ge_0.999": float(np.mean(mx >= 0.999)),
            "median_maxIP": float(np.median(mx))}


# --- re-run #2: IVF-PQ + exact re-ranking ------------------------------------------
def run_ivfpq_rerank(xb, xq, gt, metric, rows,
                     nprobe_sweep=(16, 64, 128), cand_sweep=CAND_SWEEP):
    """The control the panel demanded: the paper's IVF-PQ configuration, granted the
    identical full-precision re-ranking pass the binary pipelines receive."""
    d, n = xb.shape[1], xb.shape[0]
    m = min((mm for mm in range(1, d + 1) if d % mm == 0), key=lambda mm: abs(mm - d // 8))
    nlist = max(1, int(4 * np.sqrt(n)))
    quant = (faiss.IndexFlatIP if metric == "angular" else faiss.IndexFlatL2)(d)
    index = faiss.IndexIVFPQ(quant, d, nlist, m, 8, rb.faiss_metric(metric))
    faiss.omp_set_num_threads(N_BUILD_THREADS)
    index.train(xb); index.add(xb)
    bpv = rb.bytes_per_vector(index, n)
    for nprobe in nprobe_sweep:
        index.nprobe = nprobe
        for cand in cand_sweep:
            faiss.omp_set_num_threads(1)
            best = float("inf"); I = None
            for _ in range(2):
                t0 = time.perf_counter()
                _, Icand = index.search(xq, cand)
                I = rb._rerank(Icand, xb, xq, metric)
                best = min(best, time.perf_counter() - t0)
            rows.append(dict(method="IVF-PQ+rerank", param=f"m={m},nprobe={nprobe},cand={cand}",
                             recall=rb.recall_at_k(I, gt), qps=xq.shape[0] / best, bpv=bpv))


# --- builds at full threads, searches pinned ----------------------------------------
def run_all(xb, xq, gt, metric, methods):
    rows = []
    for key in methods:
        t0 = time.perf_counter()
        faiss.omp_set_num_threads(N_BUILD_THREADS)   # builds may use all cores
        if key == "ivfpq_rerank":
            run_ivfpq_rerank(xb, xq, gt, metric, rows)
        else:
            rb.METHODS[key](xb, xq, gt, metric, rows)
        print(f"[run ] {key:13s} done in {time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def operating_points(rows, target=0.90):
    out = {}
    for r in rows:
        out.setdefault(r["method"], []).append(r)
    summary = {}
    for method, pts in out.items():
        feasible = [p for p in pts if p["recall"] >= target] or pts
        op = min(feasible, key=lambda p: abs(p["recall"] - target))
        best = max(pts, key=lambda p: p["recall"])
        summary[method] = {"bpv": best["bpv"], "op_recall": round(op["recall"], 3),
                           "op_qps": round(op["qps"], 0), "op_param": op["param"],
                           "max_recall": round(best["recall"], 3),
                           "max_qps": round(best["qps"], 0), "max_param": best["param"]}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--panels", nargs="+",
                    default=["sift", "quora_minilm", "quora_mxbai"])
    args = ap.parse_args()

    os.makedirs("results/rerun", exist_ok=True)
    env = env_report()
    print("[env ]", json.dumps(env), flush=True)
    all_out = {"environment": env, "panels": {}}

    panels = {}
    if args.smoke:
        xb, xq, gt, metric = rb.make_smoke()
        panels = {"smoke": (xb, xq, gt, None, metric, None)}
    else:
        for p in args.panels:
            if p == "sift":
                xb, xq, gt, metric = rb.load_dataset("sift-128-euclidean", "data")
                panels[p] = (xb, xq, gt, None, metric, None)
            else:
                path = {"quora_minilm": "data/beir_quora.npz",
                        "quora_mxbai": "data/beir_quora_mxbai.npz"}[p]
                xb, xq, gt, gt_old = load_emb_fixed(path)
                ov = overlap_report(xb, xq)
                panels[p] = (xb, xq, gt, gt_old, "angular", ov)

    methods = ["flat", "hnsw", "ivfpq", "ivfpq_rerank", "lsh", "itq"]
    for name, (xb, xq, gt, gt_old, metric, ov) in panels.items():
        print(f"[data] {name}: base={xb.shape} queries={xq.shape} metric={metric}", flush=True)
        rows = run_all(xb, xq, gt, metric, methods)
        # write the full curve
        import csv as _csv
        with open(f"results/rerun/{name}_points.csv", "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=["method", "param", "recall", "qps", "bpv"])
            w.writeheader()
            [w.writerow(r) for r in rows]
        ops = operating_points(rows)
        panel_out = {"operating_points": ops}
        if ov is not None:
            panel_out["query_corpus_overlap"] = ov
        if gt_old is not None:
            # the exact row against the OLD ground truth quantifies the #6 artefact
            idx = faiss.IndexFlatIP(xb.shape[1]); idx.add(xb)
            I, _ = timed_search_pinned(idx, xq, K)
            panel_out["exact_recall_vs_old_gt"] = round(rb.recall_at_k(I, gt_old), 4)
            panel_out["exact_recall_vs_fixed_gt"] = round(rb.recall_at_k(I, gt), 4)
        all_out["panels"][name] = panel_out
        # console delta vs paper
        print(f"\n=== {name}: operating point (nearest recall 0.9) vs paper ===")
        for meth, vals in ops.items():
            paper = PAPER.get(name, {}).get(meth.replace("+rerank", "+rerank"))
            tag = ""
            if paper:
                tag = f"   paper: r={paper[0]:.3f} q={paper[1]}"
            print(f"  {meth:14s} r={vals['op_recall']:.3f} q={vals['op_qps']:>8.0f} "
                  f"({vals['op_param']}) bpv={vals['bpv']:.0f}{tag}", flush=True)
        with open("results/rerun/summary.json", "w") as f:
            json.dump(all_out, f, indent=2)
    print("\n[out ] results/rerun/summary.json", flush=True)


if __name__ == "__main__":
    main()
