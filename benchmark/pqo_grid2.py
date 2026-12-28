#!/usr/bin/env python3
"""Second organisation grid: NSG and IVF over an HNSW coarse quantiser (design in PQO_GRID2_PREREG.md, committed before any cell).

Identity projection; quantisers f32, sq8, pq (D/8 bytes); organisations nsg (R=32, search_L=512) and ivfhnsw (HNSW coarse quantiser,
non-residual codes). One build per cell, recall@10 against the exact float ranking, serialised bytes per vector. Rows are appended to
results/pqo/grid2_all.csv; finished cells are skipped on a rerun. Comparison cells (scan, hnsw) come from grid_all.csv.

Usage (arm64 python with faiss):  GRID_OUT=... python3 pqo_grid2.py [--only SET_SUBSTRING] [--sets N]
"""
import argparse, csv, glob, os, sys, time
import numpy as np
import faiss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pqo_grid import load, ground_truth, FIELDS, CACHE, K          # same data, ground truth, metric as the first grid

OUT = os.environ.get("GRID_OUT") or os.path.join(HERE, "results", "pqo", "grid2_all.csv")


def make_index(Qn, O, d, n):
    m = d // 8
    nlist = int(min(4096, round(4 * np.sqrt(n))))
    if O == "nsg":
        if Qn == "f32":
            ix = faiss.IndexNSGFlat(d, 32)
        elif Qn == "sq8":
            ix = faiss.IndexNSGSQ(d, faiss.ScalarQuantizer.QT_8bit, 32)
        else:
            ix = faiss.IndexNSGPQ(d, m, 32)
        return ix, 512, None
    if O == "ivfhnsw":
        quant = faiss.IndexHNSWFlat(d, 32)
        quant.hnsw.efConstruction = 200
        quant.hnsw.efSearch = 512
        if Qn == "f32":
            ix = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_L2)
        elif Qn == "sq8":
            ix = faiss.IndexIVFScalarQuantizer(quant, d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, False)
        else:
            ix = faiss.IndexIVFPQ(quant, d, nlist, m, 8)
            ix.by_residual = False
        return ix, min(128, nlist), quant
    raise ValueError(O)


def run_cell(X, Qry, GT, Qn, O):
    n, d = X.shape
    ix, effort, _keep = make_index(Qn, O, d, n)
    t0 = time.time()
    if not ix.is_trained:
        ix.train(X)
    ix.add(X)
    build = time.time() - t0
    if O == "nsg":
        ix.nsg.search_L = effort
    else:
        ix.nprobe = effort
    t1 = time.time()
    I = ix.search(Qry, K)[1]
    search = time.time() - t1
    rec = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / K for a, b in zip(I, GT)]))
    return rec, faiss.serialize_index(ix).size / n, build, search


def done_cells():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["set"], r["P"], r["Q"], r["O"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--sets", type=int, default=0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(CACHE, "emb_*.npz")))
    sizes = {f: np.load(f, allow_pickle=True)["demb"].size for f in files}
    files = sorted(files, key=lambda f: sizes[f])
    if args.only:
        files = [f for f in files if args.only in f]
    if args.sets:
        files = files[:args.sets]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    done = done_cells()
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for f in files:
            name = os.path.basename(f)[4:-4]
            emb, corpus = name.rsplit("_", 1)
            X, Qry = load(f)
            n, d = X.shape
            GT = ground_truth(X, Qry)
            print(f"[{name}] n={n} d={d} nq={len(Qry)}", flush=True)
            for Qn in ("f32", "sq8", "pq"):
                for O in ("nsg", "ivfhnsw"):
                    if (name, "identity", Qn, O) in done:
                        continue
                    row = dict(set=name, embedder=emb, corpus=corpus, n=n, d=d, nq=len(Qry), P="identity", Q=Qn, O=O, error="")
                    try:
                        rec, ib, bs, ss = run_cell(X, Qry, GT, Qn, O)
                        row.update(recall=round(rec, 5), index_B=round(ib, 2), build_s=round(bs, 2), search_s=round(ss, 3))
                    except Exception as ex:
                        row.update(recall="", index_B="", build_s="", search_s="", error=str(ex)[:120])
                    w.writerow(row); fh.flush()
                    print(f"  {Qn:4s} {O:8s} recall={row['recall']} B/vec={row['index_B']} {row['error']}", flush=True)


if __name__ == "__main__":
    main()
